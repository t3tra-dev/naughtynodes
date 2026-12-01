"""Maximal-munch regular-language lexer with ordered tie breaking and explicit failure positions."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field, replace

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, DiagnosticError
from naughtynodes.foundation.semantics import Observation, Pending
from naughtynodes.lexical import LexicalBuilder, LexicalIR
from naughtynodes.lexical_lowering import rule as language_rule
from naughtynodes.machine import MachineIR
from naughtynodes.models.capture import CaptureMatcher
from naughtynodes.models.query import InputRuntime, WordQuery, WordStream, collect, encode, identity, value_query
from naughtynodes.semantics.lexical import (
    CAPTURED_TOKENIZATION_RESULT,
    TOKENIZATION_RESULT,
    CapturedToken,
    CapturedTokenization,
    Tokenization,
    captured_tokenization_observation,
)
from naughtynodes.standard import tokenization


@dataclass(frozen=True, slots=True)
class Lexer[S: Hashable]:
    input_domain: FiniteSymbols[S]
    ir: LexicalIR
    runtime: InputRuntime[S, Tokenization] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, Tokenization] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.domain != self.input_domain.type:
            raise ContractError("Lexer facade and program domains differ.")
        runtime = self.runtime or tokenization()
        object.__setattr__(
            self, "_query", value_query(self.ir, self.input_domain, runtime, TOKENIZATION_RESULT.definition, identity)
        )

    @staticmethod
    def builder[T: Hashable](
        *, input_domain: FiniteSymbols[T], runtime: InputRuntime[T, Tokenization] | None = None
    ) -> LexerBuilder[T]:
        runtime = tokenization() if runtime is None else runtime
        return LexerBuilder(input_domain, lambda ir: Lexer(input_domain, ir, runtime=runtime), runtime)

    def tokenize(
        self,
        word: Iterable[S],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> Tokenization:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)

    def stream(
        self,
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> LexerSession[S]:
        request = Evaluation.request(budget, evaluation)
        return LexerSession(self._query.stream(request), request)

    def reference_tokenize(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> Tokenization:
        evaluation = Evaluation.request(budget, evaluation)
        body = evaluation.snapshot(self.ir).body
        return body.tokenize(encode(word, self.input_domain, evaluation), evaluation)

    def with_captures(self, rules: Mapping[str, CaptureMatcher[S]]) -> CapturedLexer[S]:
        return CapturedLexer(self, tuple(rules.items()))


@dataclass(frozen=True, slots=True)
class CapturedLexer[S: Hashable]:
    """Observe captures only after maximal-munch and rule-order selection; no new IR stage is needed."""

    lexer: Lexer[S]
    captures: tuple[tuple[str, CaptureMatcher[S]], ...]
    observation: Observation = field(init=False)

    def __post_init__(self) -> None:
        if (
            type(self.captures) is not tuple
            or any(
                type(name) is not str or not name or matcher.input_domain.type != self.lexer.input_domain.type
                for name, matcher in self.captures
            )
            or len({name for name, _ in self.captures}) != len(self.captures)
        ):
            raise ContractError("Token captures need distinct rule names and the lexer's input domain.")
        kinds = FiniteSymbols(tuple(name for name, _ in self.captures), context=self.lexer.input_domain.context)
        origin = self.lexer.ir.observation
        assert origin is not None
        object.__setattr__(
            self,
            "observation",
            captured_tokenization_observation(
                origin,
                kinds.type,
                tuple(matcher.ir.groups for _, matcher in self.captures),
            ),
        )

    def tokenize(
        self,
        word: Iterable[S],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> CapturedTokenization:
        return self._run(word, Evaluation.request(budget, evaluation), reference=False)

    def reference_tokenize(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> CapturedTokenization:
        return self._run(word, Evaluation.request(budget, evaluation), reference=True)

    def _run(
        self,
        word: Iterable[S],
        evaluation: Evaluation,
        *,
        reference: bool,
    ) -> CapturedTokenization:
        evaluation.consume(bytes=32)
        values = collect(word, evaluation)
        evaluation.consume(bytes=64 * len(self.captures))
        body = evaluation.snapshot(self.lexer.ir).body
        evaluation.consume(operations=len(body.rules) + len(self.captures), bytes=32 * len(body.rules))
        names = {rule.name for rule in body.rules}
        captures = dict(self.captures)
        if not captures.keys() <= names:
            raise ContractError("Capture annotation refers to an unknown lexer rule.")
        result = (
            body.tokenize(encode(values, self.lexer.input_domain, evaluation), evaluation)
            if reference
            else self.lexer.tokenize(values, evaluation=evaluation)
        )
        evaluation.consume(bytes=32)
        output: list[CapturedToken] = []
        for token in result.tokens:
            evaluation.consume(operations=1)
            matcher = captures.get(token.kind)
            capture = None
            if matcher is not None:
                evaluation.consume(operations=token.end - token.begin, bytes=8 * (token.end - token.begin))
                part = values[token.begin : token.end]
                try:
                    capture = (
                        matcher.reference_match(part, evaluation=evaluation)
                        if reference
                        else matcher.match(part, evaluation=evaluation)
                    )
                except DiagnosticError as error:
                    details = dict(error.diagnostic.details)
                    position = details.get("position")
                    if position is not None:
                        details["capture_position"] = position
                        try:
                            details["position"] = str(token.begin + int(position))
                        except ValueError:
                            details["capture_begin"] = str(token.begin)
                    details["token_kind"] = token.kind
                    error.diagnostic = replace(error.diagnostic, details=tuple(details.items()))
                    evaluation.record(error.diagnostic)
                    raise
                if capture is None:
                    message = "The capture matcher rejected the selected token."
                    diagnostic = Diagnostic(
                        "token-capture-rejected", message, (("position", str(token.begin)), ("token_kind", token.kind))
                    )
                    evaluation.record(diagnostic)
                    raise ContractError(message, diagnostic=diagnostic)
                capture = capture.remap(lambda position, _e: token.begin + position, evaluation)
            evaluation.consume(bytes=32)
            output.append(CapturedToken(token, capture))
        evaluation.consume(bytes=32 + 8 * len(output))
        published = CapturedTokenization(tuple(output), result.failure)
        CAPTURED_TOKENIZATION_RESULT.check(self.observation.result, published, evaluation)
        query = CAPTURED_TOKENIZATION_RESULT.query
        assert query is not None
        validation = query.open(evaluation)
        validation.receive(values, evaluation)
        validation.publish(published, None, True, evaluation)
        return published


class LexerBuilder[S: Hashable](LexicalBuilder[S, Lexer[S]]):
    def __init__(
        self,
        domain: FiniteSymbols[S],
        finish: Callable[[LexicalIR], Lexer[S]],
        runtime: InputRuntime[S, Tokenization],
    ) -> None:
        super().__init__(domain, finish)
        self._runtime = runtime

    def rule(self, name: str, words: Iterable[Iterable[S]] | AlgebraicIR | MachineIR, *, skip: bool = False) -> None:
        if isinstance(words, (AlgebraicIR, MachineIR)):
            self.rule_ir(
                name,
                language_rule(words, name, skip=skip, planner=self._runtime.planner, checkers=self._runtime.checkers),
            )
        else:
            super().rule(name, words, skip=skip)


class LexerSession[S: Hashable]:
    """A lexer publishes tokens on each chunk; its boundary and ownership come from the bound query."""

    def __init__(self, stream: WordStream[S, Tokenization], evaluation: Evaluation) -> None:
        self._stream, self.evaluation = stream, evaluation

    @property
    def closed(self) -> bool:
        return self._stream.closed

    @property
    def pending_size(self) -> int:
        return self._stream.pending_size

    @property
    def position(self) -> int:
        return self._stream.position

    def close(self) -> None:
        self._stream.close()

    def feed(self, word: Iterable[S]) -> Tokenization:
        result = self._stream.feed(word)
        if isinstance(result, Pending):
            error = ContractError("Lexer continuations publish a tokenization for every chunk.")
            close_all((self,), self.evaluation, failure=error)
            raise error
        return result

    def finish(self) -> Tokenization:
        return self._stream.finish()
