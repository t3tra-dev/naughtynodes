"""Ordered regular-language lexer programs, independent of source IRs and execution layouts."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self
from uuid import UUID, uuid4

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, Snapshot, Stage, Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Call, IRHandle, OperationContract, Ref
from naughtynodes.foundation.ir import Transaction
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.lexical import Token, Tokenization, lexer_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class LexicalPattern:
    """A rule's prefix recognizer, copied into this stage by a dedicated adapter."""

    rows: tuple[tuple[tuple[int, int], ...], ...]
    finals: frozenset[int]
    initial: int = 0
    _identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def observe(self, evaluation: Evaluation) -> None:
        key = ("lexical-pattern", self._identity)
        if evaluation.has_observed(key):
            return
        edges = 0
        for row in self.rows:
            evaluation.consume(operations=1 + len(row))
            edges += len(row)
        evaluation.observe(
            key,
            states=len(self.rows),
            transitions=edges,
            bytes=32 + 16 * len(self.rows) + 16 * edges + 8 * len(self.finals),
        )

    def longest(self, word: tuple[int, ...], begin: int, evaluation: Evaluation) -> int:
        state, accepted = self.initial, begin
        for cursor in range(begin, len(word)):
            target: int | None = None
            for event, destination in self.rows[state]:
                evaluation.consume(operations=1)
                if event == word[cursor]:
                    target = destination
                    break
            if target is None:
                break
            state = target
            if state in self.finals:
                accepted = cursor + 1
        return accepted


@dataclass(frozen=True, slots=True)
class LexicalRule:
    name: str
    pattern: LexicalPattern
    skip: bool = False


@dataclass(frozen=True, slots=True)
class LexicalBody:
    domain: Type[object]
    rules: tuple[LexicalRule, ...]
    kinds: Type[object]
    _identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def observe(self, evaluation: Evaluation) -> None:
        key = ("lexical", self._identity)
        if evaluation.has_observed(key):
            return
        size = 32
        for rule in self.rules:
            evaluation.consume(operations=1)
            rule.pattern.observe(evaluation)
            size += 48 + len(rule.name)
        evaluation.observe(key, bytes=size)

    @property
    def observation(self) -> Observation | None:
        return lexer_schema(self.domain, self.kinds).observation

    def __post_init__(self) -> None:
        # These records define the grammar read by both the reference evaluator
        # and lowering adapters; inherited behavior cannot redefine that grammar.
        if type(self.rules) is not tuple or any(type(rule) is not LexicalRule for rule in self.rules):
            raise ContractError("Lexical programs require an immutable tuple of exact LexicalRule records.")
        size = self.domain.context.domain_size(self.domain)
        if size is None or len({rule.name for rule in self.rules}) != len(self.rules):
            raise ContractError("Lexer rules need a finite domain and unique names.")
        lexer_schema(self.domain, self.kinds)
        if self.domain.context.domain_values(self.kinds) != tuple(rule.name for rule in self.rules if not rule.skip):
            raise ContractError("Public token kinds must match the non-skipped rules in order.")
        for rule in self.rules:
            if type(rule.name) is not str or not rule.name or type(rule.skip) is not bool:
                raise ContractError("Invalid lexical rule declaration.")
            pattern = rule.pattern
            if type(pattern) is not LexicalPattern:
                raise ContractError("Lexical rules require exact LexicalPattern records; use a construction adapter.")
            if (
                type(pattern.rows) is not tuple
                or not pattern.rows
                or type(pattern.finals) is not frozenset
                or type(pattern.initial) is not int
                or not 0 <= pattern.initial < len(pattern.rows)
                or any(type(q) is not int or not 0 <= q < len(pattern.rows) for q in pattern.finals)
            ):
                raise ContractError("Invalid lexical prefix recognizer.")
            if pattern.initial in pattern.finals:
                raise ContractError("Lexical rules must accept only nonempty words.")
            for row in pattern.rows:
                if type(row) is not tuple:
                    raise ContractError("Lexical rows must be immutable.")
                labels: set[int] = set()
                for edge in row:
                    if type(edge) is not tuple or len(edge) != 2:
                        raise ContractError("Invalid lexical edge.")
                    event, target = edge
                    if (
                        type(event) is not int
                        or type(target) is not int
                        or not 0 <= event < size
                        or not 0 <= target < len(pattern.rows)
                        or event in labels
                    ):
                        raise ContractError("Lexical edges must be deterministic and in the declared domain.")
                    labels.add(event)

    def tokenize(self, word: tuple[int, ...], evaluation: Evaluation) -> Tokenization:
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        for position, i in enumerate(word):
            evaluation.consume(operations=1)
            if type(i) is not int or not 0 <= i < size:
                message = "Lexer input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        evaluation.consume(bytes=32)
        tokens: list[Token] = []
        position = 0
        while position < len(word):
            selected: LexicalRule | None = None
            length = 0
            for rule in self.rules:
                end = rule.pattern.longest(word, position, evaluation)
                if end - position > length:
                    selected, length = rule, end - position
            if selected is None:
                evaluation.consume(bytes=32 + 8 * len(tokens))
                return Tokenization(tuple(tokens), position)
            if not selected.skip:
                evaluation.consume(operations=1, bytes=40)
                tokens.append(Token(selected.name, position, position + length))
            position += length
        evaluation.consume(bytes=32 + 8 * len(tokens))
        return Tokenization(tuple(tokens))


def _publish(context: Context, body: LexicalBody, evaluation: Evaluation) -> None:
    if body.domain.context is not context:
        raise ContractError("Lexical body belongs to another context.")
    require_immutable(body, evaluation)


STAGE = Stage(DefinitionKey("naughtynodes", "lexical-program"), LexicalBody, validate=_publish)


@dataclass(frozen=True, slots=True)
class LexicalIR(IRHandle[LexicalBody]):
    domain: Type[object]
    kinds: Type[object]

    @property
    def schema(self) -> MachineSchema:
        return lexer_schema(self.domain, self.kinds)

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE or self.domain.context is not self.context:
            raise ContractError("Invalid lexical stage or domain.")
        lexer_schema(self.domain, self.kinds)

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[LexicalBody]:
        snapshot = super(LexicalIR, self).inspect_snapshot(evaluation)
        if snapshot.body.domain != self.domain or snapshot.body.kinds != self.kinds:
            raise ContractError("Lexical execution changed its input or token domain.")
        snapshot.body.observe(evaluation)
        return snapshot


class LexicalBuilder[S: Hashable, R]:
    def __init__(self, domain: FiniteSymbols[S], finish: Callable[[LexicalIR], R]) -> None:
        self.domain = domain
        self._finish = finish
        self._rules: list[LexicalIR] = []
        self._names: set[str] = set()
        self._open = True

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("Lexical builder is closed.")

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._open = False

    def rule_ir(self, name: str, source: LexicalIR) -> None:
        """Append a single-rule lexical program, including a deferred adapter result."""
        self._require_open()
        if source.domain != self.domain.type or source.context is not self.domain.context:
            raise ContractError("Lexical rule belongs to another domain or context.")
        if type(name) is not str or not name or name in self._names:
            raise ContractError("Lexer rules need unique, nonempty names.")
        self._names.add(name)
        self._rules.append(source)

    def rule(self, name: str, words: Iterable[Iterable[S]], *, skip: bool = False) -> None:
        self._require_open()
        rows: list[dict[int, int]] = [{}]
        finals: set[int] = set()
        for word in words:
            indices = tuple(self.domain.index(symbol) for symbol in word)
            if not indices:
                raise ContractError("Lexical words must be nonempty.")
            state = 0
            for event in indices:
                if event not in rows[state]:
                    rows[state][event] = len(rows)
                    rows.append({})
                state = rows[state][event]
            finals.add(state)
        pattern = LexicalPattern(tuple(tuple(sorted(row.items())) for row in rows), frozenset(finals))
        kinds = FiniteSymbols(() if skip else (name,), context=self.domain.context).type
        body = LexicalBody(self.domain.type, (LexicalRule(name, pattern, skip),), kinds)
        snapshot = Transaction[LexicalBody](self.domain.context, STAGE, lambda _: None).commit(body)
        self.rule_ir(
            name, LexicalIR(Ref.ready(self.domain.context, STAGE, snapshot, lambda _: None), self.domain.type, kinds)
        )

    def finish(self) -> R:
        self._require_open()
        sources, names = tuple(self._rules), frozenset(self._names)
        domain = self.domain
        visible: list[str] = []
        for source in sources:
            values = domain.context.domain_values(source.kinds)
            assert values is not None
            visible.extend(str(value) for value in values)
        kinds = FiniteSymbols(tuple(visible), context=domain.context).type

        def execute(evaluation: Evaluation) -> Snapshot[LexicalBody]:
            collected: list[LexicalRule] = []
            for source in sources:
                for rule in evaluation.snapshot(source).body.rules:
                    evaluation.consume(operations=1, bytes=16)
                    collected.append(rule)
                    # LexicalBody checks the copied recognizers at its publication boundary.
                    for row in rule.pattern.rows:
                        evaluation.consume(operations=1 + len(row), bytes=16 * len(row))
            evaluation.consume(bytes=32 + 8 * len(collected))
            rules = tuple(collected)
            body = LexicalBody(domain.type, rules, kinds)
            if frozenset(rule.name for rule in rules) != names or len(rules) != len(sources):
                raise ContractError("Lexical rule adapter changed its declared rule names.")
            return Transaction[LexicalBody](domain.context, STAGE, lambda _: None).commit(body, evaluation=evaluation)

        contract = OperationContract(
            DefinitionKey("naughtynodes.lexical", "ordered-rules"), (STAGE,) * len(sources), STAGE
        )
        self._open = False
        return self._finish(
            LexicalIR(
                Ref.deferred(
                    Call(
                        domain.context,
                        contract,
                        tuple(source.reference for source in sources),
                        execute,
                        lambda _: None,
                        observation=lexer_schema(domain.type, kinds).observation,
                    )
                ),
                domain.type,
                kinds,
            )
        )
