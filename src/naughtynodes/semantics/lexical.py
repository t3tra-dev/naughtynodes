"""Lexical observation and configuration contracts, independent of IR stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import InputWindow, Observation, QueryContract, ResultContract
from naughtynodes.semantics.captures import CAPTURE_RESULT, CaptureMatch, Span, capture_schema
from naughtynodes.transition import MachineSchema

TOKENIZATION = DefinitionKey("naughtynodes.observation", "maximal-munch-tokens")
CAPTURED_TOKENIZATION = DefinitionKey("naughtynodes.observation", "captured-maximal-munch-tokens")


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    begin: int
    end: int


@dataclass(frozen=True, slots=True)
class Tokenization:
    tokens: tuple[Token, ...]
    failure: int | None = None


@dataclass(frozen=True, slots=True)
class CapturedToken:
    token: Token
    capture: CaptureMatch | None


@dataclass(frozen=True, slots=True)
class CapturedTokenization:
    tokens: tuple[CapturedToken, ...]
    failure: int | None = None


def _plain(value: object, evaluation: Evaluation) -> Tokenization:
    if not isinstance(value, CapturedTokenization) or type(value.tokens) is not tuple:
        raise ContractError("Expected an immutable captured tokenization.")
    evaluation.consume(operations=len(value.tokens), bytes=32 + 8 * len(value.tokens))
    if any(not isinstance(cast(object, token), CapturedToken) for token in value.tokens):
        raise ContractError("Invalid captured token entry.")
    return Tokenization(tuple(token.token for token in value.tokens), value.failure)


def _captured(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != DefinitionKey("naughtynodes", "captured-tokenization") or len(domain.parameters) < 2:
        raise ContractError("Captured tokens require their declared rule/group domains.")
    tokens, annotated, *groups = domain.parameters
    names = domain.context.domain_values(annotated)
    if names is None or len(names) != len(groups):
        raise ContractError("Captured rules and group domains differ.")
    plain = _plain(value, evaluation)
    _tokenization(tokens, plain, evaluation)
    assert isinstance(value, CapturedTokenization)
    for entry in value.tokens:
        evaluation.consume(operations=1)
        index = domain.context.domain_index(annotated, entry.token.kind)
        if index is None:
            if entry.capture is not None:
                raise ContractError("Unannotated token rule returned a capture.")
            continue
        capture = entry.capture
        if capture is None or capture.span != Span(entry.token.begin, entry.token.end):
            raise ContractError("Capture must cover exactly the selected token.")
        CAPTURE_RESULT.check(capture_schema(annotated, groups[index]).output, capture, evaluation)


def _captured_query(value: object, window: InputWindow, evaluation: Evaluation) -> None:
    _query(_plain(value, evaluation), window, evaluation)


CAPTURED_TOKENIZATION_RESULT = ResultContract(
    DefinitionKey("naughtynodes.results", "captured-tokenization"),
    _captured,
    QueryContract(lambda value, e: _extent(value, e), _captured_query),
)


def _tokenization(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if (
        domain.definition != DefinitionKey("naughtynodes", "tokenization")
        or len(domain.parameters) != 1
        or not isinstance(value, Tokenization)
    ):
        raise ContractError("Tokenization result does not match its declared observation domain.")
    if type(value.tokens) is not tuple:
        raise ContractError("Tokenization must contain an immutable token sequence.")
    end = 0
    for token in value.tokens:
        evaluation.consume(operations=1)
        if (
            not isinstance(cast(object, token), Token)
            or type(token.kind) is not str
            or type(token.begin) is not int
            or type(token.end) is not int
            or not end <= token.begin < token.end
        ):
            raise ContractError("Tokenization contains an invalid or overlapping token range.")
        if domain.context.domain_index(domain.parameters[0], token.kind) is None:
            raise ContractError("Token kind is outside the declared public token domain.")
        end = token.end
    if value.failure is not None and (type(value.failure) is not int or value.failure < end):
        raise ContractError("Tokenization contains an invalid failure position.")


def _extent(value: object, evaluation: Evaluation) -> int:
    if not isinstance(value, (tuple, str, bytes)):
        raise ContractError("Tokenization requires an input sequence with explicit position units.")
    return len(cast(tuple[object, ...] | str | bytes, value))


def _query(value: object, window: InputWindow, evaluation: Evaluation) -> None:
    if not isinstance(value, Tokenization):
        raise ContractError("Expected a tokenization observation.")
    end = window.received if window.committed is None else window.committed
    for token in value.tokens:
        evaluation.consume(operations=1)
        if not window.previous <= token.begin < token.end <= end:
            raise ContractError("Token range is outside the newly committed input window.")
    if value.failure is not None:
        if (
            not window.terminal
            or not window.previous <= value.failure <= window.received
            or (window.committed is not None and value.failure != window.committed)
        ):
            raise ContractError("Lexer failure must terminate at a received input position.")
    elif window.terminal and end != window.received:
        raise ContractError("Successful terminal tokenization must commit all received input.")


TOKENIZATION_RESULT = ResultContract(
    DefinitionKey("naughtynodes.results", "tokenization"), _tokenization, QueryContract(_extent, _query)
)


@dataclass(frozen=True, slots=True)
class LexerConfig:
    location: int
    begin: int
    cursor: int
    accepted_end: int | None = None
    rule: int | None = None


def tokenization_type(kinds: Type[object]) -> Type[Tokenization]:
    names = kinds.context.domain_values(kinds)
    if names is None or any(type(name) is not str or not name for name in names):
        raise ContractError("Public token kinds require an explicit domain of nonempty names.")
    return kinds.context.intern_type(DefinitionKey("naughtynodes", "tokenization"), Tokenization, parameters=(kinds,))


def lexer_schema(domain: Type[object], kinds: Type[object]) -> MachineSchema:
    context = domain.context
    if kinds.context is not context:
        raise ContractError("Lexer input and token domains must share a context.")
    result = tokenization_type(kinds)
    return MachineSchema(
        context.intern_type(DefinitionKey("naughtynodes", "lexer-cursor"), LexerConfig),
        domain,
        result,
        DefinitionKey("naughtynodes", "longest-then-rule-order"),
        DefinitionKey("naughtynodes", "scan-to-end-or-first-failure"),
        observation=Observation(TOKENIZATION, domain, result),
    )


def captured_tokenization_observation(
    origin: Observation, annotated: Type[object], groups: tuple[Type[object], ...]
) -> Observation:
    domain = origin.input
    if origin.meaning != TOKENIZATION or len(origin.result.parameters) != 1:
        raise ContractError("Token captures require a declared lexical observation.")
    if annotated.context is not domain.context or any(group.context is not domain.context for group in groups):
        raise ContractError("Captured token domains must share one context.")
    names = domain.context.domain_values(annotated)
    if names is None or len(names) != len(groups) or any(type(name) is not str or not name for name in names):
        raise ContractError("Captured token rules need distinct names and one group domain each.")
    result = domain.context.intern_type(
        DefinitionKey("naughtynodes", "captured-tokenization"),
        CapturedTokenization,
        parameters=(origin.result, annotated, *groups),
    )
    return Observation(CAPTURED_TOKENIZATION, domain, result)
