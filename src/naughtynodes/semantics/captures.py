"""Full-match observations with optional, single-occurrence capture ranges."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from naughtynodes.foundation import DefinitionKey, Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.semantics import InputWindow, Observation, QueryContract, ResultContract
from naughtynodes.transition import MachineSchema

CAPTURE_MATCH = DefinitionKey("naughtynodes.observation", "captured-full-match")
RESULT = DefinitionKey("naughtynodes", "capture-match")


@dataclass(frozen=True, slots=True)
class Span:
    begin: int
    end: int


@dataclass(frozen=True, slots=True)
class CaptureMatch:
    span: Span
    groups: tuple[tuple[str, Span | None], ...]

    def remap(self, boundary: Callable[[int, Evaluation], int], evaluation: Evaluation) -> CaptureMatch:
        """Use the current query's exact boundary mapping; absent groups remain absent."""

        def convert(span: Span) -> Span:
            evaluation.consume(operations=1, bytes=16)
            return Span(boundary(span.begin, evaluation), boundary(span.end, evaluation))

        span = convert(self.span)
        groups: list[tuple[str, Span | None]] = []
        for name, value in self.groups:
            evaluation.consume(bytes=24)
            groups.append((name, None if value is None else convert(value)))
        evaluation.consume(bytes=32 + 8 * len(groups))
        return CaptureMatch(span, tuple(groups))


def _span(value: object) -> bool:
    return (
        isinstance(value, Span)
        and type(value.begin) is int
        and type(value.end) is int
        and 0 <= value.begin <= value.end
    )


def _validate(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != RESULT or len(domain.parameters) != 1:
        raise ContractError("Capture results require a declared group domain.")
    names = domain.context.domain_values(domain.parameters[0])
    if names is None or any(type(name) is not str for name in names):
        raise ContractError("Capture group names must form a finite string domain.")
    if value is None:
        return
    if not isinstance(value, CaptureMatch) or not _span(value.span) or type(value.groups) is not tuple:
        raise ContractError("Invalid capture match result.")
    if len(value.groups) != len(names):
        raise ContractError("Capture groups do not match the declared names.")
    for name, entry in zip(names, value.groups, strict=True):
        evaluation.consume(operations=1)
        if type(entry) is not tuple or len(entry) != 2 or type(entry[0]) is not str or entry[0] != name:
            raise ContractError("Invalid capture group entry.")
        span = entry[1]
        if span is not None and (not _span(span) or not value.span.begin <= span.begin <= span.end <= value.span.end):
            raise ContractError("Capture range lies outside its match.")


def _extent(value: object, _evaluation: Evaluation) -> int:
    if not isinstance(value, (tuple, str, bytes)):
        raise ContractError("Captured matching requires an explicit input sequence.")
    return len(cast(tuple[object, ...] | str | bytes, value))


def _query(value: object, window: InputWindow, _evaluation: Evaluation) -> None:
    if not window.terminal:
        raise ContractError("Full-match captures are observable only at the input end.")
    if value is not None and (not isinstance(value, CaptureMatch) or value.span != Span(0, window.received)):
        raise ContractError("A captured full match must cover the complete input.")


CAPTURE_RESULT = ResultContract(
    DefinitionKey("naughtynodes.results", "capture-match"), _validate, QueryContract(_extent, _query)
)


def capture_schema(domain: Type[object], groups: Type[object]) -> MachineSchema:
    context = domain.context
    result = context.intern_type(RESULT, CaptureMatch, parameters=(groups,))
    config = context.intern_type(
        DefinitionKey("naughtynodes", "capture-cursor"), cast(type[tuple[object, ...]], tuple), parameters=(groups,)
    )
    return MachineSchema(
        config,
        domain,
        result,
        DefinitionKey("naughtynodes", "unique"),
        DefinitionKey("naughtynodes", "captured-full-match-end"),
        observation=Observation(CAPTURE_MATCH, domain, result),
    )
