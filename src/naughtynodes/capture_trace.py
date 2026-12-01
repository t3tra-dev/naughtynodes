"""Canonical boundary traces and capture observations, independent of their IR/layout producers."""

from typing import cast

from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.ir import Attribute
from naughtynodes.semantics.captures import CaptureMatch, Span

TRACE = DefinitionKey("naughtynodes.capture", "boundary-trace")
RANGES = DefinitionKey("naughtynodes.capture", "trace-ranges")


def trace(value: object, _provenance: Attribute, evaluation: Evaluation) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, CaptureMatch) or value.span.begin != 0:
        raise ContractError("Boundary traces require a full match beginning at zero.")
    events: dict[int, list[int]] = {}
    for i, (_, span) in enumerate(value.groups):
        evaluation.consume(operations=1)
        if span is not None:
            evaluation.consume(bytes=64)
            events.setdefault(span.begin, []).append(1 + 2 * i)
            events.setdefault(span.end, []).append(2 + 2 * i)
    result: list[int] = []
    for position in range(value.span.end + 1):
        marks = events.get(position, ())
        evaluation.consume(operations=1 + len(marks), bytes=8 * len(marks))
        result.extend(marks)
        if position < value.span.end:
            evaluation.consume(bytes=8)
            result.append(0)
    evaluation.consume(bytes=8 * len(result))
    return tuple(result)


def ranges(names: tuple[str, ...], value: object, evaluation: Evaluation) -> CaptureMatch | None:
    if value is None:
        return None
    if type(value) is not tuple:
        raise ContractError("A boundary trace must be an immutable word.")
    evaluation.consume(bytes=32 + 32 * len(names))
    starts: list[int | None] = [None] * len(names)
    ends: list[int | None] = [None] * len(names)
    position, previous = 0, 0
    for event in cast(tuple[object, ...], value):
        evaluation.consume(operations=1)
        if type(event) is not int or not 0 <= event <= 2 * len(names):
            raise ContractError("Unknown capture trace event.")
        if event == 0:
            position += 1
            previous = 0
            continue
        if event <= previous:
            raise ContractError("Capture trace events must be canonical at each boundary.")
        previous = event
        group, closing = divmod(event - 1, 2)
        if (closing and (starts[group] is None or ends[group] is not None)) or (
            not closing and starts[group] is not None
        ):
            raise ContractError("Invalid capture trace lifecycle.")
        evaluation.consume(bytes=8)
        (ends if closing else starts)[group] = position
    if any(start is not None and end is None for start, end in zip(starts, ends, strict=True)):
        raise ContractError("Capture trace left a group open.")
    evaluation.consume(bytes=48 + 48 * len(names))
    return CaptureMatch(
        Span(0, position),
        tuple(
            (name, None if end is None else Span(cast(int, start), end))
            for name, start, end in zip(names, starts, ends, strict=True)
        ),
    )
