"""Budget and diagnostic conversion at native batch-kernel boundaries."""

from collections.abc import Generator
from contextlib import contextmanager
from struct import pack, unpack

from naughtynodes._native import ExecutionError as NativeExecutionError
from naughtynodes._native import Integer, Limits, Usage, failure_code, failure_location, resource_usage
from naughtynodes._native import ResourceLimit as NativeResourceLimit
from naughtynodes._native import Undefined as NativeUndefined
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, ResourceLimit, SourceMap, Undefined
from naughtynodes.foundation.evaluation import Evaluation

_RESOURCE = "native"


def limits(evaluation: Evaluation) -> Limits:
    remaining = evaluation.remaining

    def bounded(value: int | None) -> int | None:
        return None if value is None else min(value, (1 << 64) - 1)

    return Limits(
        bounded(remaining.max_operations),
        bounded(remaining.max_states),
        bounded(remaining.max_transitions),
        bounded(remaining.max_bytes),
    )


def charge(evaluation: Evaluation, usage: Usage) -> None:
    evaluation.consume(
        operations=usage.operations, states=usage.states, transitions=usage.transitions, bytes=usage.bytes
    )


def to_integer(value: int, evaluation: Evaluation) -> Integer:
    """Binary transfer preserves arbitrary precision, independent of Python's decimal digit limit."""
    if type(value) is not int:
        raise ContractError("Native integer constants must be integers, not Boolean values.")
    count = (value.bit_length() + 31) // 32
    evaluation.ensure_available(bytes=count * 4)
    evaluation.consume(operations=count + 1)
    limbs: tuple[int, ...] = unpack(f"<{count}I", abs(value).to_bytes(count * 4, "little"))
    return Integer(value < 0, limbs)


def from_integer(value: Integer) -> int:
    limbs = value.limbs
    magnitude = int.from_bytes(pack(f"<{len(limbs)}I", *limbs), "little")
    return -magnitude if value.negative else magnitude


def observe(evaluation: Evaluation, identity: int, *, states: int, transitions: int, bytes: int) -> None:
    evaluation.observe((_RESOURCE, identity), states=states, transitions=transitions, bytes=bytes)


def validate_word(word: tuple[int, ...], evaluation: Evaluation, *, offset: int = 0) -> None:
    """Reject values that nanobind cannot pass to uint32 before entering a native batch."""
    for position, label in enumerate(word, offset):
        evaluation.consume(operations=1)
        if type(label) is not int or not 0 <= label <= (1 << 32) - 1:
            diagnostic = Diagnostic(
                "input-domain", "Native symbol indices must be uint32 integers.", (("position", str(position)),)
            )
            evaluation.record(diagnostic)
            raise ContractError(diagnostic.message, diagnostic=diagnostic)


@contextmanager
def native_errors(evaluation: Evaluation, source_map: SourceMap | None = None) -> Generator[None]:
    try:
        yield
    except (NativeResourceLimit, NativeExecutionError) as error:
        usage = resource_usage(error)
        charge(evaluation, usage)
        location = failure_location(error)
        details = tuple(
            (name, str(value))
            for name in ("position", "location", "rule", "field", "instruction")
            if (value := getattr(location, name)) is not None
        )
        if source_map is not None:
            details = source_map.describe(details)
        diagnostic = Diagnostic(
            "ResourceLimit" if isinstance(error, NativeResourceLimit) else failure_code(error),
            str(error),
            details
            + tuple((name, str(getattr(usage, name))) for name in ("operations", "states", "transitions", "bytes")),
        )
        evaluation.record(diagnostic)
        kind = (
            ResourceLimit
            if isinstance(error, NativeResourceLimit)
            else Undefined
            if isinstance(error, NativeUndefined)
            else ContractError
        )
        raise kind(str(error), diagnostic=diagnostic) from error
