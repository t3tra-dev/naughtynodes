"""Owned boundary-trace layout with a persistent, checked capture observation."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import cast
from uuid import UUID, uuid4

from naughtynodes._native import TransducerTable
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.capture_trace import RANGES, TRACE, ranges
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, object_fields
from naughtynodes.encoded.transducer import SUBSEQUENTIAL_STORAGE
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.semantics.captures import CAPTURE_RESULT, CaptureMatch, capture_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema

LAYOUT = DefinitionKey("naughtynodes.encoded", "captured-boundary-trace")
MATCH = DefinitionKey("naughtynodes.encoded", "capture-match")


@dataclass(frozen=True, slots=True, init=False)
class CaptureTrace:
    inner: EncodedBody
    identity: UUID

    def __init__(self) -> None:
        raise ConstructionError("Capture traces require checked construction.")

    @staticmethod
    def build(inner: EncodedBody, evaluation: Evaluation) -> "CaptureTrace":
        if inner.storage.contract is not SUBSEQUENTIAL_STORAGE or inner.output_symbols is None:
            raise ContractError("Capture traces require an owned subsequential table.")
        domain = inner.output_symbols
        size = domain.context.domain_size(domain)
        if (
            size is None
            or size % 2 != 1
            or domain.python_type is not int
            or domain.context.domain_values(domain) is not None
        ):
            raise ContractError("Capture trace events require an opaque odd-sized index domain.")
        inner.storage.observe(evaluation)
        table = inner.data
        assert isinstance(table, TransducerTable)
        evaluation.consume(
            operations=table.state_count + table.transition_count,
            bytes=2 * table.byte_count,
        )
        offsets, targets = table.offsets, table.targets
        emission_offsets, emissions = table.emission_offsets, table.emissions
        final_offsets, final_outputs, finals = table.final_offsets, table.final_outputs, table.finals
        count = (size - 1) // 2

        def advance(
            phases: tuple[int, ...], events: list[int], begin: int, end: int, terminal: bool
        ) -> tuple[int, ...]:
            evaluation.consume(operations=count + 1, bytes=16 * count)
            following = list(phases)
            if not terminal:
                if begin == end or events[end - 1] != 0:
                    raise ContractError("Each capture transition must end with exactly one input advance.")
                end -= 1
            previous = 0
            for i in range(begin, end):
                evaluation.consume(operations=1)
                event = events[i]
                if not previous < event < size:
                    raise ContractError("Capture boundary tags must be canonical and cannot advance at EOF.")
                previous = event
                group, closing = divmod(event - 1, 2)
                if following[group] != (1 if closing else 0):
                    raise ContractError("Invalid capture trace lifecycle.")
                following[group] += 1
            if terminal and 1 in following:
                raise ContractError("Accepting capture trace leaves a group open.")
            return tuple(following)

        evaluation.consume(states=1, bytes=96 + 8 * count)
        initial = table.initial, (0,) * count
        pending, seen = [initial], {initial}
        for q, phases in pending:
            if finals[q]:
                advance(phases, final_outputs, final_offsets[q], final_offsets[q + 1], True)
            for edge in range(offsets[q], offsets[q + 1]):
                evaluation.consume(operations=1, transitions=1, bytes=24)
                updated = advance(phases, emissions, emission_offsets[edge], emission_offsets[edge + 1], False)
                following = targets[edge], updated
                if following not in seen:
                    evaluation.consume(states=1, bytes=64 + 8 * count)
                    pending.append(following)
                    seen.add(following)
        evaluation.consume(bytes=64)
        payload = object.__new__(CaptureTrace)
        object.__setattr__(payload, "inner", inner)
        object.__setattr__(payload, "identity", uuid4())
        return payload


def _validate(binding: LayoutBinding, payload: CaptureTrace) -> None:
    schema, groups = binding
    inner = payload.inner
    names = None if groups is None else groups.context.domain_values(groups)
    if (
        groups is None
        or groups.context is not schema.input.context
        or names is None
        or any(type(name) is not str or not name for name in names)
        or schema != capture_schema(schema.input, groups)
        or inner.schema.input != schema.input
        or inner.output_symbols is None
        or inner.storage.contract is not SUBSEQUENTIAL_STORAGE
        or inner.output_symbols.context.domain_size(inner.output_symbols) != 1 + 2 * len(names)
    ):
        raise ContractError("Capture layout requires matching input, groups and checked trace events.")


STORAGE = StorageContract(
    LAYOUT,
    CaptureTrace,
    _validate,
    lambda p: (Resident(("capture-trace", p.identity), bytes=64),),
    children=lambda p: (p.inner.storage,),
)


def kernels() -> Kernels[EncodedBody, tuple[int, ...], CaptureMatch | None]:
    registry = Kernels[EncodedBody, tuple[int, ...], CaptureMatch | None](
        MATCH, STAGE, result=CAPTURE_RESULT, inputs=INDEX_WORD_INPUT
    )
    words = transduction_kernels()

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> CaptureMatch | None:
        payload, groups = snapshot.body.data, snapshot.body.output_symbols
        assert isinstance(payload, CaptureTrace) and groups is not None
        names = snapshot.context.domain_values(groups)
        assert names is not None
        evaluation.consume(bytes=32)
        trace = words.run(EncodedIR.from_body(payload.inner), word, evaluation)
        return ranges(cast(tuple[str, ...], names), trace, evaluation)

    registry.register(Kernel(LAYOUT, lambda s: s.body.storage.contract is STORAGE, run))
    return registry


def _schema(
    domain: Type[object], groups: Type[object] | None, model: object, _archive: ArtifactContext
) -> MachineSchema:
    object_fields(model, set())
    if groups is None:
        raise ContractError("Capture artifacts require group names.")
    return capture_schema(domain, groups)


def _children(body: EncodedBody, _archive: ArtifactContext) -> Iterable[EncodedBody]:
    assert isinstance(body.data, CaptureTrace)
    yield body.data.inner


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    if body.storage.contract is not STORAGE or not isinstance(body.data, CaptureTrace):
        raise ContractError("Capture codec requires its checked storage owner.")
    return {"trace": archive.reference(body.data.inner)}


def _decode(binding: LayoutBinding, raw: object, archive: ArtifactContext) -> EncodedBody:
    record = object_fields(raw, {"trace"})
    payload = CaptureTrace.build(archive.body(record["trace"]), archive.evaluation)
    return EncodedBody(STORAGE.publish(binding, payload))


CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "captured-boundary-trace"),
    LAYOUT,
    _schema,
    _encode,
    _decode,
    requires=(TRACE, RANGES),
    children=_children,
)
