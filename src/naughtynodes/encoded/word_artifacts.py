"""Word layout codecs share the enclosing artifact's domains and factor owners."""

from collections.abc import Iterable

from naughtynodes._native import TransducerTable
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.encoded.repr import EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, array_values, index_value, object_fields
from naughtynodes.encoded.transducer import (
    RELABELLED_LAYOUT,
    RELABELLED_STORAGE,
    SUBSEQUENTIAL_STORAGE,
    SUBSEQUENTIAL_TABLE,
    RelabelledTable,
)
from naughtynodes.encoded.word_pipeline import LAYOUT, STORAGE, WordPipeline, pipeline_schema
from naughtynodes.foundation import DefinitionKey, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.semantics.words import subsequential_schema
from naughtynodes.transition import MachineSchema


def _schema(
    domain: Type[object], output: Type[object] | None, model: object, _archive: ArtifactContext
) -> MachineSchema:
    object_fields(model, set())
    if output is None:
        raise ContractError("Subsequential artifacts require an output domain.")
    return subsequential_schema(domain, output)


_ARRAYS = ("offsets", "targets", "inputs", "finals", "emission_offsets", "emissions", "final_offsets", "final_outputs")


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    table = body.data
    if not isinstance(table, TransducerTable) or body.storage.contract is not SUBSEQUENTIAL_STORAGE:
        raise ContractError("Subsequential codec requires its registered native owner.")
    archive.evaluation.consume(operations=table.state_count + table.transition_count)
    arrays = (
        table.offsets,
        table.targets,
        table.inputs,
        table.finals,
        table.emission_offsets,
        table.emissions,
        table.final_offsets,
        table.final_outputs,
    )
    archive.evaluation.consume(operations=sum(map(len, arrays)), bytes=4 * sum(map(len, arrays)))
    return {"initial": table.initial, **dict(zip(_ARRAYS, arrays, strict=True))}


def _decode(binding: LayoutBinding, value: object, archive: ArtifactContext) -> EncodedBody:
    schema, output = binding
    assert output is not None
    record = object_fields(value, {"initial", *_ARRAYS})
    arrays: list[list[int]] = []
    for name in _ARRAYS:
        raw = array_values(record[name])
        archive.evaluation.consume(operations=len(raw), bytes=8 * len(raw))
        arrays.append([index_value(v, 1 if name == "finals" else (1 << 32) - 1) for v in raw])
    native_bytes = TransducerTable.storage_size(len(arrays[3]), len(arrays[1]), len(arrays[5]) + len(arrays[7]))
    archive.evaluation.ensure_available(states=len(arrays[3]), transitions=len(arrays[1]), bytes=native_bytes)
    table = TransducerTable(
        schema.input.context.native,
        schema.input.identity,
        output.identity,
        index_value(record["initial"]),
        *arrays,
    )
    return EncodedBody(SUBSEQUENTIAL_STORAGE.publish(binding, table, trusted_native=True))


SUBSEQUENTIAL_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "subsequential-csr"), SUBSEQUENTIAL_TABLE, _schema, _encode, _decode
)


def _encode_relabelled(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    payload = body.data
    assert isinstance(payload, RelabelledTable)
    archive.evaluation.consume(operations=len(payload.inputs) + len(payload.outputs))
    return {"inner": archive.reference(payload.inner), "inputs": payload.inputs, "outputs": payload.outputs}


def _relabelled_children(body: EncodedBody, _archive: ArtifactContext) -> Iterable[EncodedBody]:
    assert isinstance(body.data, RelabelledTable)
    yield body.data.inner


def _decode_relabelled(binding: LayoutBinding, value: object, archive: ArtifactContext) -> EncodedBody:
    record = object_fields(value, {"inner", "inputs", "outputs"})
    inner = archive.body(record["inner"])
    maps: list[tuple[int, ...]] = []
    for name in ("inputs", "outputs"):
        raw = array_values(record[name])
        archive.evaluation.consume(operations=len(raw), bytes=8 * len(raw))
        maps.append(tuple(index_value(v) for v in raw))
    return EncodedBody(RELABELLED_STORAGE.publish(binding, RelabelledTable(inner, *maps)))


RELABELLED_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "relabelled-subsequential"),
    RELABELLED_LAYOUT,
    _schema,
    _encode_relabelled,
    _decode_relabelled,
    children=_relabelled_children,
)


def _pipeline_schema(
    domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext
) -> MachineSchema:
    record = object_fields(model, {"factors"})
    factors = tuple(archive.body(raw) for raw in array_values(record["factors"]))
    if not factors or factors[0].schema.input != domain or symbols_of(factors[-1].schema.output) != output:
        raise ContractError("Pipeline artifact changed its observation domains.")
    assert output is not None
    return pipeline_schema(domain, output)


def _describe_pipeline(body: EncodedBody, archive: ArtifactContext) -> object:
    payload = body.data
    assert isinstance(payload, WordPipeline)
    archive.evaluation.consume(operations=len(payload.factors), bytes=8 * len(payload.factors))
    return {"factors": [archive.reference(f.body) for f in payload.factors]}


def _pipeline_children(body: EncodedBody, _archive: ArtifactContext) -> Iterable[EncodedBody]:
    assert isinstance(body.data, WordPipeline)
    yield from (factor.body for factor in body.data.factors)


def _check_pipeline(body: EncodedBody, model: object, archive: ArtifactContext) -> bool:
    payload = body.data
    assert isinstance(payload, WordPipeline)
    records = array_values(object_fields(model, {"factors"})["factors"])
    if len(records) != len(payload.factors):
        return False
    for raw, factor in zip(records, payload.factors, strict=True):
        archive.evaluation.consume(operations=1)
        if archive.body(raw).storage is not factor.body.storage:
            return False
    return body.schema == pipeline_schema(
        payload.factors[0].body.schema.input, symbols_of(payload.factors[-1].body.schema.output)
    )


def _encode_pipeline(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    payload = body.data
    assert isinstance(payload, WordPipeline)
    return {"factors": [archive.reference(f.body) for f in payload.factors]}


def _decode_pipeline(binding: LayoutBinding, raw: object, archive: ArtifactContext) -> EncodedBody:
    records = array_values(object_fields(raw, {"factors"})["factors"])
    archive.evaluation.consume(operations=len(records), bytes=8 * len(records))
    factors = tuple(archive.snapshot(record) for record in records)
    return EncodedBody(STORAGE.publish(binding, WordPipeline(factors)))


PIPELINE_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "word-pipeline"),
    LAYOUT,
    _pipeline_schema,
    _encode_pipeline,
    _decode_pipeline,
    describe=_describe_pipeline,
    check_model=_check_pipeline,
    children=_pipeline_children,
)
