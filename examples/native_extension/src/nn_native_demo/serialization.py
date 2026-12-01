"""The external package owns its codec, required definitions, and native reconstruction."""

from naughtynodes.encoded.repr import EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, Codecs, array_values, index_value, object_fields
from naughtynodes.foundation import DefinitionKey, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema
from nn_native_demo._dense import DenseTable
from nn_native_demo.layout import DENSE_LOOKUP, LAYOUT, STORAGE


def _schema(
    domain: Type[object], output: Type[object] | None, model: object, _archive: ArtifactContext
) -> MachineSchema:
    object_fields(model, set())
    if output is not None:
        raise ContractError("Dense Boolean artifacts do not emit words.")
    return acceptor_schema(domain)


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    table = body.data
    if not isinstance(table, DenseTable) or body.storage.contract is not STORAGE:
        raise ContractError("Dense codec requires its registered native owner.")
    evaluation.consume(operations=table.state_count * table.width + table.state_count)
    return {"initial": table.initial, "targets": table.targets, "finals": table.finals}


def _decode(binding: LayoutBinding, value: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, output = binding
    fields = object_fields(value, {"initial", "targets", "finals"})
    targets, finals = array_values(fields["targets"]), array_values(fields["finals"])
    width = schema.input.context.domain_size(schema.input)
    assert width is not None
    if not finals or len(finals) > (1 << 32) - 1 or len(targets) != len(finals) * width:
        raise ContractError("Invalid dense artifact dimensions.")
    evaluation.ensure_available(
        states=len(finals),
        transitions=sum(target != (1 << 32) - 1 for target in targets),
        bytes=DenseTable.storage_size(len(finals), width),
    )
    evaluation.consume(operations=len(targets) + len(finals))
    table = DenseTable(
        schema.input.context.identity,
        schema.input.identity,
        width,
        index_value(fields["initial"]),
        [index_value(value) for value in targets],
        [index_value(value, 1) for value in finals],
    )
    storage = STORAGE.publish((schema, output), table, trusted_native=True)
    return EncodedBody(storage)


CODEC = Codec(
    DefinitionKey("nn_native_demo.codec", "dense-json"), LAYOUT, _schema, _encode, _decode, (DENSE_LOOKUP.definition,)
)


def install(codecs: Codecs) -> None:
    codecs.register(CODEC)
