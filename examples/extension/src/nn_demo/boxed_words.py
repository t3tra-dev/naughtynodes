"""An externally owned Encoded word layout, with separately registered steps and artifact codec."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.encoded.repr import EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, object_fields
from naughtynodes.encoded.word_pipeline import WORD_STEPS, builtin_source
from naughtynodes.foundation import DefinitionKey, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSource


@dataclass(frozen=True, slots=True)
class Box:
    inner: EncodedBody
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)


def validate(binding: LayoutBinding, payload: Box) -> None:
    if binding != payload.inner.storage.binding:
        raise ContractError("Boxed words must preserve the inner layout's complete binding.")


LAYOUT = DefinitionKey("nn_demo.encoded", "boxed-words")
STORAGE = StorageContract(
    LAYOUT, Box, validate, lambda p: (Resident(p.identity, bytes=32),), children=lambda p: (p.inner.storage,)
)


def resolve(snapshot: Snapshot[object]) -> WordSource | None:
    body = snapshot.body
    if isinstance(body, EncodedBody) and body.storage.contract is STORAGE:
        assert isinstance(body.data, Box)
        inner = body.data.inner
        # This adapter exposes the inner native stepper while the published box owns its lifetime.
        return builtin_source(inner)
    return WORD_STEPS.resolve(snapshot)


STEPS = Capability(DefinitionKey("nn_demo.encoded", "boxed-word-steps"), resolve)


def schema(domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext) -> MachineSchema:
    inner = archive.body(object_fields(model, {"inner"})["inner"])
    if inner.schema.input != domain or inner.output_symbols != output:
        raise ContractError("Boxed artifact changed its observation domains.")
    return inner.schema


def describe(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    payload = body.data
    assert isinstance(payload, Box)
    return {"inner": archive.reference(payload.inner)}


def children(body: EncodedBody, _archive: ArtifactContext) -> Iterable[EncodedBody]:
    assert isinstance(body.data, Box)
    yield body.data.inner


def decode(binding: LayoutBinding, raw: object, archive: ArtifactContext) -> EncodedBody:
    inner = archive.body(object_fields(raw, {"inner"})["inner"])
    return EncodedBody(STORAGE.publish(binding, Box(inner)))


CODEC = Codec(
    DefinitionKey("nn_demo.codec", "boxed-words"),
    LAYOUT,
    schema,
    describe,
    decode,
    describe=describe,
    check_model=lambda body, _model, _archive: isinstance(body.data, Box),
    children=children,
)
