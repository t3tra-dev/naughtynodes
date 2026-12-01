"""Encoded payloads carry their layout contract, without depending on MachineIR."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError, SourceMap
from naughtynodes.foundation.evaluation import Call, Dependency, Evaluation, IRHandle, LoweringContract, Obligation, Ref
from naughtynodes.foundation.ir import Snapshot, Stage, Transaction
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation, SemanticBinding
from naughtynodes.foundation.storage import OwnedStorage, require_immutable
from naughtynodes.transition import MachineSchema

type LayoutBinding = tuple[MachineSchema, Type[object] | None]


@dataclass(frozen=True, slots=True)
class EncodedBody:
    """A published layout. Its contract owns binding, validation and resource measurement."""

    storage: OwnedStorage[LayoutBinding, object]
    source_map: SourceMap | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.storage), OwnedStorage):
            raise ContractError("Encoded storage must be explicitly published by its contract.")

    @property
    def schema(self) -> MachineSchema:
        return self.storage.binding[0]

    @property
    def output_symbols(self) -> Type[object] | None:
        return self.storage.binding[1]

    @property
    def layout(self) -> DefinitionKey:
        return self.storage.contract.definition

    @property
    def data(self) -> object:
        return self.storage.payload

    @property
    def observation(self) -> Observation | None:
        return self.schema.observation


def _publish(context: Context, body: EncodedBody, evaluation: Evaluation) -> None:
    if body.schema.input.context is not context:
        raise ContractError("Encoded body belongs to another context.")
    if body.source_map is not None:
        require_immutable(body.source_map, evaluation)


STAGE = Stage(DefinitionKey("naughtynodes", "encoded"), EncodedBody, validate=_publish)


def validate_snapshot(
    snapshot: Snapshot[object], context: Context, schema: MachineSchema, layout: DefinitionKey
) -> None:
    if snapshot.context is not context or snapshot.stage != STAGE or not isinstance(snapshot.body, EncodedBody):
        raise ContractError("Expected an EncodedIR snapshot in the declared context.")
    if snapshot.body.schema != schema or snapshot.body.layout != layout:
        raise ContractError("Encoded kernel changed the declared schema or layout.")


@dataclass(frozen=True, slots=True)
class EncodedIR(IRHandle[EncodedBody]):
    schema: MachineSchema
    layout: DefinitionKey

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE or self.schema.input.context is not self.context:
            raise ContractError("Invalid EncodedIR reference or schema.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[EncodedBody]:
        snapshot = super(EncodedIR, self).inspect_snapshot(evaluation)
        validate_snapshot(snapshot, self.context, self.schema, self.layout)
        snapshot.body.storage.observe(evaluation)
        if snapshot.body.source_map is not None:
            metadata = snapshot.body.source_map
            evaluation.observe(
                ("source-map", snapshot.identity),
                bytes=64 * len(metadata.instructions) + 8 * len(metadata.rules) + sum(len(s) for s in metadata.fields),
            )
        return snapshot

    @classmethod
    def plan[B](
        cls,
        source: IRHandle[B],
        contract: LoweringContract,
        execute: Callable[[Evaluation], Snapshot[EncodedBody]],
        *,
        schema: MachineSchema,
        layout: DefinitionKey,
        preparations: tuple[Dependency, ...] = (),
        obligations: tuple[Obligation, ...] = (),
        binding: SemanticBinding | None = None,
    ) -> EncodedIR:
        """Bind a lowering to Encoded publication checks, retaining its semantic and preparation inputs."""
        if not isinstance(cast(object, contract), LoweringContract):
            raise ContractError("Encoded lowering plans require a lowering contract.")
        call = Call(
            source.context,
            contract,
            (source.reference,),
            execute,
            lambda value: validate_snapshot(value, source.context, schema, layout),
            observation=schema.observation,
            preparations=preparations,
            obligations=obligations,
            binding=binding,
        )
        return cls(Ref.deferred(call), schema, layout)

    @classmethod
    def from_body(cls, body: EncodedBody, *, evaluation: Evaluation | None = None) -> EncodedIR:
        context = body.schema.input.context
        snapshot = Transaction[EncodedBody](context, STAGE, lambda _: None).commit(body, evaluation=evaluation)
        return cls(
            Ref.ready(
                context, STAGE, snapshot, lambda value: validate_snapshot(value, context, body.schema, body.layout)
            ),
            body.schema,
            body.layout,
        )
