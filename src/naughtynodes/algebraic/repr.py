"""Declarative expressions. Machine and encoded representations are not dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from json import dumps

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, IRHandle, Ref
from naughtynodes.foundation.ir import Region, Snapshot, Stage, Transaction, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation
from naughtynodes.transition import MachineSchema

__all__ = ["STAGE", "AlgebraicBody", "AlgebraicIR", "Expression", "expression_type", "validate_snapshot"]


class Expression:
    """Semantic result type; expression values are IR references, never Python languages."""


def expression_type(schema: MachineSchema) -> Type[Expression]:
    observation = schema.observation
    semantics = dumps(
        (
            tuple(
                None if key is None else (key.namespace, key.name)
                for key in (schema.selection, schema.terminal, schema.aggregation, schema.output_monoid)
            ),
            None
            if observation is None
            else (
                (observation.meaning.namespace, observation.meaning.name),
                # The canonical node table preserves sharing, scalar kinds and exact float bits.
                # Hexadecimal integers also avoid Python's decimal digit limit.
                tuple(
                    (
                        type(atom).__name__,
                        atom.hex() if isinstance(atom, bytes) else hex(atom) if type(atom) is int else atom,
                    )
                    for atom in observation.parameters_key
                ),
            ),
        ),
        separators=(",", ":"),
    )
    return schema.input.context.intern_type(
        DefinitionKey("naughtynodes.algebraic", f"expression:{semantics}"),
        Expression,
        parameters=(schema.config, schema.input, schema.output)
        + (() if observation is None else (observation.result,)),
    )


@dataclass(frozen=True, slots=True)
class AlgebraicBody:
    region: Region
    root: Value[Expression]
    schema: MachineSchema

    @property
    def observation(self) -> Observation | None:
        return self.schema.observation

    def __post_init__(self) -> None:
        if self.region.stage != STAGE:
            raise ContractError("AlgebraicIR requires an algebraic region.")
        self.region.require_value(self.root)
        if self.schema.input.context is not self.region.context:
            raise ContractError("Expression and schema belong to different contexts.")
        if self.root.type != expression_type(self.schema):
            raise ContractError("Expression root type does not match the declared semantics.")


def _publish(context: Context, body: AlgebraicBody, _evaluation: Evaluation) -> None:
    if body.region.context is not context:
        raise ContractError("Algebraic body belongs to another context.")


STAGE = Stage(DefinitionKey("naughtynodes", "algebraic"), AlgebraicBody, validate=_publish)


def validate_snapshot(snapshot: Snapshot[object], context: Context, schema: MachineSchema) -> None:
    if snapshot.context is not context or snapshot.stage != STAGE or not isinstance(snapshot.body, AlgebraicBody):
        raise ContractError("Expected an AlgebraicIR snapshot in the declared context.")
    if snapshot.body.schema != schema:
        raise ContractError("Algebraic kernel changed the declared schema.")


@dataclass(frozen=True, slots=True)
class AlgebraicIR(IRHandle[AlgebraicBody]):
    schema: MachineSchema

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE or self.schema.input.context is not self.context:
            raise ContractError("Invalid AlgebraicIR reference or schema.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
        snapshot = super(AlgebraicIR, self).inspect_snapshot(evaluation)
        validate_snapshot(snapshot, self.context, self.schema)
        snapshot.body.region.observe(evaluation)
        return snapshot

    @classmethod
    def from_region(cls, region: Region, root: Value[Expression], schema: MachineSchema) -> AlgebraicIR:
        body = AlgebraicBody(region, root, schema)

        def validate_body(candidate: AlgebraicBody) -> None:
            if candidate.schema != schema or candidate.region.context is not region.context:
                raise ContractError("Invalid algebraic construction.")

        snapshot = Transaction(region.context, STAGE, validate_body).commit(body)

        def validate(value: Snapshot[AlgebraicBody]) -> None:
            validate_snapshot(value, region.context, schema)

        return cls(Ref.ready(region.context, STAGE, snapshot, validate), schema)
