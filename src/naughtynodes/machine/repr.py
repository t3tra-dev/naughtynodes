"""Independent machine IR representations; no imports from other IR stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from naughtynodes._native import AcceptorStorage, FiniteAcceptor
from naughtynodes._native import Transducer as NativeTransducer
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError
from naughtynodes.foundation.evaluation import Evaluation, IRHandle, Ref
from naughtynodes.foundation.ir import Snapshot, Stage, Transaction
from naughtynodes.foundation.native import charge, limits, native_errors, observe
from naughtynodes.foundation.registry import DefinitionKey, callable_parameters
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import observe_immutable, require_immutable
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.semantics.words import subsequential_schema
from naughtynodes.transition import MachineSchema, ResidentRelation, Transition, TransitionRelation, TransitionSource

# Component footprints apply within MachineIR, independently of its concrete relation.
# CONFIGURATION includes the control/config universe and initialization; TERMINALS
# includes terminal conditions, choices, outputs and weights.
CONFIGURATION = DefinitionKey("naughtynodes.machine", "configuration")
TRANSITIONS = DefinitionKey("naughtynodes.machine", "transitions")
TERMINALS = DefinitionKey("naughtynodes.machine", "terminals")


@dataclass(frozen=True, slots=True)
class FiniteRelation:
    schema: MachineSchema
    storage: FiniteAcceptor

    def __post_init__(self) -> None:
        if self.schema != acceptor_schema(self.schema.input):
            raise ContractError("Finite acceptor storage requires finite Boolean acceptor semantics.")
        if self.storage.context_id != self.schema.input.context.identity:
            raise ContextMismatch("Native relation belongs to another context.")
        if self.storage.domain_id != self.schema.input.identity:
            raise ContractError("Native relation belongs to another input domain.")

    def successors(self, state: int, evaluation: Evaluation) -> tuple[Transition, ...]:
        with native_errors(evaluation):
            result = self.storage.expand(state, limits(evaluation))
        charge(evaluation, result.usage)
        return tuple(result.transitions)

    def accepting(self, state: int, evaluation: Evaluation) -> bool:
        with native_errors(evaluation):
            result = self.storage.accepting(state, limits(evaluation))
        charge(evaluation, result.usage)
        return result.accepted


@dataclass(frozen=True, slots=True)
class MachineBody:
    schema: MachineSchema
    relation: TransitionRelation

    @property
    def observation(self) -> Observation | None:
        return self.schema.observation

    def __post_init__(self) -> None:
        if self.schema != self.relation.schema:
            raise ContractError("Relation semantics do not match the machine schema.")
        if type(self.relation) not in (FiniteRelation, TransducerRelation):
            require_immutable(self.relation)


def capability[R: TransitionRelation, T](
    factory: Callable[[R], T | None], *, definition: DefinitionKey | None = None
) -> Capability[object, T]:
    """Adapt an annotated relation factory at the Machine stage, without granting property trust.

    Resolution only binds a provider. Its computational methods receive their
    caller's Evaluation, and it still owns the exact semantic coverage contract.
    """
    (kind,) = callable_parameters(factory, arity=1)
    relation_type = cast(type[R], kind)  # The callable's one dispatch annotation binds R.
    if definition is None:
        owner = factory if hasattr(factory, "__qualname__") else type(factory)
        definition = DefinitionKey(owner.__module__, owner.__qualname__)

    def resolve(snapshot: Snapshot[object]) -> T | None:
        if snapshot.stage != STAGE or not isinstance(snapshot.body, MachineBody):
            return None
        relation = snapshot.body.relation
        return factory(relation) if isinstance(relation, relation_type) else None

    return Capability(definition, resolve)


@dataclass(frozen=True, slots=True)
class TransducerRelation:
    schema: MachineSchema
    output_symbols: Type[object]
    storage: NativeTransducer

    def __post_init__(self) -> None:
        if self.schema != subsequential_schema(self.schema.input, self.output_symbols):
            raise ContractError("Native transducer storage requires subsequential word-output semantics.")
        if self.storage.context_id != self.schema.input.context.identity:
            raise ContextMismatch("Native transducer belongs to another context.")
        if (
            self.storage.domain_id != self.schema.input.identity
            or self.storage.output_domain_id != self.output_symbols.identity
        ):
            raise ContractError("Native transducer belongs to different symbol domains.")


SUBSEQUENTIAL = Capability[object, TransducerRelation](
    DefinitionKey("naughtynodes.machine", "subsequential-storage"),
    lambda s: (
        s.body.relation if isinstance(s.body, MachineBody) and isinstance(s.body.relation, TransducerRelation) else None
    ),
)


FINITE_ACCEPTOR = Capability[object, FiniteRelation](
    DefinitionKey("naughtynodes.machine", "finite-acceptor"),
    lambda s: (
        s.body.relation if isinstance(s.body, MachineBody) and isinstance(s.body.relation, FiniteRelation) else None
    ),
)

FINITE_TABLE = Capability[object, AcceptorStorage](
    DefinitionKey("naughtynodes.machine", "explicit-finite-table"),
    lambda s: (
        s.body.relation.storage
        if isinstance(s.body, MachineBody)
        and isinstance(s.body.relation, FiniteRelation)
        and isinstance(s.body.relation.storage, AcceptorStorage)
        else None
    ),
)


SUCCESSORS = Capability[object, TransitionSource](
    DefinitionKey("naughtynodes.machine", "enumerable-successors"),
    lambda s: (
        s.body.relation if isinstance(s.body, MachineBody) and isinstance(s.body.relation, FiniteRelation) else None
    ),
)


def _publish(context: Context, body: MachineBody, _evaluation: Evaluation) -> None:
    # The constructor seals the relation's immutable ownership contract.
    if body.schema.input.context is not context:
        raise ContextMismatch("Machine body belongs to another context.")


STAGE = Stage(DefinitionKey("naughtynodes", "machine"), MachineBody, validate=_publish)


def validate_snapshot(snapshot: Snapshot[object], context: Context, schema: MachineSchema) -> None:
    if snapshot.context is not context:
        raise ContextMismatch("Machine snapshot belongs to another context.")
    if snapshot.stage != STAGE or not isinstance(snapshot.body, MachineBody):
        raise ContractError("Expected a MachineIR snapshot.")
    if snapshot.body.schema != schema:
        raise ContractError("Kernel changed the declared machine schema.")


@dataclass(frozen=True, slots=True)
class MachineIR(IRHandle[MachineBody]):
    schema: MachineSchema

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE:
            raise ContractError("MachineIR cannot wrap a different IR stage.")
        if self.schema.input.context is not self.context:
            raise ContextMismatch("Machine schema belongs to another context.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        snapshot = super(MachineIR, self).inspect_snapshot(evaluation)
        validate_snapshot(snapshot, self.context, self.schema)
        if isinstance(snapshot.body.relation, FiniteRelation):
            for resident in snapshot.body.relation.storage.residents():
                observe(
                    evaluation,
                    resident.identity,
                    states=resident.states,
                    transitions=resident.transitions,
                    bytes=resident.bytes,
                )
        elif isinstance(snapshot.body.relation, TransducerRelation):
            storage = snapshot.body.relation.storage
            for resident in storage.residents():
                observe(
                    evaluation,
                    resident.identity,
                    states=resident.states,
                    transitions=resident.transitions,
                    bytes=resident.bytes,
                )
        elif isinstance(snapshot.body.relation, ResidentRelation):
            snapshot.body.relation.observe(evaluation)
        else:
            observe_immutable(snapshot.body.relation, evaluation)
        return snapshot

    def successors(
        self,
        state: int,
        evaluation: Evaluation,
        *,
        capability: Capability[object, TransitionSource] = SUCCESSORS,
    ) -> tuple[Transition, ...]:
        if type(state) is not int or state < 0:
            raise ContractError("Successor enumeration needs a nonnegative complete-config handle.")
        snapshot = evaluation.snapshot(self)

        def bind(source: TransitionSource, request: Evaluation) -> TransitionSource:
            request.consume(operations=1)
            if source.schema != snapshot.body.schema:
                raise ContractError("Successor enumeration is bound to a different configuration or observation.")
            return source

        source = capability.prepare(snapshot, evaluation, bind)
        return source.successors(state, evaluation)

    @classmethod
    def from_storage(cls, input_domain: Type[object], storage: FiniteAcceptor) -> MachineIR:
        schema = acceptor_schema(input_domain)
        return cls.from_relation(FiniteRelation(schema, storage))

    @classmethod
    def from_relation(cls, relation: TransitionRelation) -> MachineIR:
        schema = relation.schema
        context = schema.input.context
        body = MachineBody(schema, relation)

        def validate_body(candidate: MachineBody) -> None:
            if candidate.schema != schema:
                raise ContractError("Invalid machine construction.")

        snapshot = Transaction(context, STAGE, validate_body).commit(body)
        reference = Ref.ready(context, STAGE, snapshot, lambda value: validate_snapshot(value, context, schema))
        return cls(reference, schema)
