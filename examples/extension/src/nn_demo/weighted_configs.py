"""An arithmetic config provider with no stored transition rows, using shared weighted execution."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.machine.weighted_output import (
    WEIGHTED_CONFIGS,
    WEIGHTED_ENUMERATION,
    TerminalOutput,
    WeightedComposition,
    WeightedConfigSource,
    WeightedEdge,
    WeightedTraversal,
)
from naughtynodes.planning import Planner
from naughtynodes.semantics.weights import weighted_composition_schema, weighted_output_schema
from naughtynodes.semantics.words import Emission
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class Periodic:
    domain: Type[object]
    period: int
    identity: UUID = field(default_factory=uuid4, init=False)

    def __post_init__(self) -> None:
        if type(self.period) is not int or self.period < 1 or self.domain.context.domain_size(self.domain) != 1:
            raise ContractError("Periodic output needs a positive period and one symbol.")

    @property
    def output_domain(self) -> Type[object]:
        return self.domain

    @property
    def schema(self) -> MachineSchema:
        config = self.domain.context.intern_type(DefinitionKey("nn_demo.weighted", "modular-counter"), int)
        return weighted_output_schema(self.domain, self.domain, config=config)

    def open(self, evaluation: Evaluation) -> WeightedTraversal:
        evaluation.observe(self.identity, bytes=64)
        return Traversal(self)


@dataclass(frozen=True, slots=True)
class Traversal:
    owner: Periodic
    initial: int = 0

    def close(self) -> None:
        pass

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
        evaluation.consume(operations=1, transitions=1, bytes=40)
        if type(config) is not int or not 0 <= config < self.owner.period or label != 0:
            raise ContractError("Invalid periodic config or event.")
        return (WeightedEdge(0, (config + 1) % self.owner.period, Emission(Word(self.owner.domain, (0,))), 1),)

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]:
        evaluation.consume(operations=1, bytes=32)
        if type(config) is not int or not 0 <= config < self.owner.period:
            raise ContractError("Invalid periodic config.")
        return (TerminalOutput(Emission(Word(self.owner.domain, ())), 1),) if config == 0 else ()


@dataclass(frozen=True, slots=True)
class Periods:
    first: Periodic
    second: Periodic

    @property
    def schema(self) -> MachineSchema:
        return weighted_composition_schema((self.first.schema, self.second.schema))


def configs(snapshot: Snapshot[object]) -> WeightedConfigSource | None:
    if isinstance(snapshot.body, MachineBody):
        relation = snapshot.body.relation
        if isinstance(relation, Periodic):
            return relation
        if isinstance(relation, Periods):
            return WeightedComposition((relation.first, relation.second))
    return None


CONFIGS = Capability(DefinitionKey("nn_demo.weighted", "configs"), configs)
# Independent promise: both modular counters have a finite exhaustive traversal.
ENUMERATION = Capability(DefinitionKey("nn_demo.weighted", "finite-enumeration"), configs)


def install(planner: Planner) -> None:
    """Bind traversal and finite enumeration once for composition, execution and lowering."""
    planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)
    planner.providers.register(STAGE, WEIGHTED_ENUMERATION, ENUMERATION)
