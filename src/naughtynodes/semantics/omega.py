"""Infinite-run acceptance with an explicitly ultimately-periodic query representation."""

from dataclasses import dataclass

from naughtynodes.foundation import DefinitionKey, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.semantics import Observation
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema

OMEGA_LANGUAGE = DefinitionKey("naughtynodes.observation", "omega-language")
INDEX_LASSO_INPUT = DefinitionKey("naughtynodes.inputs", "ultimately-periodic-indices")


@dataclass(frozen=True, slots=True)
class UltimatelyPeriodic[S]:
    """prefix followed by infinitely many copies of the nonempty period."""

    prefix: tuple[S, ...]
    period: tuple[S, ...]

    def __post_init__(self) -> None:
        if type(self.prefix) is not tuple or type(self.period) is not tuple or not self.period:
            raise ContractError("An ultimately periodic input requires immutable words and a nonempty period.")


def buchi_schema(domain: Type[object]) -> MachineSchema:
    base = acceptor_schema(domain)
    assert base.observation is not None
    return MachineSchema(
        domain.context.intern_type(DefinitionKey("naughtynodes", "buchi-control"), int),
        domain,
        base.output,
        base.selection,
        DefinitionKey("naughtynodes", "buchi-infinitely-often"),
        aggregation=base.aggregation,
        observation=Observation(OMEGA_LANGUAGE, domain, base.observation.result),
    )
