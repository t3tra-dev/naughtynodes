"""Positive branching formulas: a disjunction of simultaneous obligations."""

from dataclasses import dataclass

from naughtynodes.foundation import DefinitionKey, Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class Branches:
    """OR between alternatives, AND within each. Empty OR is false; empty AND is true."""

    alternatives: tuple[frozenset[int], ...]

    def __post_init__(self) -> None:
        if type(self.alternatives) is not tuple or any(
            type(clause) is not frozenset or any(type(q) is not int or q < 0 for q in clause)
            for clause in self.alternatives
        ):
            raise ContractError("Branch formulas require immutable sets of nonnegative control references.")

    def evaluate(self, values: tuple[bool, ...], evaluation: Evaluation) -> bool:
        for clause in self.alternatives:
            evaluation.consume(operations=1)
            success = True
            for state in clause:
                evaluation.consume(operations=1)
                if state >= len(values) or type(values[state]) is not bool:
                    raise ContractError("Branch evaluation requires a Boolean value for each referenced control.")
                success = success and values[state]
            if success:
                return True
        return False


def alternating_schema(domain: Type[object]) -> MachineSchema:
    base = acceptor_schema(domain)
    return MachineSchema(
        domain.context.intern_type(DefinitionKey("naughtynodes", "alternating-control"), int),
        domain,
        base.output,
        DefinitionKey("naughtynodes", "positive-branching"),
        DefinitionKey("naughtynodes", "alternating-finite-final"),
        aggregation=base.aggregation,
        observation=base.observation,
    )
