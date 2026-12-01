"""A typed immutable stack, with a prefix guard and pure replacement of that prefix."""

from collections.abc import Hashable
from dataclasses import dataclass

from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import DefinitionKey, Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True, init=False)
class StackConfig:
    location: int
    stack: Word[object]

    def __init__[S: Hashable](self, location: int, stack: Word[S]) -> None:
        if type(location) is not int or location < 0:
            raise ContractError("A stack config requires a nonnegative control location.")
        object.__setattr__(self, "location", location)
        object.__setattr__(self, "stack", stack)


@dataclass(frozen=True, slots=True, init=False)
class StackUpdate:
    """Top is at index zero. A mismatch disables the rule; every update reads the old stack."""

    pop: Word[object]
    push: Word[object]

    def __init__[S: Hashable](self, pop: Word[S], push: Word[S]) -> None:
        if pop.encoding != push.encoding:
            raise ContractError("Stack replacement must preserve its element domain.")
        object.__setattr__(self, "pop", pop)
        object.__setattr__(self, "push", push)

    def apply[S: Hashable](self, stack: Word[S], evaluation: Evaluation) -> Word[S] | None:
        if stack.encoding != self.pop.encoding:
            raise ContractError("Stack update belongs to another element domain.")
        evaluation.consume(operations=1 + len(self.pop.indices))
        if len(stack.indices) < len(self.pop.indices):
            return None
        for i, symbol in enumerate(self.pop.indices):
            if stack.indices[i] != symbol:
                return None
        size = len(stack.indices) - len(self.pop.indices) + len(self.push.indices)
        evaluation.consume(operations=size + 1, bytes=48 + 16 * size)
        return Word(stack.domain, self.push.indices + stack.indices[len(self.pop.indices) :], encoding=stack.encoding)


def stack_schema(domain: Type[object], alphabet: Type[object]) -> MachineSchema:
    base = acceptor_schema(domain)
    return MachineSchema(
        domain.context.intern_type(DefinitionKey("naughtynodes", "stack-config"), StackConfig, parameters=(alphabet,)),
        domain,
        base.output,
        base.selection,
        DefinitionKey("naughtynodes", "empty-stack-final-control"),
        aggregation=base.aggregation,
        observation=base.observation,
    )
