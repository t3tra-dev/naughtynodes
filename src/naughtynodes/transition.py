"""Typed configuration transition semantics, independent of property analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Protocol, runtime_checkable

from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContextMismatch
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation


@dataclass(frozen=True, slots=True)
class MachineSchema:
    config: Type[object]
    input: Type[object]
    output: Type[object]
    selection: DefinitionKey
    terminal: DefinitionKey
    aggregation: DefinitionKey | None = field(default=None, kw_only=True)
    output_monoid: DefinitionKey | None = field(default=None, kw_only=True)
    observation: Observation | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.config.context is not self.input.context or self.output.context is not self.input.context:
            raise ContextMismatch("All components of a machine schema must share a context.")
        if self.observation is not None and self.observation.input != self.input:
            raise ContextMismatch("Machine observations must use the declared input domain.")


class Consumption(Enum):
    EPSILON = auto()
    ONE = auto()


class Selection(Enum):
    EXISTENTIAL = auto()
    PRIORITY = auto()
    UNIQUE = auto()


class TransitionRelation(Protocol):
    """General relations need not have enumerable configurations or successors."""

    @property
    def schema(self) -> MachineSchema: ...


class Transition(Protocol):
    @property
    def source(self) -> int: ...

    @property
    def input(self) -> int | None: ...

    @property
    def target(self) -> int: ...


class TransitionSource(TransitionRelation, Protocol):
    """Explicitly registered complete-config handle enumeration, independent of labeled steps.

    A handle names a complete configuration in this provider's representation.
    A similarly named method is not a runtime declaration of this interface.
    """

    def successors(self, state: int, evaluation: Evaluation) -> tuple[Transition, ...]: ...


@runtime_checkable
class ResidentRelation(TransitionRelation, Protocol):
    """Resource observation is independent of configuration enumeration."""

    def observe(self, evaluation: Evaluation) -> None: ...
