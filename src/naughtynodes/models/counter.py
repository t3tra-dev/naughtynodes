"""A one-counter facade; control locations and complete configurations are distinct."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.machine.configuration import ControlLocation
from naughtynodes.machine.registers import RegisterAcceptanceBuilder, RegisterRelation
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import InputRuntime, WordQuery, acceptance_query, encode
from naughtynodes.semantics.acceptance import register_schema
from naughtynodes.standard import acceptance
from naughtynodes.transition import Consumption, Selection


@dataclass(frozen=True, slots=True)
class CounterMachine[S: Hashable]:
    input_domain: FiniteSymbols[S]
    ir: MachineIR
    selection: Selection = Selection.EXISTENTIAL
    runtime: InputRuntime[S, bool] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, bool] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.schema != register_schema(self.input_domain.type, 1, self.selection):
            raise ContractError("Counter facade requires the declared config, selection, and input semantics.")
        runtime = self.runtime or acceptance()
        object.__setattr__(self, "_query", acceptance_query(self.ir, self.input_domain, runtime))

    @staticmethod
    def builder[T: Hashable](
        *,
        input_domain: FiniteSymbols[T],
        selection: Selection = Selection.EXISTENTIAL,
        runtime: InputRuntime[T, bool] | None = None,
    ) -> CounterBuilder[T, CounterMachine[T]]:
        return CounterBuilder(
            input_domain, lambda ir: CounterMachine(input_domain, ir, selection, runtime=runtime), selection
        )

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(self.ir)

    def accepts(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)

    def reference_accepts(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        """Independent Python semantics for differential validation."""
        evaluation = Evaluation.request(budget, evaluation)
        relation = evaluation.snapshot(self.ir).body.relation
        if not isinstance(relation, RegisterRelation):
            raise MissingImplementation("No counter execution capability for this relation.")
        return relation.accepts(encode(word, self.input_domain, evaluation), evaluation)


class CounterBuilder[S: Hashable, R](RegisterAcceptanceBuilder[S, R]):
    """A single-field construction surface over the shared register model."""

    def __init__(
        self, domain: FiniteSymbols[S], finish: Callable[[MachineIR], R], selection: Selection = Selection.EXISTENTIAL
    ) -> None:
        super().__init__(domain, ("counter",), finish, selection)

    @property
    def counter(self) -> Value[int]:
        return self.field("counter")

    def set_initial(self, state: ControlLocation, *, counter: int = 0) -> None:
        self._set_initial(state, values=(counter,))

    def transition(
        self,
        *,
        source: ControlLocation,
        target: ControlLocation,
        guard: Value[bool],
        update: Value[int],
        consumption: Consumption = Consumption.ONE,
    ) -> None:
        self._transition(
            source=source, target=target, guard=guard, updates={"counter": update}, consumption=consumption
        )
