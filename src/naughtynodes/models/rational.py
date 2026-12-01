"""Exact rational path-weight observations through the common execution registry."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.rational import Rational
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import InputRuntime, WordQuery, identity, value_query
from naughtynodes.semantics.rational import RATIONAL_RESULT, rational_schema
from naughtynodes.standard import rational_weight


@dataclass(frozen=True, slots=True)
class RationalMachine[S: Hashable]:
    input_domain: FiniteSymbols[S]
    ir: MachineIR
    runtime: InputRuntime[S, Rational] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, Rational] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.observation != rational_schema(self.input_domain.type).observation:
            raise ContractError("Rational facade requires the declared input and rational weight observation.")
        runtime = self.runtime or rational_weight()
        object.__setattr__(
            self, "_query", value_query(self.ir, self.input_domain, runtime, RATIONAL_RESULT.definition, identity)
        )

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(self.ir)

    def weight(
        self,
        word: Iterable[S],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> Rational:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)
