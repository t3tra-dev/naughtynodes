"""An infinite-word facade; finite period encodings never acquire finite-word acceptance."""

from collections.abc import Hashable
from dataclasses import dataclass, field

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.execution import Execution, Query
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import encode
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.semantics.omega import INDEX_LASSO_INPUT, UltimatelyPeriodic, buchi_schema
from naughtynodes.standard import omega_acceptance


@dataclass(frozen=True, slots=True)
class BuchiMachine[S: Hashable]:
    input_domain: FiniteSymbols[S]
    ir: MachineIR
    runtime: Execution[UltimatelyPeriodic[int], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _query: Query[UltimatelyPeriodic[int], bool] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.observation != buchi_schema(self.input_domain.type).observation:
            raise ContractError("Buchi facade requires the declared infinite-word observation.")
        runtime = self.runtime or omega_acceptance()
        runtime.require_representation(INDEX_LASSO_INPUT, BOOLEAN_RESULT.definition)
        object.__setattr__(self, "_query", runtime.plan(self.ir))

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(self.ir)

    def accepts(
        self,
        word: UltimatelyPeriodic[S],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> bool:
        evaluation = Evaluation.request(budget, evaluation)
        encoded = UltimatelyPeriodic(
            encode(word.prefix, self.input_domain, evaluation),
            encode(word.period, self.input_domain, evaluation, offset=len(word.prefix)),
        )
        return self._query.run(encoded, evaluation)
