"""Backend prerequisites cause verified same-stage preparation before legalization."""

from dataclasses import replace

import pytest

from naughtynodes._native import AcceptorTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lowering.from_machine import CONTRACT, lower
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import LegalizationContract, explain
from naughtynodes.machine.opt import DETERMINIZE, determinize
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import Deterministic, Refuted, check, default_checkers
from naughtynodes.target_contracts import Support, SupportReport


class DfaTableBackend:
    legalization = LegalizationContract(
        DefinitionKey("tests", "dfa-table"), CONTRACT.inputs, CONTRACT.output, CONTRACT.semantic_mapping
    )

    def __init__(self) -> None:
        self.prepared: MachineIR | None = None
        self.emitted = False

    def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
        return SupportReport(Support.REQUIRES_PROPERTIES, requires=(Deterministic,))

    def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
        self.prepared = source
        return lower(source)

    def emit(self, target: EncodedIR, evaluation: Evaluation) -> AcceptorTable:
        self.emitted = True
        data = evaluation.snapshot(target).body.data
        assert isinstance(data, AcceptorTable)
        return data


def epsilon_machine(alphabet: FiniteSymbols[str]) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q, final = b.state(), b.state()
        b.set_initial(q)
        b.set_final(final)
        b.transition(source=q, input=None, target=final)
        b.transition(source=final, input=b.symbol("0"), target=final)
        return b.finish()


def test_backend_is_prepared_and_explanation_retains_original_calls(alphabet: FiniteSymbols[str]) -> None:
    source = epsilon_machine(alphabet)
    backend = DfaTableBackend()
    evaluation = Evaluation()
    result = Compiler().compile(source, target=backend, evaluation=evaluation)
    assert any(item.code == "selected-preparation" for item in evaluation.diagnostics)
    assert result.run(()).accepted and result.run((0, 0)).accepted
    assert not result.run((1,)).accepted
    prepared = backend.prepared
    assert prepared is not None and prepared is not source.ir
    assert prepared.stage == source.stage
    assert isinstance(check(source, Deterministic), Refuted)
    steps = explain(prepared)
    assert len(steps) == 2 and steps[-1].definition == DETERMINIZE.definition
    assert steps[-1].materializes and steps[-1].cached and steps[-1].dependencies == (0,)


def test_bad_preparation_promise_cannot_issue_evidence_or_emit(alphabet: FiniteSymbols[str]) -> None:
    source = epsilon_machine(alphabet)

    def unchanged(source: MachineIR) -> MachineIR:
        return source

    planner = Planner()
    planner.register_preparation(
        replace(DETERMINIZE, definition=DefinitionKey("tests", "false-determinization")),
        unchanged,
        establishes=(Deterministic,),
    )
    backend = DfaTableBackend()
    with pytest.raises(PreconditionError, match="not proven"):
        Compiler(planner=planner).compile(source, target=backend)
    assert not backend.emitted and backend.prepared is None
    assert isinstance(check(source, Deterministic), Refuted)


def test_preparation_needs_semantics_and_reports_unavailable_conditions(alphabet: FiniteSymbols[str]) -> None:
    source = epsilon_machine(alphabet)
    planner = Planner()
    with pytest.raises(ContractError, match="mapping"):
        planner.register_preparation(
            replace(DETERMINIZE, semantic_mapping=None),
            determinize,
            establishes=(Deterministic,),
        )
    with pytest.raises(PreconditionError) as error:
        planner.prepare(source.ir, (Deterministic,), default_checkers(), Evaluation())
    assert error.value.diagnostic.code == "missing-preparation"
    backend = DfaTableBackend()
    with pytest.raises((PreconditionError, ResourceLimit)):
        Compiler().compile(source, target=backend, budget=ResourceBudget(max_operations=0))
    assert not backend.emitted


def test_plan_inspection_is_nonrecursive_and_does_not_evaluate(alphabet: FiniteSymbols[str]) -> None:
    source = epsilon_machine(alphabet).ir
    for _ in range(1000):
        source = determinize(source)
    steps = explain(source)
    assert len(steps) == 1001
    assert all(not step.cached for step in steps[1:])
    assert source.reference.dependencies
