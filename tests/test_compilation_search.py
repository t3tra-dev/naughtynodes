"""Target searches cooperate; bounded selection never bypasses endpoint contracts."""

from dataclasses import dataclass

import pytest
from tests.test_cleanup_selection import failing

from naughtynodes.compiler import Compiler
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Stage, Transaction
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import (
    ContractError,
    DiagnosticError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import (
    Call,
    IRHandle,
    LegalizationContract,
    LoweringContract,
    OptimizationContract,
    Ref,
)
from naughtynodes.foundation.semantics import Observation, SemanticMapping
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.target_contracts import Support, SupportReport


@dataclass(frozen=True)
class Body:
    observation: Observation
    ready: bool
    marker: int = 0


MID = Stage(DefinitionKey("compile.tests", "middle"), Body)
END = Stage(DefinitionKey("compile.tests", "end"), Body)
MAPPING = SemanticMapping.preserve(LANGUAGE)


@dataclass(frozen=True)
class Middle(IRHandle[Body]):
    ready: bool
    marker: int = 0


@dataclass(frozen=True)
class End(IRHandle[Body]):
    pass


READY = Capability[object, bool](
    DefinitionKey("compile.tests", "ready"),
    lambda s: True if isinstance(s.body, Body) and s.body.ready else None,
)
FINISH = LoweringContract(DefinitionKey("compile.tests", "finish"), (MID,), END, MAPPING)


def finish(source: Middle) -> End:
    def run(evaluation: Evaluation) -> Snapshot[Body]:
        return Transaction[Body](source.context, END, lambda _: None).commit(evaluation.snapshot(source).body)

    return End(Ref.deferred(Call(source.context, FINISH, (source.reference,), run, lambda _: None)))


class Backend:
    legalization = LegalizationContract(DefinitionKey("compile.tests", "backend"), (MID,), END, MAPPING)

    def analyze_support(self, source: Middle, evaluation: Evaluation) -> SupportReport:
        return (
            SupportReport(Support.SUPPORTED)
            if source.ready
            else SupportReport(Support.NEEDS_LOWERING, target_capabilities=(READY,))
        )

    def lower(self, source: Middle, evaluation: Evaluation) -> End:
        return finish(source)

    def emit(self, target: End, evaluation: Evaluation) -> bool:
        return evaluation.snapshot(target).body.ready


def planner(*, distract: bool = False, ambiguous: bool = False) -> Planner:
    registry = Planner()
    registry.register(FINISH, finish)
    for index in range(2 if distract or ambiguous else 1):
        contract = LoweringContract(DefinitionKey("compile.tests", f"enter-{index}"), (MACHINE,), MID, MAPPING)
        ready = index == 0 or ambiguous

        def enter(source: MachineIR, contract: LoweringContract = contract, ready: bool = ready) -> Middle:
            assert source.observation is not None
            observation = source.observation

            def run(evaluation: Evaluation) -> Snapshot[Body]:
                evaluation.snapshot(source)
                return Transaction[Body](source.context, MID, lambda _: None).commit(Body(observation, ready))

            return Middle(Ref.deferred(Call(source.context, contract, (source.reference,), run, lambda _: None)), ready)

        registry.register(contract, enter)
    if distract:
        for marker in range(1, 21):
            capability = Capability[object, bool](
                DefinitionKey("compile.tests", f"marker-{marker}"),
                lambda s, marker=marker: True if isinstance(s.body, Body) and s.body.marker == marker else None,
            )
            contract = OptimizationContract(
                DefinitionKey("compile.tests", f"prepare-{marker}"), (MID,), MID, semantic_mapping=MAPPING
            )

            def prepare(source: Middle, contract: OptimizationContract = contract, marker: int = marker) -> Middle:
                def run(evaluation: Evaluation) -> Snapshot[Body]:
                    body = evaluation.snapshot(source).body
                    return Transaction[Body](source.context, MID, lambda _: None).commit(
                        Body(body.observation, body.ready, marker)
                    )

                return Middle(
                    Ref.deferred(Call(source.context, contract, (source.reference,), run, lambda _: None)),
                    source.ready,
                    marker,
                )

            registry.register_preparation(
                contract, prepare, provides=(capability,), supports=lambda s: not s.ready and s.marker == 0
            )
    return registry


def test_inapplicable_target_search_cannot_starve_a_verified_candidate(acceptor: ExistentialAcceptor[str]) -> None:
    for distract in (False, True):
        request = Evaluation(ResourceBudget(max_operations=500))
        assert Compiler(planner=planner(distract=distract)).compile(acceptor, target=Backend(), evaluation=request)
        assert request.usage.operations <= 500
        if distract:
            assert any(d.code == "bounded-compilation" for d in request.diagnostics)


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError, ContractError, ResourceLimit))
@pytest.mark.parametrize("cleanup", (False, True))
def test_backend_support_failure_is_local_only_when_recoverable(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool
) -> None:
    primary = kind("This candidate is not supported by the backend.")
    fail = failing(primary, cleanup)
    emitted: list[End] = []

    class ConditionalBackend(Backend):
        def analyze_support(self, source: Middle, evaluation: Evaluation) -> SupportReport:
            return super().analyze_support(source, evaluation) if source.ready else fail(evaluation)

        def emit(self, target: End, evaluation: Evaluation) -> bool:
            emitted.append(target)
            return super().emit(target, evaluation)

    request = Evaluation()
    compiler = Compiler(planner=planner(distract=True))
    if cleanup or kind is ContractError:
        with pytest.raises(kind) as error:
            compiler.compile(acceptor, target=ConditionalBackend(), evaluation=request)
        assert error.value is primary and not emitted
    else:
        assert compiler.compile(acceptor, target=ConditionalBackend(), evaluation=request)
        assert len(emitted) == 1
        if kind is ResourceLimit:
            # This search already verified the first target. Exhaustion stops
            # speculative search without declaring the other target inapplicable.
            assert any(d.code == "bounded-compilation" for d in request.diagnostics)
            assert not any(d.code == "excluded-compilation" for d in request.diagnostics)
        else:
            assert any(d.code == "excluded-compilation" and d.message == str(primary) for d in request.diagnostics)
    assert request.usage.operations >= 7 and request.usage.bytes >= 16
    request = Evaluation()
    assert Compiler(planner=planner(distract=True), lookahead=0).compile(acceptor, target=Backend(), evaluation=request)
    assert any(d.code == "bounded-compilation" for d in request.diagnostics)


def test_verified_equal_rank_candidates_are_ambiguous(acceptor: ExistentialAcceptor[str]) -> None:
    with pytest.raises(ContractError, match="Ambiguous verified"):
        Compiler(planner=planner(ambiguous=True)).compile(acceptor, target=Backend())


def test_speculative_resource_failure_keeps_the_target_but_emission_still_has_a_budget(
    acceptor: ExistentialAcceptor[str],
) -> None:
    class ExpensiveCandidate(Backend):
        def analyze_support(self, source: Middle, evaluation: Evaluation) -> SupportReport:
            if not source.ready:
                evaluation.consume(operations=3)
                evaluation.consume(operations=10000)
            return super().analyze_support(source, evaluation)

    request = Evaluation(ResourceBudget(max_operations=500))
    assert Compiler(planner=planner(distract=True)).compile(acceptor, target=ExpensiveCandidate(), evaluation=request)
    assert any(d.code == "bounded-compilation" and "speculative" in d.message for d in request.diagnostics)
    assert request.usage.operations <= 500

    class ExpensiveEmission(Backend):
        def emit(self, target: End, evaluation: Evaluation) -> bool:
            evaluation.consume(operations=10000)
            return super().emit(target, evaluation)

    with pytest.raises(ResourceLimit):
        Compiler(planner=planner()).compile(
            acceptor, target=ExpensiveEmission(), budget=ResourceBudget(max_operations=500)
        )
