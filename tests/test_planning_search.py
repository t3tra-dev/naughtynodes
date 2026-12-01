"""Whole-target legalization and bounded incremental planning, without speculative evidence."""

import gc
from dataclasses import dataclass
from weakref import ref

import pytest

from naughtynodes.compiler import Compiler
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Stage, Transaction
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.foundation.evaluation import (
    Call,
    IRHandle,
    LegalizationContract,
    LoweringContract,
    OptimizationContract,
    Ref,
)
from naughtynodes.foundation.semantics import Observation, SemanticMapping
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import PlanCache, Planner
from naughtynodes.properties import Assessment, Checker, Checkers, FiniteControl, Property, Verdict, default_checkers
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.target_contracts import Support, SupportReport


@dataclass(frozen=True)
class Body:
    observation: Observation
    ready: bool


MID = Stage(DefinitionKey("search.tests", "middle"), Body)
END = Stage(DefinitionKey("search.tests", "end"), Body)


@dataclass(frozen=True)
class Middle(IRHandle[Body]):
    ready: bool


@dataclass(frozen=True)
class End(IRHandle[Body]):
    pass


READY = Capability[object, bool](
    DefinitionKey("search.tests", "ready"),
    lambda snapshot: True if isinstance(snapshot.body, Body) and snapshot.body.ready else None,
)
MAPPING = SemanticMapping.preserve(LANGUAGE)
ENTER = LoweringContract(DefinitionKey("search.tests", "enter"), (MACHINE_STAGE,), MID, MAPPING)
PREPARE = OptimizationContract(
    DefinitionKey("search.tests", "prepare"),
    (MID,),
    MID,
    semantic_mapping=MAPPING,
)
FINISH = LoweringContract(DefinitionKey("search.tests", "finish"), (MID,), END, MAPPING)


def middle(source: MachineIR) -> Middle:
    assert source.observation is not None
    snapshot = Transaction[Body](source.context, MID, lambda _: None).commit(Body(source.observation, False))
    return Middle(Ref.ready(source.context, MID, snapshot, lambda _: None), False)


def prepare(source: Middle) -> Middle:
    def execute(evaluation: Evaluation) -> Snapshot[Body]:
        body = evaluation.snapshot(source).body
        return Transaction[Body](source.context, MID, lambda _: None).commit(Body(body.observation, True))

    return Middle(Ref.deferred(Call(source.context, PREPARE, (source.reference,), execute, lambda _: None)), True)


def finish(source: Middle) -> End:
    def execute(evaluation: Evaluation) -> Snapshot[Body]:
        body = evaluation.snapshot(source).body
        return Transaction[Body](source.context, END, lambda _: None).commit(body)

    return End(Ref.deferred(Call(source.context, FINISH, (source.reference,), execute, lambda _: None)))


class Backend:
    legalization = LegalizationContract(DefinitionKey("search.tests", "backend"), (MACHINE_STAGE,), END, MAPPING)

    def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
        return SupportReport(
            Support.NEEDS_LOWERING,
            requires=(FiniteControl,),
            target_requires=(FiniteControl,),
            target_capabilities=(READY,),
        )

    def lower(self, source: MachineIR, evaluation: Evaluation) -> End:
        raise AssertionError("Registered target route must be used.")

    def emit(self, target: End, evaluation: Evaluation) -> bool:
        return evaluation.snapshot(target).body.ready


def test_preparation_inside_final_legalization_verifies_target_conditions(acceptor: ExistentialAcceptor[str]) -> None:
    planner = Planner()
    planner.register(ENTER, middle)
    planner.register_preparation(PREPARE, prepare, provides=(READY,))
    planner.register(FINISH, finish, supports=lambda source: source.ready)
    checkers: Checkers = default_checkers()
    checkers.register(
        Checker(
            DefinitionKey("search.tests", "finite-end"),
            FiniteControl,
            END,
            lambda _snapshot, _evaluation: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    request = Evaluation()
    assert Compiler(planner=planner, checkers=checkers).compile(acceptor, target=Backend(), evaluation=request)
    assert any(d.code == "verified-preparation" and d.message == str(PREPARE.definition) for d in request.diagnostics)
    assert any(d.code == "selected-checker" and "finite-end" in d.message for d in request.diagnostics)


def test_query_construction_does_not_expand_plans_and_noops_do_not_permute(acceptor: ExistentialAcceptor[str]) -> None:
    planner = Planner()
    applied: list[int] = []
    for i in range(6):

        def transform(source: MachineIR, index: int = i) -> MachineIR:
            applied.append(index)
            return source

        planner.register_preparation(
            OptimizationContract(
                DefinitionKey("search.tests", f"identity-{i}"),
                (MACHINE_STAGE,),
                MACHINE_STAGE,
                semantic_mapping=MAPPING,
            ),
            transform,
            establishes=(FiniteControl,),
        )
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, planner, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("search.tests", "accept"), MachineIR, acceptance_kernels())
    query = runtime.plan(acceptor.ir)
    assert not applied
    request = Evaluation(ResourceBudget(max_operations=0))
    with pytest.raises(ResourceLimit):
        query.run((), request)
    assert not applied
    assert query.run((), Evaluation()) == acceptor.accepts(())
    assert not applied  # The first applicable route is sufficient.
    request = Evaluation()
    groups = list(planner.search(acceptor.ir, MachineIR, request))
    assert sum(map(len, groups)) == 1
    assert len(applied) == 6
    assert request.usage.operations >= 7
    with pytest.raises(ResourceLimit):
        list(planner.search(acceptor.ir, MachineIR, Evaluation(ResourceBudget(max_operations=2))))


@pytest.mark.parametrize("known", (False, True))
def test_search_prunes_known_repairs_without_starting_analysis(acceptor: ExistentialAcceptor[str], known: bool) -> None:
    planner = Planner()
    applied: list[int] = []
    inspected: list[Snapshot[object]] = []
    checks = Checkers()

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        inspected.append(snapshot)
        return Assessment(Verdict.PROVEN)

    checks.register(
        Checker(DefinitionKey("search.pruning", "finite-control"), FiniteControl, MACHINE_STAGE, inspect),
        trusted=True,
    )
    for i in range(6):

        def transform(source: MachineIR, index: int = i) -> MachineIR:
            applied.append(index)
            return source

        planner.register_preparation(
            OptimizationContract(
                DefinitionKey("search.pruning", str(i)),
                (MACHINE_STAGE,),
                MACHINE_STAGE,
                semantic_mapping=MAPPING,
            ),
            transform,
            establishes=(FiniteControl,),
        )
    request = Evaluation()
    if known:
        checks.evaluate(acceptor.ir, FiniteControl, request)
    assert len(list(planner.search(acceptor.ir, MachineIR, request, checkers=checks))) == 1
    assert len(inspected) == int(known)
    assert applied == ([] if known else list(range(6)))
    assert sum(d.code == "excluded-preparation" for d in request.diagnostics) == (6 if known else 0)
    with pytest.raises(ResourceLimit, match="bytes"):
        list(planner.search(acceptor.ir, MachineIR, Evaluation(ResourceBudget(max_bytes=0))))


def test_exact_applications_are_shared_across_candidate_searches(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.opt import determinize

    planner = Planner()
    calls: list[MachineIR] = []

    def adapter(source: MachineIR) -> Middle:
        calls.append(source)
        return middle(source)

    planner.register(ENTER, adapter)
    cache = PlanCache()
    first = next(planner.search(acceptor.ir, Middle, Evaluation(), cache=cache))[0].target
    second = next(planner.search(acceptor.ir, Middle, Evaluation(), cache=cache))[0].target
    assert first is second and len(calls) == 1
    changed = next(planner.search(determinize(acceptor.ir), Middle, Evaluation(), cache=cache))[0].target
    assert changed is not first and len(calls) == 2


@pytest.mark.parametrize("preparation", (False, True))
def test_shared_plan_cache_keeps_independent_transformation_registrations(
    acceptor: ExistentialAcceptor[str], preparation: bool
) -> None:
    source = middle(acceptor.ir) if preparation else acceptor.ir
    contract = PREPARE if preparation else ENTER
    planned: list[bool] = []
    executed: list[bool] = []
    cache, request, checks = PlanCache(), Evaluation(), Checkers()
    not_ready = Capability[object, bool](
        DefinitionKey("search.tests", "not-ready"),
        lambda s: True if isinstance(s.body, Body) and not s.body.ready else None,
    )
    targets: list[Middle] = []

    def make_target(before: MachineIR | Middle, ready: bool) -> Middle:
        planned.append(ready)

        def execute(evaluation: Evaluation) -> Snapshot[Body]:
            executed.append(ready)
            evaluation.snapshot(before)
            observation = before.observation
            assert observation is not None
            return Transaction[Body](before.context, MID, lambda _: None).commit(
                Body(observation, ready), evaluation=evaluation
            )

        return Middle(Ref.deferred(Call(before.context, contract, (before.reference,), execute, lambda _: None)), ready)

    for ready in (False, True):
        planner = Planner()
        capability = READY if ready else not_ready

        def lower(before: MachineIR, ready: bool = ready) -> Middle:
            return make_target(before, ready)

        def repair(before: Middle, ready: bool = ready) -> Middle:
            return make_target(before, ready)

        if preparation:
            planner.register_preparation(PREPARE, repair, provides=(capability,))
        else:
            planner.register(ENTER, lower, provides=(capability,))
        route = next(planner.search(source, Middle, request, cache=cache, accept=lambda result: result is not source))[
            0
        ]
        assert route.target.ready is ready and not route.target.reference.cached
        route.verify(source, checks, request)
        assert request.snapshot(route.target).body.ready is ready
        again = next(planner.search(source, Middle, request, cache=cache, accept=lambda result: result is not source))[
            0
        ]
        assert again.target is route.target
        again.verify(source, checks, request)
        targets.append(route.target)
    assert targets[0] is not targets[1]
    assert planned == executed == [False, True]


def test_plan_cache_retains_the_registered_callable_for_its_lifetime(acceptor: ExistentialAcceptor[str]) -> None:
    class Adapter:
        def __call__(self, source: MachineIR) -> Middle:
            return middle(source)

    adapter = Adapter()
    retained = ref(adapter)
    planner = Planner()
    planner.register(ENTER, adapter)
    cache = PlanCache()
    target = next(planner.search(acceptor.ir, Middle, Evaluation(), cache=cache))[0].target
    del adapter, planner
    gc.collect()
    assert retained() is not None
    del cache
    gc.collect()
    assert retained() is None
    assert not target.ready


def test_target_capability_failure_prevents_emission(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.foundation.diagnostics import PreconditionError

    class ImpossibleBackend(Backend):
        emitted = False

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            missing = Capability[object, bool](DefinitionKey("search.tests", "never"), lambda _: None)
            return SupportReport(Support.NEEDS_LOWERING, requires=(FiniteControl,), target_capabilities=(missing,))

        def emit(self, target: End, evaluation: Evaluation) -> bool:
            self.emitted = True
            return super().emit(target, evaluation)

    planner = Planner()
    planner.register(ENTER, middle)
    planner.register_preparation(PREPARE, prepare, provides=(READY,))
    planner.register(FINISH, finish, supports=lambda source: source.ready)
    backend = ImpossibleBackend()
    request = Evaluation()
    with pytest.raises(PreconditionError, match="Target conditions"):
        Compiler(planner=planner).compile(acceptor, target=backend, evaluation=request)
    assert not backend.emitted
    assert not any(d.code.startswith("selected-lowering") for d in request.diagnostics)


def test_unusable_stream_does_not_starve_an_available_execution(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.opt import determinize

    planner = Planner()
    constructed: list[DefinitionKey] = []
    for i in range(6):
        contract = OptimizationContract(
            DefinitionKey("search.fairness", str(i)), (MACHINE_STAGE,), MACHINE_STAGE, semantic_mapping=MAPPING
        )

        def prepare(source: MachineIR, contract: OptimizationContract = contract) -> MachineIR:
            constructed.append(contract.definition)
            return MachineIR(
                Ref.deferred(
                    Call(source.context, contract, (source.reference,), lambda e: e.snapshot(source), lambda _: None)
                ),
                source.schema,
            )

        planner.register_preparation(contract, prepare, establishes=(FiniteControl,))
    source = determinize(acceptor.ir)
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, planner, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("search.fairness", "usable"), MachineIR, acceptance_kernels(), priority=100)
    runtime.register(
        DefinitionKey("search.fairness", "unusable"),
        MachineIR,
        acceptance_kernels(),
        supports=lambda _: False,
        priority=-100,
    )
    request = Evaluation(ResourceBudget(max_operations=200))
    assert runtime.plan(source).run((), request)
    assert request.usage.operations < 200 and len(constructed) <= 6
    assert any(d.code in ("search-cutoff", "excluded-preparation") for d in request.diagnostics)

    # The same promised repair is not permuted even before snapshots exist.
    other = determinize(acceptor.ir)
    groups = list(planner.search(other, MachineIR, Evaluation()))
    assert sum(map(len, groups)) == 7  # original plus six alternative repairs
    assert all(len(candidate.steps) <= 1 for group in groups for candidate in group)
    assert not other.reference.cached  # Planning promises never execute or issue evidence.


@dataclass(frozen=True)
class PhaseBody:
    observation: Observation
    phase: int


PHASE = Stage(DefinitionKey("search.tests", "phases"), PhaseBody)


@dataclass(frozen=True)
class PhaseIR(IRHandle[PhaseBody]):
    phase: int


def test_repair_can_repeat_after_invalidation_and_actual_cycles_stop(acceptor: ExistentialAcceptor[str]) -> None:
    observation = acceptor.ir.observation
    assert observation is not None

    def make(phase: int) -> PhaseIR:
        snap = Transaction[PhaseBody](acceptor.context, PHASE, lambda _: None).commit(PhaseBody(observation, phase))
        return PhaseIR(Ref.ready(acceptor.context, PHASE, snap, lambda _: None), phase)

    cap_a = Capability[object, bool](
        DefinitionKey("search.tests", "a"),
        lambda s: True if isinstance(s.body, PhaseBody) and s.body.phase in (1, 3) else None,
    )
    cap_b = Capability[object, bool](
        DefinitionKey("search.tests", "b"),
        lambda s: True if isinstance(s.body, PhaseBody) and s.body.phase in (2, 3) else None,
    )
    source = make(0)
    planner = Planner()
    contract_a = OptimizationContract(
        DefinitionKey("search.tests", "repair-a"), (PHASE,), PHASE, semantic_mapping=MAPPING
    )
    contract_b = OptimizationContract(
        DefinitionKey("search.tests", "repair-b"), (PHASE,), PHASE, semantic_mapping=MAPPING
    )

    def advance(source: PhaseIR) -> PhaseIR:
        return make(source.phase + 1)

    def first(_source: PhaseIR) -> PhaseIR:
        return make(1)

    def original(_source: PhaseIR) -> PhaseIR:
        return source

    planner.register_preparation(contract_a, advance, provides=(cap_a,), supports=lambda s: s.phase in (0, 2))
    planner.register_preparation(contract_b, advance, provides=(cap_b,), supports=lambda s: s.phase == 1)
    request = Evaluation(ResourceBudget(max_operations=1000))
    result = planner.satisfy(source, PhaseIR, (), Checkers(), request, capabilities=(cap_a, cap_b))
    assert result.phase == 3
    assert [d.message for d in request.diagnostics if d.code == "selected-preparation"] == [
        str(contract_a.definition),
        str(contract_b.definition),
        str(contract_a.definition),
    ]
    cycle = Planner()
    cycle.register_preparation(contract_a, first, provides=(cap_a,))
    cycle.register_preparation(contract_b, original, provides=(cap_b,))
    request = Evaluation(ResourceBudget(max_operations=1000))
    assert sum(map(len, cycle.search(source, PhaseIR, request))) == 2
    assert any(d.code == "excluded-cycle" for d in request.diagnostics)
    # New identities with alternating, invalidated purposes cannot escape a finite budget.
    expanding = Planner()
    expanding.register_preparation(contract_a, advance, provides=(cap_a,))
    expanding.register_preparation(contract_b, advance, provides=(cap_b,))
    request = Evaluation(ResourceBudget(max_operations=100))
    with pytest.raises(ResourceLimit):
        list(expanding.search(source, PhaseIR, request))
    assert 0 < request.usage.operations <= 100 and request.usage.bytes > 0


def test_planning_does_not_retain_a_condition_on_an_unreported_component(acceptor: ExistentialAcceptor[str]) -> None:
    observation = acceptor.ir.observation
    assert observation is not None
    unknown = DefinitionKey("search.extension", "component-a")
    known = DefinitionKey("search.extension", "component-b")
    a = Property(DefinitionKey("search.tests", "condition-a"), bool, frozenset({unknown}))
    b = Property(DefinitionKey("search.tests", "condition-b"), bool, frozenset({known}))
    checks = Checkers()
    for property_, phases in ((a, (1, 3)), (b, (2, 3))):

        def inspect(
            snapshot: Snapshot[object], _evaluation: Evaluation, phases: tuple[int, int] = phases
        ) -> Assessment:
            assert isinstance(snapshot.body, PhaseBody)
            return Assessment(Verdict.PROVEN if snapshot.body.phase in phases else Verdict.REFUTED)

        checks.register(Checker(property_.definition, property_, PHASE, inspect), trusted=True)
    contract_a = OptimizationContract(
        DefinitionKey("search.tests", "establish-a"),
        (PHASE,),
        PHASE,
        effects=frozenset({unknown}),
        unchanged=frozenset({known}),
        semantic_mapping=MAPPING,
    )
    contract_b = OptimizationContract(
        DefinitionKey("search.tests", "establish-b"),
        (PHASE,),
        PHASE,
        effects=frozenset({known}),
        semantic_mapping=MAPPING,
    )
    initial = Transaction[PhaseBody](acceptor.context, PHASE, lambda _: None).commit(PhaseBody(observation, 0))
    source = PhaseIR(Ref.ready(acceptor.context, PHASE, initial, lambda _: None), 0)

    def advance(source: PhaseIR, contract: OptimizationContract) -> PhaseIR:
        phase = source.phase + 1

        def execute(evaluation: Evaluation) -> Snapshot[PhaseBody]:
            body = evaluation.snapshot(source).body
            return Transaction[PhaseBody](source.context, PHASE, lambda _: None).commit(
                PhaseBody(body.observation, phase)
            )

        return PhaseIR(
            Ref.deferred(Call(source.context, contract, (source.reference,), execute, lambda _: None)), phase
        )

    def first(source: PhaseIR) -> PhaseIR:
        return advance(source, contract_a)

    def second(source: PhaseIR) -> PhaseIR:
        return advance(source, contract_b)

    planner = Planner()
    planner.register_preparation(contract_a, first, establishes=(a,), supports=lambda s: s.phase in (0, 2))
    planner.register_preparation(contract_b, second, establishes=(b,), supports=lambda s: s.phase == 1)
    request = Evaluation(ResourceBudget(max_operations=2000))
    result = planner.satisfy(source, PhaseIR, (a, b), checks, request)
    assert result.phase == 3
    assert [d.message for d in request.diagnostics if d.code == "selected-preparation"] == [
        str(contract_a.definition),
        str(contract_b.definition),
        str(contract_a.definition),
    ]
