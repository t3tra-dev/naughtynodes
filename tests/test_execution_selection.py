"""Route selection checks kernel applicability before committing to execution."""

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Subject
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT


@pytest.mark.parametrize("costed", (False, True))
def test_unavailable_kernel_is_excluded_before_query_runs(acceptor: ExistentialAcceptor[str], costed: bool) -> None:
    unavailable = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests", "unavailable"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    unavailable.register(
        Kernel(
            DefinitionKey("tests", "reject-argument"),
            lambda _: True,
            lambda _s, _a, _e: False,
            supports_argument=lambda _s, word, _e: not word,
        )
    )
    registry = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    registry.register(
        DefinitionKey("tests", "cheap"),
        MachineIR,
        unavailable,
        priority=1,
        estimate=(lambda _s, _t, _a, _w, _e: CostEstimate(0, 0, 0)) if costed else None,
    )
    registry.register(
        DefinitionKey("tests", "viable"),
        MachineIR,
        acceptance_kernels(),
        estimate=(lambda _s, _t, _a, _w, _e: CostEstimate(0, 10, 0)) if costed else None,
    )
    request = Evaluation()
    assert registry.plan(acceptor.ir).run((0, 1), request) == acceptor.accepts(("0", "1"))
    assert any(d.code == "excluded-execution" and "kernel" in str(d.details) for d in request.diagnostics)
    assert not any(d.code == "selected-kernel" and "reject-argument" in d.message for d in request.diagnostics)


def test_failure_after_kernel_selection_is_not_retried(acceptor: ExistentialAcceptor[str]) -> None:
    kernels = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests", "failing-query"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )

    def fail(_snapshot: Snapshot[MachineBody], _word: tuple[int, ...], evaluation: Evaluation) -> bool:
        evaluation.consume(operations=17)
        raise MissingImplementation("Execution failed after selection")

    kernels.register(Kernel(DefinitionKey("tests", "failing-kernel"), lambda _: True, fail))
    registry = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    registry.register(
        DefinitionKey("tests", "first"), MachineIR, kernels, estimate=lambda _s, _t, _a, _w, _e: CostEstimate(0, 0)
    )
    registry.register(
        DefinitionKey("tests", "second"),
        MachineIR,
        acceptance_kernels(),
        estimate=lambda _s, _t, _a, _w, _e: CostEstimate(0, 10),
    )
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="after selection"):
        registry.plan(acceptor.ir).run((), request)
    assert request.usage.operations >= 17
    assert len([d for d in request.diagnostics if d.code == "selected-kernel"]) == 1


@pytest.mark.parametrize("minimum", (0, 10**9))
def test_advisory_bytes_do_not_prune_but_required_minima_do(acceptor: ExistentialAcceptor[str], minimum: int) -> None:
    from naughtynodes.foundation import ResourceBudget

    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(
        DefinitionKey("tests", "large-upper-bound"),
        MachineIR,
        acceptance_kernels(),
        estimate=lambda _s, _t, _a, _w, _e: CostEstimate(0, 0, 10**9, minimum_bytes=minimum, state_upper_bound=10**9),
    )
    request = Evaluation(ResourceBudget(max_bytes=65536))
    if minimum:
        with pytest.raises(MissingImplementation):
            runtime.plan(acceptor.ir).run((0, 1), request)
        assert any(d.code == "excluded-execution" and "minimum" in str(d.details) for d in request.diagnostics)
    else:
        assert runtime.plan(acceptor.ir).run((0, 1), request) == acceptor.accepts(("0", "1"))


@pytest.mark.parametrize("alternatives", (0, 1, 4))
def test_advisory_estimates_share_a_cutoff_and_keep_unknown_candidates(
    acceptor: ExistentialAcceptor[str], alternatives: int
) -> None:
    visits: list[int] = []

    def slow_estimate(
        _source: Subject[object], _target: MachineIR, _word: tuple[int, ...], _workload: Workload, e: Evaluation
    ) -> CostEstimate:
        for i in range(200):
            e.consume(operations=1, bytes=8)
            visits.append(i)
        return CostEstimate(0, 0)

    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(
        DefinitionKey("tests", "usable"),
        MachineIR,
        acceptance_kernels(),
        priority=10,
        estimate=slow_estimate if not alternatives else None,
    )
    for index in range(alternatives):
        unavailable = Kernels[MachineBody, tuple[int, ...], bool](
            DefinitionKey("tests", f"unavailable-{index}"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
        )
        unavailable.register(Kernel(DefinitionKey("tests", f"no-{index}"), lambda _: False, lambda _s, _a, _e: False))
        runtime.register(DefinitionKey("tests", f"slow-{index}"), MachineIR, unavailable, estimate=slow_estimate)
    request = Evaluation(ResourceBudget(max_operations=100, max_bytes=10000))
    assert runtime.plan(acceptor.ir).run((), request)
    assert 0 < len(visits) <= 12  # One request-wide advisory allowance, not one quota per callback.
    assert len(visits) < request.usage.operations < 100
    assert request.usage.bytes >= 8 * len(visits)
    assert any(d.code == "estimation-cutoff" and "candidate retained" in str(d.details) for d in request.diagnostics)
    with pytest.raises(ResourceLimit):
        runtime.plan(acceptor.ir).run((), Evaluation(ResourceBudget(max_operations=0)))
