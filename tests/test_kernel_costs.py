"""Cost estimates rank only semantically applicable candidates, without becoming evidence."""

from collections.abc import Callable
from dataclasses import replace

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.cost import CostEstimate
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.opt import MINIMIZE
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Acyclic, Checkers


def registry() -> Kernels[MachineBody, None, int]:
    return Kernels(DefinitionKey("tests.cost", "query"), STAGE)


def candidate(name: str, value: int, cost: int | None, *, supported: bool = True) -> Kernel[MachineBody, None, int]:
    return Kernel(
        DefinitionKey("tests.cost", name),
        lambda _: supported,
        lambda _s, _a, _e: value,
        estimate=None if cost is None else lambda _s, _a, _e: CostEstimate(0, cost),
    )


def constant_cost(value: CostEstimate) -> Callable[[Snapshot[MachineBody], None, Evaluation], CostEstimate]:
    return lambda _s, _a, _e: value


def recording(calls: list[int], value: int) -> Callable[[Snapshot[MachineBody], None, Evaluation], int]:
    return lambda _s, _a, _e: calls.append(value) or value


def test_cost_does_not_replace_prerequisites_or_force_all_alternatives(acceptor: ExistentialAcceptor[str]) -> None:
    kernels = registry()
    kernels.register(replace(candidate("cheap-unproven", 0, 0), requires=(Acyclic,)))
    kernels.register(candidate("working", 1, 10))
    kernels.register(candidate("expensive", 2, 100))
    assert kernels.run(acceptor.ir, None, Evaluation(), checkers=Checkers()) == 1


def test_unknown_estimates_stay_eligible_and_explicit_priorities_remain_authoritative(
    acceptor: ExistentialAcceptor[str],
) -> None:
    kernels = registry()
    kernels.register(candidate("unknown", 1, None))
    kernels.register(candidate("inapplicable", 2, 0, supported=False))
    assert kernels.run(acceptor.ir, None, Evaluation()) == 1
    kernels.register(candidate("known", 3, 10))
    assert kernels.run(acceptor.ir, None, Evaluation()) == 3
    kernels.register(replace(candidate("host-choice", 4, None), priority=5))
    assert kernels.run(acceptor.ir, None, Evaluation()) == 4


def test_cost_ties_are_explicit_and_not_resolved_by_registration_order(acceptor: ExistentialAcceptor[str]) -> None:
    kernels = registry()
    kernels.register(candidate("a", 1, 10))
    kernels.register(candidate("b", 2, 10))
    with pytest.raises(ContractError, match="Ambiguous"):
        kernels.run(acceptor.ir, None, Evaluation())


def test_estimation_is_bounded_and_its_partial_work_is_charged(acceptor: ExistentialAcceptor[str]) -> None:
    calls: list[int] = []

    def estimate(_s: Snapshot[MachineBody], _a: None, request: Evaluation) -> CostEstimate:
        request.consume(operations=23)
        request.consume(operations=10_000)
        pytest.fail("The optional estimator must stop at its allowance.")

    kernels = registry()
    kernels.register(replace(candidate("slow-estimate", 1, None), estimate=estimate))
    kernels.register(replace(candidate("viable", 2, 10), run=recording(calls, 2)))
    request = Evaluation(ResourceBudget(max_operations=500))
    assert kernels.run(acceptor.ir, None, request) == 2
    assert calls == [2] and request.usage.operations >= 23
    assert any(d.code == "kernel-estimate-unknown" for d in request.diagnostics)


def test_required_minima_can_fall_back_to_lower_priority_but_estimates_are_not_limits(
    acceptor: ExistentialAcceptor[str],
) -> None:
    kernels = registry()
    kernels.register(
        replace(
            candidate("large", 0, 0),
            priority=5,
            estimate=constant_cost(CostEstimate(0, 0, minimum_bytes=10**9)),
        )
    )
    kernels.register(replace(candidate("fits", 1, 1), estimate=constant_cost(CostEstimate(0, 1, 10**9))))
    assert kernels.run(acceptor.ir, None, Evaluation(ResourceBudget(max_bytes=100_000))) == 1


def test_execution_failure_does_not_retry_a_different_kernel(acceptor: ExistentialAcceptor[str]) -> None:
    calls: list[int] = []

    def fail(_s: Snapshot[MachineBody], _a: None, evaluation: Evaluation) -> int:
        calls.append(1)
        evaluation.consume(operations=9)
        raise MissingImplementation("Failure after selection")

    kernels = registry()
    kernels.register(replace(candidate("first", 1, 1), run=fail))
    kernels.register(replace(candidate("second", 2, 10), run=recording(calls, 2)))
    with pytest.raises(MissingImplementation, match="after selection"):
        kernels.run(acceptor.ir, None, Evaluation())
    assert calls == [1]


def test_objective_is_independent_of_preservation_and_forms_part_of_the_operation_contract() -> None:
    assert MINIMIZE.objective == DefinitionKey("naughtynodes.acceptance", "minimum-partial-dfa-states")
    other = replace(MINIMIZE, objective=DefinitionKey("tests", "minimum-nfa-states"))
    assert other.semantic_mapping == MINIMIZE.semantic_mapping and other != MINIMIZE


def test_all_candidates_excluded_by_required_resources_report_a_resource_failure(
    acceptor: ExistentialAcceptor[str],
) -> None:
    kernels = registry()
    for name in ("a", "b"):
        kernels.register(replace(candidate(name, 0, 0), estimate=constant_cost(CostEstimate(minimum_bytes=10**9))))
    with pytest.raises(ResourceLimit):
        kernels.run(acceptor.ir, None, Evaluation(ResourceBudget(max_bytes=100_000)))
