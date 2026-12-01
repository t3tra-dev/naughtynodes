"""Loops, upper bounds, widening, nonconvergence and analysis-cache integration."""

from dataclasses import replace

import pytest
from nn_demo.compiler_tools import SYMBOL_FLOW, example_input, install

from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.dataflow import FlowProblem, Lattice, solve
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit


def test_loop_propagation_distinguishes_unreachable_nodes_from_bottom() -> None:
    graph = ((1,), (2,), (1, 3), (), ())
    lattice = Lattice[frozenset[int]](frozenset(), lambda a, b, _e: a | b, lambda a, b, _e: a <= b)
    problem = FlowProblem(
        tuple(range(5)),
        lambda node, _e: graph[node],
        lambda node, value, _e: value | {node},
        ((0, frozenset[int]()),),
        lattice,
    )
    result = solve(problem, Evaluation()).require_convergence()
    values = dict(result.values)
    assert values[1] == values[2] == values[3] == frozenset({0, 1, 2})
    assert values[0] == values[4] == frozenset()
    assert result.reached == frozenset({0, 1, 2, 3})


def test_widening_reaches_an_overapproximation_in_an_infinite_height_domain() -> None:
    lattice = Lattice[int | None](
        0,
        lambda a, b, _e: None if a is None or b is None else max(a, b),
        lambda a, b, _e: b is None or (a is not None and a <= b),
        lambda _a, _b, _e: None,
    )
    problem = FlowProblem(
        (0,), lambda _n, _e: (0,), lambda _n, value, _e: None if value is None else value + 1, ((0, 0),), lattice
    )
    result = solve(problem, Evaluation(), widen_after=2).require_convergence()
    assert dict(result.values)[0] is None and result.updates == 3


def test_iteration_cutoff_is_not_a_converged_invariant_or_resource_failure() -> None:
    lattice = Lattice[int](0, lambda a, b, _e: max(a, b), lambda a, b, _e: a <= b)
    problem = FlowProblem((0,), lambda _n, _e: (0,), lambda _n, value, _e: value + 1, ((0, 0),), lattice)
    request = Evaluation()
    result = solve(problem, request, max_updates=3)
    assert not result.converged and dict(result.values)[0] == 2
    with pytest.raises(ContractError, match="fixed point"):
        result.require_convergence()
    assert any(d.code == "dataflow-cutoff" for d in request.diagnostics)
    with pytest.raises(ResourceLimit):
        solve(problem, Evaluation(ResourceBudget(max_operations=10)))


def test_invalid_join_transfer_and_graph_are_rejected() -> None:
    lattice = Lattice[int](0, lambda a, b, _e: max(a, b), lambda a, b, _e: a <= b)
    problem = FlowProblem((0,), lambda _n, _e: (0,), lambda _n, value, _e: 1 - value, ((0, 0),), lattice)
    with pytest.raises(ContractError, match="monotone"):
        solve(problem, Evaluation())

    def invalid_join(a: int, _b: int, _e: Evaluation) -> int:
        return a

    def invalid_successor(_node: int, _e: Evaluation) -> tuple[int, ...]:
        return (1,)

    with pytest.raises(ContractError, match="upper bound"):
        solve(replace(problem, seeds=((0, 1),), lattice=replace(lattice, join=invalid_join)), Evaluation())
    with pytest.raises(ContractError, match="undeclared"):
        solve(replace(problem, successors=invalid_successor), Evaluation())
    with pytest.raises(ContractError, match="distinct"):
        solve(replace(problem, nodes=(0, 0)), Evaluation())


def test_deep_graph_is_iterative_and_result_fits_existing_analysis_cache() -> None:
    lattice = Lattice[bool](False, lambda a, b, _e: a or b, lambda a, b, _e: not a or b)
    problem = FlowProblem(
        tuple(range(2000)), lambda n, _e: () if n == 1999 else (n + 1,), lambda _n, v, _e: v, ((0, True),), lattice
    )
    result = solve(problem, Evaluation()).require_convergence()
    assert len(result.reached) == 2000 and all(value for _, value in result.values)
    host = install().host
    source = example_input(host)
    request = Evaluation()
    snapshot = request.snapshot(source)
    first = host.compiler.checkers.analyze(SYMBOL_FLOW, snapshot, request)
    second = host.compiler.checkers.analyze(SYMBOL_FLOW, snapshot, Evaluation())
    assert second is first and first.converged
    assert dict(first.values)[snapshot.body.root.index] == frozenset({0})
