from dataclasses import dataclass, field
from typing import cast

import pytest
from nn_demo.symbolic import Intervals, integer_domain

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate, PredicateAlgebra, partition
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.labels import enumerate_reachable
from naughtynodes.properties import Scope


@pytest.mark.parametrize("kind", ("finite", "interval"))
def test_predicate_partition_accounts_for_inner_work_and_failed_allocations(kind: str) -> None:
    if kind == "finite":
        domain = FiniteSymbols(range(100_000))
        algebra = cast(PredicateAlgebra[object], FinitePredicate.algebra(domain.type, Evaluation()))
        label: object = FinitePredicate(domain.type, frozenset(range(0, 100_000, 2)))
    else:
        integers = integer_domain(Context())
        algebra = cast(PredicateAlgebra[object], Intervals.algebra(integers, Evaluation()))
        label = Intervals(integers, tuple((i, i + 1) for i in range(0, 10_000, 2)))
    with pytest.raises(ResourceLimit, match="bytes"):
        partition(algebra, (label,), Evaluation(ResourceBudget(max_bytes=0)))
    partial = Evaluation(ResourceBudget(max_operations=200))
    with pytest.raises(ResourceLimit, match="operations"):
        partition(algebra, (label,), partial)
    assert partial.usage.operations > 100 and partial.usage.bytes > 0
    request = Evaluation()
    cells = partition(algebra, (label,), request)
    assert len(cells) == 2 and {cell.labels for cell in cells} == {frozenset(), frozenset({0})}
    assert request.usage.operations > 5000 and request.usage.bytes > 5000


def test_finite_universe_creation_is_budgeted() -> None:
    domain = FiniteSymbols(range(100_000))
    request = Evaluation(ResourceBudget(max_bytes=1024))
    with pytest.raises(ResourceLimit):
        FinitePredicate.algebra(domain.type, request)
    assert 0 < request.usage.bytes <= 1024 and request.usage.operations > 0


@dataclass
class EnumeratedCursor:
    algebra: PredicateAlgebra[FinitePredicate[object]]
    # A finite number closes the chain; None supplies infinitely many configurations.
    last: int | None
    reads: list[int] = field(default_factory=list[int])
    initial = 0
    epsilon_free = True

    def close(self) -> None:
        pass

    def accepting(self, state: int) -> bool:
        return state % 2 == 0

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        self.reads.append(state)
        return () if state == self.last else ((self.algebra.universe, state + 1),)


@pytest.mark.parametrize("last", (100, None))
@pytest.mark.parametrize("resource", ("states", "transitions"))
@pytest.mark.parametrize("limit", (0, 5))
def test_common_enumeration_enforces_config_and_edge_limits(last: int | None, resource: str, limit: int) -> None:
    domain = FiniteSymbols(("a",))
    cursor = EnumeratedCursor(FinitePredicate.algebra(domain.type, Evaluation()), last)
    budget = ResourceBudget(max_states=limit) if resource == "states" else ResourceBudget(max_transitions=limit)
    request = Evaluation(budget)
    with pytest.raises(ResourceLimit, match=resource):
        enumerate_reachable(cursor, request)
    assert getattr(request.usage, resource) == limit
    assert len(cursor.reads) <= limit + 1
    if resource == "states" and limit == 0:
        assert cursor.reads == []
    else:
        assert request.usage.operations > 0 and request.usage.bytes > 0


def test_enumeration_counts_new_records_and_keeps_shared_predicates() -> None:
    domain = FiniteSymbols(("a",))
    cursor = EnumeratedCursor(FinitePredicate.algebra(domain.type, Evaluation()), 100)
    request = Evaluation(ResourceBudget(max_states=101, max_transitions=100))
    graph, finals = enumerate_reachable(cursor, request)
    assert len(graph.rows) == request.usage.states == 101
    assert sum(map(len, graph.rows)) == request.usage.transitions == 100
    assert graph.scope is Scope.REACHABLE and finals == frozenset(range(0, 101, 2))
    assert all(label is cursor.algebra.universe for row in graph.rows for label, _ in row)
    assert cursor.reads == list(range(101))

    class Cycle(EnumeratedCursor):
        def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
            self.reads.append(state)
            return ((self.algebra.universe, (state + 1) % 3),)

    cyclic = Cycle(cursor.algebra, None)
    bounded = Evaluation(ResourceBudget(max_states=3, max_transitions=3))
    cycle, _ = enumerate_reachable(cyclic, bounded)
    assert len(cycle.rows) == bounded.usage.states == bounded.usage.transitions == 3
    assert cyclic.reads == [0, 1, 2]
