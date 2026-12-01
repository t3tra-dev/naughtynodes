"""Exact partial-DFA minima, independent oracle, algorithm selection and bounded preparation."""

from collections.abc import Callable
from itertools import product
from random import Random

import pytest

from naughtynodes import automata
from naughtynodes._native import DfaMinimization, Limits, StorageResult, resource_usage
from naughtynodes._native import ResourceLimit as NativeResourceLimit
from naughtynodes._native import equivalent as native_equivalent
from naughtynodes._native import minimize as native_minimize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.repr import FiniteRelation
from naughtynodes.models import ExistentialAcceptor


def machine(rows: tuple[tuple[int | None, ...], ...], finals: frozenset[int]) -> ExistentialAcceptor[int]:
    domain = FiniteSymbols[int](tuple(range(len(rows[0]))))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        states = [b.state() for _ in rows]
        b.set_initial(states[0])
        for q in finals:
            b.set_final(states[q])
        for q, row in enumerate(rows):
            for label, target in enumerate(row):
                if target is not None:
                    b.transition(source=states[q], input=b.symbol(label), target=states[target])
        return b.finish()


def oracle(rows: tuple[tuple[int | None, ...], ...], finals: frozenset[int]) -> int:
    """Small-test Moore refinement, including an implicit rejecting sink."""
    n = len(rows)
    table = [tuple(n if target is None else target for target in row) for row in rows]
    table.append((n,) * len(rows[0]))
    blocks = [int(q in finals) for q in range(n + 1)]
    while True:
        signatures: dict[tuple[bool, tuple[int, ...]], int] = {}
        following = [
            signatures.setdefault((q in finals, tuple(blocks[t] for t in table[q])), len(signatures))
            for q in range(n + 1)
        ]
        if following == blocks:
            break
        blocks = following
    reached = {0}
    pending = [0]
    while pending:
        for target in table[pending.pop()]:
            if target not in reached:
                reached.add(target)
                pending.append(target)
    return max(1, len({blocks[q] for q in reached} - {blocks[n]}))


def validate(rows: tuple[tuple[int | None, ...], ...], finals: frozenset[int]) -> None:
    source = machine(rows, finals)
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation)
    problem = DfaMinimization(relation.storage)
    candidates: list[Callable[[], StorageResult]] = [problem.hopcroft]
    if problem.alphabet_size == 1:
        candidates.append(problem.unary)
    if problem.is_acyclic:
        candidates.append(problem.acyclic)
    for algorithm in candidates:
        result = algorithm()
        assert result.storage.state_count == oracle(rows, finals)
        assert native_equivalent(relation.storage, result.storage).counterexample is None
        assert result.storage.deterministic().deterministic


def test_random_partial_and_complete_dfas_match_an_independent_minimum() -> None:
    random = Random(4219)
    for _ in range(180):
        n, alphabet = random.randrange(1, 35), random.randrange(0, 7)
        rows = tuple(tuple(random.choice((None, *range(n))) for _ in range(alphabet)) for _ in range(n))
        finals = frozenset(q for q in range(n) if random.randrange(2))
        validate(rows, finals)


def test_all_small_unary_lassos_and_finite_paths() -> None:
    for size in range(1, 8):
        for flags in product((False, True), repeat=size):
            finals = frozenset(q for q, final in enumerate(flags) if final)
            for tail in (*range(size), None):
                rows = tuple((q + 1 if q + 1 < size else tail,) for q in range(size))
                validate(rows, finals)


def test_acyclic_signatures_with_large_alphabet_and_shared_suffixes() -> None:
    random = Random(190)
    for size in (5, 30, 130):
        rows = tuple(tuple(random.choice((None, *range(q + 1, size))) for _ in range(24)) for q in range(size))
        validate(rows, frozenset(q for q in range(size) if random.randrange(2)))

    # Wide height groups exercise radix signature interning rather than just
    # singleton groups along a topological chain. Many differently numbered
    # leaves are equivalent; intermediate signatures have different lengths.
    width, size = 96, 193
    layered: list[tuple[int | None, ...]] = [tuple(range(1, width + 1))]
    layered.extend(tuple(width + 1 + q if label < q % 5 + 1 else None for label in range(width)) for q in range(width))
    layered.extend((None,) * width for _ in range(width))
    assert len(layered) == size
    validate(tuple(layered), frozenset(range(width + 1, size)))


def test_algorithms_keep_their_structural_preconditions() -> None:
    source = machine(((0, None),), frozenset({0}))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation)
    problem = DfaMinimization(relation.storage)
    assert problem.alphabet_size == 2 and not problem.is_acyclic
    from naughtynodes._native import ExecutionError

    with pytest.raises(ExecutionError, match="one-element"):
        problem.unary()
    with pytest.raises(ExecutionError, match="acyclic"):
        problem.acyclic()


@pytest.mark.parametrize("method", ("hopcroft", "unary", "acyclic"))
def test_workspace_limits_fail_before_publication(method: str) -> None:
    source = machine(((1,), (None,)), frozenset({1}))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation)
    with pytest.raises(NativeResourceLimit):
        DfaMinimization(relation.storage, Limits(bytes=0))
    problem = DfaMinimization(relation.storage)
    algorithms = {"hopcroft": problem.hopcroft, "unary": problem.unary, "acyclic": problem.acyclic}
    with pytest.raises(NativeResourceLimit):
        algorithms[method](Limits(bytes=0))
    with pytest.raises(NativeResourceLimit) as failure:
        native_minimize(relation.storage, Limits(operations=problem.usage.operations + 1))
    assert resource_usage(failure.value).operations >= problem.usage.operations
    assert algorithms[method]().storage.state_count == 2


def test_unary_preparation_and_execution_scale_linearly_without_recursion() -> None:
    costs: list[int] = []
    for size in (200, 2000, 20000):
        source = machine(tuple((q + 1 if q + 1 < size else size // 2,) for q in range(size)), frozenset({size - 1}))
        relation = Evaluation().snapshot(source).body.relation
        assert isinstance(relation, FiniteRelation)
        prepared = DfaMinimization(relation.storage)
        result = prepared.unary()
        assert result.storage.state_count == size
        costs.append(prepared.usage.operations + result.usage.operations)
    assert costs[1] <= 11 * costs[0] and costs[2] <= 11 * costs[1]


@pytest.mark.parametrize("kind", ("unary", "acyclic", "hopcroft"))
def test_surface_selects_algorithms_and_shares_preparation(kind: str) -> None:
    if kind == "unary":
        rows = tuple(((q + 1) % 30,) for q in range(30))
    elif kind == "acyclic":
        rows = tuple((q + 1, None) if q + 1 < 30 else (None, None) for q in range(30))
    else:
        rows = tuple(((q + 1) % 30, q) for q in range(30))
    source = machine(rows, frozenset({29}))
    pending = automata.minimize(source)
    assert not pending.ir.reference.cached
    request = Evaluation()
    result = request.snapshot(pending)
    selected = [d.message for d in request.diagnostics if d.code == "selected-kernel"]
    assert f"naughtynodes.native.minimize-{kind}" in selected
    assert sum(d.code == "prepared-minimization" for d in request.diagnostics) == 1
    assert isinstance(result.body.relation, FiniteRelation)
    assert result.body.relation.storage.cardinality == oracle(rows, frozenset({29}))


def test_failed_surface_preparation_is_not_cached() -> None:
    pending = automata.minimize(machine(((1,), (None,)), frozenset({1})))
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(pending)
    assert not pending.ir.reference.cached
    assert pending.accepts((0,))
