from itertools import product

import pytest
from nn_demo.cost_output import MIN_PLUS, Cost, CostArc, CostRelation, coalesce, execution

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.semiring import NATURAL
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine import MachineIR


def test_min_plus_coalesces_the_same_keys_with_different_observation_semantics() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    relation = CostRelation(
        domain.type,
        domain.type,
        0,
        (
            (
                CostArc(0, 0, (), Cost(7)),
                CostArc(0, 0, (), Cost(2)),
                CostArc(0, 0, (1,), Cost(3)),
                CostArc(1, 0, (), Cost(None)),
            ),
        ),
        ((((), Cost(0)), ((0,), Cost(5)), ((0,), Cost(8))),),
    )
    source = MachineIR.from_relation(relation)
    transformed = coalesce(source)
    assert not transformed.reference.cached
    runtime = execution()
    before, after = runtime.plan(source), runtime.plan(transformed)
    for size in range(4):
        for word in product((0, 1), repeat=size):
            # Independent path enumeration; no aggregation during traversal and no Semiring callbacks.
            paths: list[tuple[int, tuple[int, ...], int]] = [(0, (), 0)]
            for label in word:
                paths = [
                    (a.target, output + a.output, cost + a.weight.value)
                    for state, output, cost in paths
                    for a in relation.rows[state]
                    if a.label == label and a.weight.value is not None
                ]
            expected: dict[tuple[int, ...], int] = {}
            for state, output, cost in paths:
                for suffix, final in relation.finals[state]:
                    assert final.value is not None
                    total = cost + final.value
                    expected[output + suffix] = min(expected.get(output + suffix, total), total)
            actual = before.run(word, Evaluation())
            assert actual == after.run(word, Evaluation())
            assert {w: c.value for w, c in actual.entries} == expected
    lowered = Evaluation().snapshot(transformed).body.relation
    assert isinstance(lowered, CostRelation) and len(lowered.rows[0]) == 2
    assert NATURAL.coalesce((("edge", 7), ("edge", 2)), Evaluation()) == {"edge": 9}
    assert MIN_PLUS.coalesce((("edge", Cost(7)), ("edge", Cost(2))), Evaluation()) == {"edge": Cost(2)}
    assert before.run((), Evaluation()).entries == (((), Cost(0)), ((0,), Cost(5)))
    assert before.run((1,), Evaluation()).entries == ()


def test_min_plus_limb_work_and_allocation_are_budgeted() -> None:
    small, large = Evaluation(), Evaluation()
    MIN_PLUS.multiply(Cost(255), Cost(255), small)
    MIN_PLUS.multiply(Cost(1 << 1_000_000), Cost(1 << 1_000_000), large)
    assert large.usage.operations > small.usage.operations + 30_000
    assert large.usage.bytes > 100_000
    with pytest.raises(ResourceLimit):
        MIN_PLUS.multiply(Cost(1), Cost(2), Evaluation(ResourceBudget(max_bytes=0)))


def test_min_plus_acyclic_epsilon_elimination_preserves_output_costs_and_terminals() -> None:
    from nn_demo.cost_output import eliminate_epsilon

    from naughtynodes.foundation.diagnostics import PreconditionError

    domain = FiniteSymbols[str](("a", "b"))
    source = CostRelation(
        domain.type,
        domain.type,
        0,
        (
            (CostArc(None, 1, (0,), Cost(7)), CostArc(None, 1, (0,), Cost(2)), CostArc(1, 2, (), Cost(None))),
            (CostArc(None, 2, (1,), Cost(3)),),
            (CostArc(0, 0, (), Cost(5)),),
        ),
        ((((), Cost(9)),), (((), Cost(4)), ((1,), Cost(1))), (((), Cost(2)),)),
    )
    ir = MachineIR.from_relation(source)
    plan = eliminate_epsilon(ir)
    failed = Evaluation(ResourceBudget(max_bytes=512))
    with pytest.raises(ResourceLimit):
        failed.snapshot(plan)
    assert not plan.reference.cached and failed.usage.bytes > 0
    before, after = execution().plan(ir), execution().plan(plan)
    for size in range(4):
        for word in product((0, 1), repeat=size):

            def closure(paths: list[tuple[int, tuple[int, ...], int]]) -> list[tuple[int, tuple[int, ...], int]]:
                for state, output, cost in paths:
                    for arc in source.rows[state]:
                        if arc.label is None and arc.weight.value is not None:
                            paths.append((arc.target, output + arc.output, cost + arc.weight.value))
                return paths

            paths = closure([(0, (), 0)])
            for label in word:
                paths = closure(
                    [
                        (arc.target, output + arc.output, cost + arc.weight.value)
                        for state, output, cost in paths
                        for arc in source.rows[state]
                        if arc.label == label and arc.weight.value is not None
                    ]
                )
            expected: dict[tuple[int, ...], int] = {}
            for state, output, cost in paths:
                for suffix, final in source.finals[state]:
                    if final.value is not None:
                        value = cost + final.value
                        expected[output + suffix] = min(expected.get(output + suffix, value), value)
            actual = before.run(word, Evaluation())
            assert {w: c.value for w, c in actual.entries} == expected
            assert actual == after.run(word, Evaluation())
    assert before.run((), Evaluation()).entries == (((), Cost(9)), ((0,), Cost(6)), ((0, 1), Cost(3)))
    body = Evaluation().snapshot(plan).body.relation
    assert isinstance(body, CostRelation) and all(a.label is not None for row in body.rows for a in row)
    cyclic = CostRelation(domain.type, domain.type, 0, ((CostArc(None, 0, (), Cost(0)),),), ((((), Cost(0)),),))
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(eliminate_epsilon(MachineIR.from_relation(cyclic)))
