"""Output-sensitive quotienting and target-independent elimination against oracles."""

import random
import re
from dataclasses import replace
from itertools import product
from typing import cast

import pytest
from nn_reir import Builder, Source, emit
from nn_reir.automata import DFA, bitsets, eliminate_dfa, language_algebra

from naughtynodes.algebra.semiring import BOOLEAN, KleeneStar
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine.elimination import eliminate, eliminate_all, prepare
from naughtynodes.machine.labels import LabelGraph
from naughtynodes.machine.quotient import minimize_outputs


def test_quotient_distinguishes_rejection_from_false_and_retains_output_ranks() -> None:
    context, evaluation = Context(), Evaluation()
    graph = LabelGraph(bitsets(context, 2), 0, (((1, 1), (2, 2)), ((3, 3),), ((3, 4),), (), (), ()), ((),) * 6)
    outputs = (None, False, 7, 21, 21, 99)
    result = minimize_outputs(graph, outputs, evaluation)
    assert result.state_map[1] != result.state_map[2]
    assert result.state_map[3] == result.state_map[4]
    assert result.state_map[5] is None
    before, after = DFA(graph, outputs), DFA(result.graph, result.outputs)
    for size in range(5):
        for word in product(range(2), repeat=size):
            assert before.run(word, evaluation) == after.run(word, evaluation)
    assert after.run((0,), evaluation) is False
    assert after.run((1,), evaluation) == 7


def test_partial_quotient_drops_dead_residual_and_complete_retains_implicit_sink() -> None:
    graph = LabelGraph(bitsets(Context(), 2), 0, (((1, 1), (2, 2)), (), ((3, 2),)), ((),) * 3)
    partial = minimize_outputs(graph, (None, 5, None), Evaluation())
    complete = minimize_outputs(graph, (None, 5, None), Evaluation(), complete=True)
    assert len(partial.graph.rows) == 2 and partial.state_map[2] is None
    assert len(complete.graph.rows) == 3 and complete.state_map[2] is not None
    assert all(sum(bits for bits, _ in row) == 3 for row in complete.graph.rows)
    rejected = cast(tuple[int | None, ...], (None, None, None))
    empty = minimize_outputs(graph, rejected, Evaluation())
    assert empty.outputs == (None,) and empty.graph.rows == ((),)


def test_quotient_rejects_nondeterminism_and_epsilon_edges() -> None:
    graph = LabelGraph(bitsets(Context(), 2), 0, (((3, 0), (1, 1)), ()), ((), ()))
    with pytest.raises(PreconditionError):
        minimize_outputs(graph, (None, 1), Evaluation())
    with pytest.raises(PreconditionError):
        minimize_outputs(replace(graph, epsilon=((1,), ())), (None, 1), Evaluation())
    with pytest.raises(ResourceLimit):
        minimize_outputs(graph, (None, 1), Evaluation(ResourceBudget(max_operations=1)))


@pytest.mark.parametrize("seed", range(8))
def test_output_quotients_and_elimination_preserve_small_generated_automata(seed: int) -> None:
    randomizer, context, evaluation = random.Random(seed), Context(), Evaluation()
    rows: list[tuple[tuple[int, int], ...]] = []
    for _ in range(4):
        rows.append(tuple((1 << byte, randomizer.randrange(4)) for byte in range(2) if randomizer.randrange(3)))
    outputs = tuple(randomizer.choice((None, 3, 7)) for _ in range(4))
    graph = LabelGraph(bitsets(context, 2), 0, tuple(rows), ((),) * 4)
    quotient = minimize_outputs(graph, outputs, evaluation)
    before, after = DFA(graph, outputs), DFA(quotient.graph, quotient.outputs)
    lowered = eliminate_dfa(
        quotient.graph, tuple(i for i, output in enumerate(quotient.outputs) if output == 7), evaluation
    )
    regex = re.compile(emit(lowered.ir, evaluation).pattern.encode("ascii"))
    for size in range(6):
        for word in product(range(2), repeat=size):
            expected = before.run(word, evaluation)
            assert after.run(word, evaluation) == expected
            assert (regex.fullmatch(bytes(word)) is not None) == (expected == 7)


def test_elimination_preserves_noncommutative_path_order_and_ignores_unreachable_cycles() -> None:
    evaluation = Evaluation()
    builder = Builder(evaluation=evaluation)
    algebra, star = language_algebra(builder)
    graph = prepare(
        4,
        0,
        (2,),
        ((0, 1, builder.literal(b"a")), (1, 2, builder.literal(b"b")), (3, 3, builder.literal(b"z"))),
        algebra,
        evaluation,
    )
    assert graph.active == (0, 1, 2)
    result = eliminate_all(graph, algebra, star, evaluation)
    assert emit(builder.finish(result.expression(algebra)), evaluation).pattern == r"\x61\x62"
    assert result.order == (0, 1, 2)


def test_elimination_requires_declared_algebra_and_honors_intermediate_limits() -> None:
    star = KleeneStar(BOOLEAN.definition, lambda _value, _e: True)
    graph = prepare(2, 0, (1,), ((0, 1, True),), BOOLEAN, Evaluation())
    with pytest.raises(ResourceLimit):
        eliminate(graph, 0, BOOLEAN, star, Evaluation(), max_edges=1)
    with pytest.raises(ContractError):
        eliminate(graph, 0, BOOLEAN, star, Evaluation(), max_edges=-1)
    with pytest.raises(ContractError):
        eliminate(graph, 0, BOOLEAN, replace(star, semiring=DefinitionKey("tests", "wrong")), Evaluation())
    with pytest.raises(ContractError):
        language_algebra(Builder(), "tagged")


def test_beam_scores_real_source_cost_and_never_loses_fixed_order_baseline() -> None:
    graph = LabelGraph(bitsets(Context(), 2), 0, (((1, 1), (2, 2)), ((1, 2), (2, 0)), ((1, 0), (2, 2))), ((),) * 3)

    def objective(source: Source) -> tuple[int, ...]:
        return (len(source.pattern),)

    baseline = eliminate_dfa(graph, (1,), Evaluation(), measure=objective)
    searched = eliminate_dfa(graph, (1,), Evaluation(), measure=objective, beam_width=3)
    before, after = emit(baseline.ir, Evaluation()), emit(searched.ir, Evaluation())
    assert len(after.pattern) <= len(before.pattern) and searched.explored > 0
    regex, original = re.compile(after.pattern.encode()), DFA(graph, (None, True, None))
    for size in range(7):
        for word in product(range(2), repeat=size):
            assert (regex.fullmatch(bytes(word)) is not None) == (original.run(word, Evaluation()) is True)
