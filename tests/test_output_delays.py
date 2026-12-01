"""Cyclic output delays do not change the finite path-pair contract."""

from itertools import product
from random import Random
from typing import cast

import pytest
from nn_demo.cost_output import Cost, CostArc, CostRelation
from nn_demo.cost_output import install_output_checkers as install_cost

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.machine import MachineIR
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import Assessment, Checkers, Functional, Proven, Refuted, Unambiguous, Unknown, Verdict
from naughtynodes.standard import install_checkers
from naughtynodes.word_analysis import OutputArc, OutputGraph, PairedRuns, WordWitness, analyze


@pytest.mark.parametrize("different", (False, True))
def test_two_cyclic_runs_with_delayed_terminal_words_have_independent_properties(different: bool) -> None:
    inputs = FiniteSymbols[str](("a",))
    outputs = FiniteSymbols[str](("x", "y"), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        start, left, right = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(left)
        b.set_final(right, output=b.word(("y" if different else "x",)))
        b.transition(source=start, target=left, input=b.symbol("a"), output=b.word(("x",)))
        b.transition(source=start, target=right, input=b.symbol("a"), output=b.word(()))
        for state in (left, right):
            b.transition(source=state, target=state, input=b.symbol("a"), output=b.word(("x",)))
        source = b.finish()
    cost = MachineIR.from_relation(
        CostRelation(
            inputs.type,
            outputs.type,
            0,
            (
                (CostArc(0, 1, (0,), Cost(2)), CostArc(0, 2, (), Cost(3))),
                (CostArc(0, 1, (0,), Cost(1)),),
                (CostArc(0, 2, (0,), Cost(1)),),
            ),
            ((), (((), Cost(0)),), (((1 if different else 0,), Cost(0)),)),
        )
    )
    checks = Checkers()
    install_checkers(checks)
    install_cost(checks)
    for ir in (source.ir, Compiler().lower(source, to=EncodedIR), cost):
        functional = checks.evaluate(ir, Functional, Evaluation())
        assert isinstance(functional, Refuted if different else Proven)
        ambiguous = checks.evaluate(ir, Unambiguous, Evaluation())
        assert isinstance(ambiguous, Refuted)
        witness = cast(WordWitness, ambiguous.counterexample).decode(Evaluation())
        assert witness["left_path"] != witness["right_path"]


def test_pair_analysis_matches_finite_execution_samples_and_replays_counterexamples() -> None:
    random = Random(23)
    inputs = FiniteSymbols[str](("a", "b"))
    outputs = FiniteSymbols[str](("x", "y"), context=inputs.context)
    words = ((), (0,), (1,), (0, 1), (1, 0))
    for _ in range(80):
        rows = tuple(
            tuple(
                OutputArc(random.randrange(2), random.choice(words), random.randrange(3))
                for _ in range(random.randrange(4))
            )
            for _ in range(3)
        )
        finals = tuple(tuple(random.choice(words) for _ in range(random.randrange(3))) for _ in range(3))
        graph = OutputGraph(inputs.type, outputs.type, 0, rows, finals)
        result = analyze(graph, Evaluation())
        assert result.visited <= 2 * len(rows) ** 2

        def outcomes(word: tuple[int, ...]) -> list[tuple[int, ...]]:
            current: list[tuple[int, tuple[int, ...]]] = [(0, ())]
            for symbol in word:
                current = [
                    (arc.target, emitted + arc.output)
                    for state, emitted in current
                    for arc in rows[state]
                    if arc.label == symbol
                ]
            return [emitted + final for state, emitted in current for final in finals[state]]

        for size in range(4):
            for word in product((0, 1), repeat=size):
                values = outcomes(word)
                if result.functional.verdict is Verdict.PROVEN:
                    assert len(set(values)) <= 1
                if result.unambiguous.verdict is Verdict.PROVEN:
                    assert len(values) <= 1
        for assessment in (result.functional, result.unambiguous):
            if assessment.verdict is not Verdict.REFUTED:
                continue
            witness = cast(WordWitness, assessment.counterexample).decode(Evaluation())
            input_word = cast(tuple[str, ...], witness["input"])
            for side in ("left", "right"):
                path = cast(tuple[tuple[int, int] | tuple[int, str, int], ...], witness[f"{side}_path"])
                current = graph.initial
                emitted: list[int] = []
                for i, (state, arc_index) in enumerate(cast(tuple[tuple[int, int], ...], path[:-1])):
                    assert state == current
                    arc = rows[state][arc_index]
                    assert inputs.symbols[arc.label] == input_word[i]
                    emitted.extend(arc.output)
                    current = arc.target
                state, _, terminal = cast(tuple[int, str, int], path[-1])
                assert state == current and len(input_word) == len(path) - 1
                emitted.extend(finals[state][terminal])
                assert tuple(outputs.symbols[i] for i in emitted) == witness[f"{side}_output"]
            if assessment is result.functional:
                assert witness["left_output"] != witness["right_output"]
            else:
                assert witness["left_path"] != witness["right_path"]
        with pytest.raises(ResourceLimit):
            analyze(graph, Evaluation(ResourceBudget(max_bytes=0)))


def test_output_analysis_unavailability_does_not_block_path_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_output_properties import branching

    from naughtynodes.encoded import analysis as encoded_analysis
    from naughtynodes.machine import output_analysis

    def unavailable(_runs: PairedRuns, _evaluation: Evaluation) -> Assessment:
        raise MissingImplementation("No output comparison implementation for this request.")

    monkeypatch.setattr(output_analysis, "functional", unavailable)
    monkeypatch.setattr(encoded_analysis, "functional", unavailable)
    checks = Checkers()
    install_checkers(checks)
    source = branching(different=False)
    for ir in (source.ir, Compiler().lower(source, to=EncodedIR)):
        assert isinstance(checks.evaluate(ir, Functional, Evaluation()), Unknown)
        assert isinstance(checks.evaluate(ir, Unambiguous, Evaluation()), Refuted)
