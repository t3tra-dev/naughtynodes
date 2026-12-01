"""Refutations retain structural runs independently of semantic symbol presentation."""

from dataclasses import dataclass

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import Checkers, Functional, Proven, Refuted, Scope, Unambiguous, Verdict
from naughtynodes.standard import install_checkers
from naughtynodes.word_analysis import OutputArc, OutputGraph, WordWitness, analyze


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str


@pytest.mark.parametrize("different", (False, True))
def test_custom_symbols_preserve_verdicts_scope_and_snapshot_binding(different: bool) -> None:
    inputs = FiniteSymbols((Symbol("a"),))
    outputs = FiniteSymbols((Symbol("x"), Symbol("y")), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        start, left, right = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(left)
        b.set_final(right)
        for state, name in ((left, "x"), (right, "y" if different else "x")):
            b.transition(source=start, target=state, input=b.symbol(Symbol("a")), output=b.word((Symbol(name),)))
        source = b.finish()
    checkers = Checkers()
    install_checkers(checkers)
    for ir in (source.ir, Compiler().lower(source, to=EncodedIR)):
        snapshot = Evaluation().snapshot(ir)
        functional = checkers.evaluate(ir, Functional, Evaluation())
        assert isinstance(functional, Refuted if different else Proven)
        result = checkers.evaluate(ir, Unambiguous, Evaluation())
        assert isinstance(result, Refuted) and isinstance(result.counterexample, WordWitness)
        result.verify(snapshot, Unambiguous)
        with pytest.raises(ContractError):
            result.verify(snapshot, Unambiguous.within(Scope.ALL_CONFIGS))
        witness = result.counterexample
        assert witness.graph.domain is inputs.type and witness.graph.output_domain is outputs.type
        assert witness.left_path != witness.right_path
        decoded = witness.decode(Evaluation())
        assert decoded["input"] == (Symbol("a"),)
        assert (decoded["left_output"] != decoded["right_output"]) is different
        with pytest.raises(ResourceLimit):
            witness.decode(Evaluation(ResourceBudget(max_bytes=0)))
        assert checkers.evaluate(ir, Unambiguous, Evaluation()) is result
        other = Compiler().lower(source, to=EncodedIR)
        with pytest.raises(ContractError):
            result.verify(Evaluation().snapshot(other), Unambiguous)


def test_missing_symbol_decoder_cannot_erase_an_established_refutation() -> None:
    context = Context()
    domain, output = context.domain_type(1, str), context.domain_type(2, str)
    graph = OutputGraph(domain, output, 0, ((OutputArc(0, (0,), 1), OutputArc(0, (1,), 1)), ()), ((), ((),)))
    result = analyze(graph, Evaluation())
    for assessment in (result.unambiguous, result.functional):
        assert assessment.verdict is Verdict.REFUTED and isinstance(assessment.counterexample, WordWitness)
        witness = assessment.counterexample
        assert witness.outputs(Evaluation()) == ((0,), (1,))
        with pytest.raises(MissingImplementation, match="decoder"):
            witness.decode(Evaluation())
        assert assessment.verdict is Verdict.REFUTED
