from dataclasses import replace
from typing import cast

import pytest
from nn_demo.cost_output import Cost, CostArc, CostRelation
from nn_demo.cost_output import install_output_checkers as install_cost

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine import MachineIR
from naughtynodes.machine.repr import STAGE, MachineBody, validate_snapshot
from naughtynodes.machine.weighted_output import coalesce, install_output_checkers
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import (
    Checkers,
    Functional,
    Passes,
    Proven,
    Refuted,
    Scope,
    Transformation,
    Unambiguous,
    Unknown,
)
from naughtynodes.semantics.weights import WEIGHTED_WORDS
from naughtynodes.word_analysis import WordWitness


def branching(*, different: bool, dead: bool = False) -> WeightedTransducer[str, str]:
    domain = FiniteSymbols[str](("a", "b"))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        start, first, second = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(first)
        if not dead:
            b.set_final(second)
        for target, output in ((first, "a"), (second, "b" if different else "a")):
            b.transition(source=start, target=target, input=b.symbol("a"), output=b.word((output,)))
        return b.finish()


def test_functional_and_unambiguous_describe_different_observations_and_witnesses() -> None:
    checks = Checkers()
    install_output_checkers(checks)
    same = branching(different=False)
    first = Evaluation()
    functional = checks.evaluate(same, Functional, first)
    assert isinstance(functional, Proven)
    second = Evaluation()
    ambiguous = checks.evaluate(same, Unambiguous, second)
    assert isinstance(ambiguous, Refuted)
    witness = cast(WordWitness, ambiguous.counterexample).decode(Evaluation())
    assert witness["input"] == ("a",)
    assert witness["left_output"] == witness["right_output"] == ("a",)
    assert witness["left_path"] != witness["right_path"]
    assert second.usage.states < first.usage.states  # Both properties reuse one paired-run analysis.
    with pytest.raises(ContractError):
        functional.evidence.verify(Evaluation().snapshot(same), Functional.within(Scope.ALL_CONFIGS))

    different = branching(different=True)
    result = checks.evaluate(different, Functional, Evaluation())
    assert isinstance(result, Refuted)
    witness = cast(WordWitness, result.counterexample).decode(Evaluation())
    assert witness["input"] == ("a",)
    assert {witness["left_output"], witness["right_output"]} == {("a",), ("b",)}
    assert isinstance(checks.evaluate(different, Unambiguous, Evaluation()), Refuted)
    dead = branching(different=True, dead=True)
    for property_ in (Functional, Unambiguous):
        assert isinstance(checks.evaluate(dead, property_, Evaluation()), Proven)
    with pytest.raises(ContractError):
        functional.evidence.verify(Evaluation().snapshot(different), Functional)


def test_terminal_choices_weights_cycles_and_structural_evidence_invalidation() -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, weight=2)
        b.add_final(q, weight=3)
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",)), weight=2)
        original = b.finish()
    checks = Checkers()
    install_output_checkers(checks)
    assert isinstance(checks.evaluate(original, Functional, Evaluation()), Proven)
    ambiguous = checks.evaluate(original, Unambiguous, Evaluation())
    assert isinstance(ambiguous, Refuted)
    assert cast(WordWitness, ambiguous.counterexample).input == ()
    merged = coalesce(original.ir, checkers=checks)
    completed = Evaluation().snapshot(merged)
    preserved = checks.known(completed, Functional)
    assert isinstance(preserved, Proven)
    assert DefinitionKey("naughtynodes.weighted-output", "coalesce") in preserved.evidence.assumptions
    assert checks.known(completed, Unambiguous) is None
    proof = checks.evaluate(merged, Unambiguous, Evaluation())
    assert isinstance(proof, Proven)
    with pytest.raises(ContractError):
        proof.evidence.verify(Evaluation().snapshot(original), Unambiguous)
    wrapped = WeightedTransducer(domain, domain, merged)
    assert wrapped.transduce(("a", "a")) == original.transduce(("a", "a")) == {FreeMonoid(domain).word(("a", "a")): 20}


def test_extension_min_plus_uses_the_same_analysis_and_unsupported_shapes_are_unknown() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    relation = CostRelation(
        domain.type,
        domain.type,
        0,
        ((CostArc(0, 1, (0,), Cost(0)), CostArc(0, 1, (1,), Cost(None))), ()),
        ((), (((), Cost(0)),)),
    )
    source = MachineIR.from_relation(relation)
    checks = Checkers()
    install_cost(checks)
    for property_ in (Functional, Unambiguous):
        assert isinstance(checks.evaluate(source, property_, Evaluation()), Proven)
    # Use a fresh snapshot to exercise incomplete analysis rather than a retained proof.
    other = MachineIR.from_relation(replace(relation, initial=0))
    assert isinstance(checks.evaluate(other, Functional, Evaluation(ResourceBudget(max_states=0))), Unknown)
    assert isinstance(checks.evaluate(other, Functional, Evaluation()), Proven)
    epsilon = MachineIR.from_relation(replace(relation, rows=((CostArc(None, 1, (), Cost(0)),), ())))
    assert isinstance(checks.evaluate(epsilon, Functional, Evaluation()), Unknown)
    terminal = MachineIR.from_relation(replace(relation, finals=((), (((0,), Cost(0)),))))
    assert isinstance(checks.evaluate(terminal, Functional, Evaluation()), Proven)


def test_output_property_is_checked_before_a_transformation_runs() -> None:
    checks = Checkers()
    install_output_checkers(checks)
    contract = OptimizationContract(
        DefinitionKey("tests.outputs", "functional-consumer"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({WEIGHTED_WORDS}), requires=frozenset({Functional.definition})),
    )
    ran: list[bool] = []

    def run(snapshot: Snapshot[MachineBody], _evaluation: Evaluation) -> Snapshot[MachineBody]:
        ran.append(True)
        return snapshot

    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, run, (Functional,)), trusted=True)
    for source, accepted in ((branching(different=True), False), (branching(different=False), True)):
        plan = passes.plan(
            source.ir,
            contract.definition,
            lambda s: validate_snapshot(s, source.context, source.ir.schema),
            checkers=checks,
        )
        if accepted:
            Evaluation().resolve(plan)
            assert ran == [True]
        else:
            with pytest.raises(PreconditionError):
                Evaluation().resolve(plan)
            assert not ran and not plan.cached


def test_paired_runs_keep_divergence_after_reconvergence() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    checks = Checkers()
    install_output_checkers(checks)
    for divergent in (False, True):
        with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
            start, middle, end = b.state(), b.state(), b.state()
            b.set_initial(start)
            b.set_final(end)
            for output in ("a", "b" if divergent else "a"):
                b.transition(source=start, target=middle, input=b.symbol("a"), output=b.word((output,)))
            b.transition(source=middle, target=end, input=b.symbol("b"), output=b.word(("a",)))
            source = b.finish()
        result = checks.evaluate(source, Functional, Evaluation())
        assert isinstance(result, Refuted if divergent else Proven)
        ambiguous = checks.evaluate(source, Unambiguous, Evaluation())
        assert isinstance(ambiguous, Refuted)
        witness = cast(WordWitness, ambiguous.counterexample).decode(Evaluation())
        assert witness["input"] == ("a", "b")
        assert witness["left_path"] != witness["right_path"]
