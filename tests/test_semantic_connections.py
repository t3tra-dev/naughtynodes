from dataclasses import replace
from itertools import product

import pytest
from nn_demo.config import double_rule
from tests.test_config_extension import machine
from tests.test_weighted_config_composition import cycle

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.analysis import install_checkers as install_encoded
from naughtynodes.encoded.lowering.from_weighted_output import lower, lower_view
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.cost import Workload
from naughtynodes.foundation.diagnostics import PreconditionError, ResourceLimit
from naughtynodes.machine.config import ConfigField
from naughtynodes.machine.config_analysis import FINITE_REACHABLE, ConfigTrust, install
from naughtynodes.machine.unfold import unfold
from naughtynodes.machine.weighted_output import install_output_checkers
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer, RegisterMachine, WeightedTransducer
from naughtynodes.properties import Checkers, Functional, Proven, Refuted, Unambiguous, check
from naughtynodes.standard import weighted_transduction as execution
from naughtynodes.word_analysis import WordWitness


def test_failed_materialization_retains_a_query_candidate_and_accounts_for_the_trial() -> None:
    domain = FiniteSymbols[str](("a",))
    source = cycle(domain, 23).compose(cycle(domain, 29))
    query = execution().plan(source.ir, workload=Workload(queries=10_000))
    request = Evaluation(ResourceBudget(max_states=100))
    assert query.run((), request).entries == (((), 1),)
    cutoffs = [d for d in request.diagnostics if d.code == "preparation-cutoff"]
    assert cutoffs and any(int(dict(d.details)["states"]) > 0 for d in cutoffs)
    assert request.usage.states <= 100
    assert any(
        d.code == "selected-execution" and d.message.endswith("weighted-config-output") for d in request.diagnostics
    )
    # A failed trial does not cache a partially built table. A later request may complete it.
    again = Evaluation()
    assert query.run((), again).entries == (((), 1),)
    assert any(d.code == "selected-execution" and d.message.endswith("weighted-word-table") for d in again.diagnostics)


def test_nested_allowances_preserve_spent_work_and_release_only_the_limit() -> None:
    request = Evaluation(ResourceBudget(max_operations=100, max_bytes=100))
    with request.allowance(ResourceBudget(max_operations=20)):
        request.consume(operations=4)
        with pytest.raises(ResourceLimit):
            with request.allowance(ResourceBudget(max_operations=3)):
                request.consume(operations=2, bytes=10)
                request.consume(operations=2)
        assert request.remaining.max_operations == 14
    assert request.usage.operations == 6 and request.usage.bytes == 10
    assert request.remaining.max_operations == 94


def test_approved_normalization_supplies_shared_inference_and_finite_expansion() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = replace(double_rule(domain.context), abstract=None)
    source = machine(domain, rule)
    untrusted = Checkers()
    install(untrusted)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(unfold(source.ir, checkers=untrusted))
    checks = Checkers(cache_size=0)
    install(checks, trust=ConfigTrust(normalize=(rule,)))
    proof = checks.evaluate(source, FINITE_REACHABLE, Evaluation())
    assert isinstance(proof, Proven)
    assert any(a.namespace == "naughtynodes.config-trust.normalize" for a in proof.evidence.assumptions)
    finite = ExistentialAcceptor(domain, unfold(source.ir, checkers=checks))
    assert [finite.accepts(("a",) * n) for n in range(5)] == [False, False, True, False, False]


def test_non_enumerated_input_partitions_keep_finiteness_separate_from_enumeration() -> None:
    domain = IntegerSymbols()
    last = ConfigField("last", domain.type)
    with RegisterMachine.builder(input_domain=domain, fields=(last,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        value = b.input_value(at_end=0)
        guard = b.either(b.same_symbol(value, b.symbol_value(-5)), b.same_symbol(value, b.symbol_value(7)))
        b.transition(source=q, target=q, guard=guard, updates={"last": value})
        source = b.finish(accept=b.boolean(True))
    assert isinstance(check(source, FINITE_REACHABLE), Proven)
    assert domain.context.domain_size(domain.type) is None
    for word in product((-5, 0, 7, 2**100), repeat=2):
        assert source.accepts(word) == all(x in (-5, 7) for x in word)
    with RegisterMachine.builder(input_domain=domain, fields=("x",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")})
        constant = b.finish(accept=b.boolean(True))
    assert isinstance(check(constant, FINITE_REACHABLE), Proven)


def test_output_evidence_survives_composition_and_lowering_without_inferring_path_uniqueness() -> None:
    domain = FiniteSymbols[str](("a",))
    first, second = cycle(domain, 2), cycle(domain, 3)
    checks = Checkers()
    install_output_checkers(checks)
    install_encoded(checks)
    for source in (first, second):
        assert isinstance(checks.evaluate(source, Functional, Evaluation()), Proven)
    combined = first.compose(second)
    proof = checks.evaluate(combined, Functional, Evaluation())
    assert isinstance(proof, Proven) and len(proof.evidence.premises) == 2
    for target in (
        lower(combined.ir),
        lower_view(combined.ir),
        Compiler(checkers=checks).lower(combined, to=EncodedIR),
    ):
        result = checks.evaluate(target, Functional, Evaluation())
        assert isinstance(result, Proven) and result.evidence.premises
        fresh = Checkers()
        install_encoded(fresh)
        assert isinstance(fresh.evaluate(target, Functional, Evaluation()), Proven)
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("a",)))
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(()))
        sequential = b.finish()
    assert isinstance(check(sequential, Functional), Proven)
    assert isinstance(check(sequential, Unambiguous), Proven)


@pytest.mark.parametrize("suffix", (("y",), (), ("x",)))
def test_variable_output_delays_compare_complete_words_and_return_semantic_witnesses(suffix: tuple[str, ...]) -> None:
    domain = FiniteSymbols[str](("a", "x", "y"))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        start, a, c = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(a)
        b.set_final(c, output=b.word(suffix))
        b.transition(source=start, target=a, input=b.symbol("a"), output=b.word(("x", "y")))
        b.transition(source=start, target=c, input=b.symbol("a"), output=b.word(("x",)))
        source = b.finish()
    outputs = source.transduce(("a",))
    for representation in (source, lower(source.ir)):
        result = check(representation, Functional)
        assert isinstance(result, Proven if len(outputs) == 1 else Refuted)
        assert isinstance(check(representation, Unambiguous), Refuted)
        if isinstance(result, Refuted):
            assert isinstance(result.counterexample, WordWitness)
            witness = result.counterexample.decode(Evaluation())
            assert witness["left_output"] != witness["right_output"]
    # The paired control graph distinguishes conflicting cyclic outputs without unrolling their delays.
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for output in ((), ("x",)):
            b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(output))
        cyclic = b.finish()
    assert isinstance(check(cyclic, Functional), Refuted)
    assert isinstance(check(cyclic, Unambiguous), Refuted)


def test_output_delay_can_change_sides_before_terminal_cancellation() -> None:
    domain = FiniteSymbols[str](("a", "b", "x", "y", "z"))
    for terminal in ("z", "x"):
        with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
            start, left, right, left_end, right_end = (b.state() for _ in range(5))
            b.set_initial(start)
            b.set_final(left_end, output=b.word((terminal,)))
            b.set_final(right_end)
            for source, target, label, output in (
                (start, left, "a", ("x", "y")),
                (start, right, "a", ("x",)),
                (left, left_end, "b", ()),
                (right, right_end, "b", ("y", "z")),
            ):
                b.transition(source=source, target=target, input=b.symbol(label), output=b.word(output))
            source = b.finish()
        observed = source.transduce(("a", "b"))
        for representation in (source.ir, lower(source.ir)):
            result = check(representation, Functional)
            assert isinstance(result, Proven if terminal == "z" else Refuted)
            assert isinstance(check(representation, Unambiguous), Refuted)
            if isinstance(result, Refuted):
                assert isinstance(result.counterexample, WordWitness)
                witness = result.counterexample.decode(Evaluation())
                assert witness["input"] == ("a", "b")
                assert {witness["left_output"], witness["right_output"]} == {word.symbols for word in observed}
