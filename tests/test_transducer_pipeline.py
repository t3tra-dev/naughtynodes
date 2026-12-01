"""Subsequential composition, independent CSR layout, and exact output equivalence."""

from itertools import product
from random import Random
from typing import cast

import pytest

from naughtynodes import automata, compiler
from naughtynodes._native import AcceptorTable, TransducerTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import transduce as encoded_transduce
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.operations import materialize_transducer
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import FunctionalWordTransducer


def words(length: int) -> list[tuple[int, ...]]:
    return [word for n in range(length + 1) for word in product((0, 1), repeat=n)]


def random_machine(rng: Random, domain: FiniteSymbols[int]) -> FunctionalWordTransducer[int, int]:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        states = [b.state() for _ in range(rng.randrange(1, 5))]
        b.set_initial(states[0])
        for state in states:
            if rng.randrange(2):
                b.set_final(state, output=b.word(tuple(rng.randrange(2) for _ in range(rng.randrange(3)))))
            for symbol in (0, 1):
                if rng.randrange(3):
                    b.transition(
                        source=state,
                        input=b.symbol(symbol),
                        target=rng.choice(states),
                        output=b.word(tuple(rng.randrange(2) for _ in range(rng.randrange(3)))),
                    )
        return b.finish()


def test_composition_and_csr_match_sequential_execution() -> None:
    domain = FiniteSymbols([0, 1])
    rng = Random(9023)
    for _ in range(25):
        left, right = random_machine(rng, domain), random_machine(rng, domain)
        composed = automata.compose(left, right)
        assert composed.ir.reference.dependencies
        encoded = compiler.lower(composed, to=EncodedIR)
        for word in words(4):
            middle = left.transduce(word)
            expected = None if middle is None else right.transduce(middle)
            assert composed.transduce(word) == expected
            assert encoded_transduce(encoded, word) == expected
        table = Evaluation().snapshot(encoded).body.data
        assert isinstance(table, TransducerTable)
        assert len(table.offsets) == table.state_count + 1
        assert len(table.emission_offsets) == table.transition_count + 1
        assert len(table.final_offsets) == table.state_count + 1
        materialized = materialize_transducer(composed.ir, Evaluation())
        copy = FunctionalWordTransducer(domain, domain, MachineIR.from_relation(materialized))
        assert isinstance(automata.equivalent(composed, copy), automata.Equivalent)


def constant(
    domain: FiniteSymbols[int], prefix: tuple[int, ...], suffix: tuple[int, ...]
) -> FunctionalWordTransducer[int, int]:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end, output=b.word(suffix))
        b.transition(source=start, input=b.symbol(0), target=end, output=b.word(prefix))
        return b.finish()


def test_equivalence_accounts_for_output_delays_and_final_suffixes() -> None:
    domain = FiniteSymbols([0, 1])
    early = constant(domain, (0, 1), ())
    late = constant(domain, (), (0, 1))
    assert isinstance(automata.equivalent(early, late), automata.Equivalent)
    wrong = constant(domain, (0,), (0,))
    result = automata.equivalent(early, wrong)
    assert isinstance(result, automata.OutputInequivalent)
    decoded = result.decode(Evaluation())
    assert decoded.counterexample == (0,)
    assert decoded.left_output == (0, 1) and decoded.right_output == (0, 0)
    assert isinstance(
        automata.equivalent(early, late, budget=ResourceBudget(max_operations=0)), automata.EquivalenceUnknown
    )


def test_equivalence_cycles_dead_outputs_and_rejection() -> None:
    domain = FiniteSymbols([0, 1])

    def loop(output: tuple[int, ...], final: bool) -> FunctionalWordTransducer[int, int]:
        with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
            q = b.state()
            b.set_initial(q)
            if final:
                b.set_final(q)
            b.transition(source=q, input=b.symbol(0), target=q, output=b.word(output))
            return b.finish()

    assert isinstance(automata.equivalent(loop((0,), False), loop((1,), False)), automata.Equivalent)
    for left, right in ((loop((0,), True), loop((), True)), (loop((), True), loop((), False))):
        result = automata.equivalent(left, right)
        assert isinstance(result, automata.OutputInequivalent)
        decoded = result.decode(Evaluation())
        assert left.transduce(decoded.counterexample) == decoded.left_output
        assert right.transduce(decoded.counterexample) == decoded.right_output
        assert decoded.left_output != decoded.right_output


def test_random_equivalence_witnesses_and_reflexivity() -> None:
    domain = FiniteSymbols([0, 1])
    rng = Random(3177)
    for _ in range(80):
        left, right = random_machine(rng, domain), random_machine(rng, domain)
        result = automata.equivalent(left, right)
        assert isinstance(automata.equivalent(left, left), automata.Equivalent)
        if isinstance(result, automata.OutputInequivalent):
            decoded = result.decode(Evaluation())
            assert left.transduce(decoded.counterexample) == decoded.left_output
            assert right.transduce(decoded.counterexample) == decoded.right_output
        else:
            assert isinstance(result, automata.Equivalent)
            assert all(left.transduce(word) == right.transduce(word) for word in words(5))


def test_composition_domain_contract_and_deep_execution() -> None:
    domain = FiniteSymbols([0, 1])
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for symbol in (0, 1):
            b.transition(source=q, input=b.symbol(symbol), target=q, output=b.word((symbol,)))
        identity = b.finish()
    combined = identity
    for _ in range(1000):
        combined = automata.compose(combined, identity)
    assert combined.transduce((0, 1)) == (0, 1)
    assert encoded_transduce(compiler.lower(combined, to=EncodedIR), (1, 0)) == (1, 0)
    other_domain = FiniteSymbols([0, 1], context=domain.context)
    other = constant(other_domain, (), ())
    with pytest.raises(ContractError, match="intermediate"):
        automata.compose(identity, other)
    with pytest.raises(ResourceLimit):
        combined.transduce((0,), budget=ResourceBudget(max_operations=5))
    assert combined.transduce((0,)) == (0,)


def test_shared_composition_dag_does_not_expand_as_a_tree() -> None:
    domain = FiniteSymbols([0, 1])
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol(0), target=q, output=b.word((0,)))
        source = b.finish()
    for _ in range(70):
        source = automata.compose(source, source)
    assert source.transduce((0,), budget=ResourceBudget(max_operations=2000)) == (0,)
    assert encoded_transduce(compiler.lower(source, to=EncodedIR), (0,)) == (0,)


def test_composition_materialization_failure_charges_usage_and_retries() -> None:
    domain = FiniteSymbols([0, 1])
    left, right = constant(domain, (0,), ()), constant(domain, (1,), ())
    composed = automata.compose(left, right)
    evaluation = Evaluation(ResourceBudget(max_states=5))  # Four resident states and one temporary pair.
    with pytest.raises(ResourceLimit, match="states"):
        materialize_transducer(composed.ir, evaluation)
    assert evaluation.usage.states == 5
    used = evaluation.usage.operations
    with pytest.raises(ResourceLimit):
        materialize_transducer(composed.ir, evaluation)
    assert evaluation.usage.states == 5 and evaluation.usage.operations >= used
    assert materialize_transducer(composed.ir, Evaluation()).storage.run([0]).output == [1]
    encoded = compiler.lower(composed, to=EncodedIR)
    with pytest.raises(ResourceLimit):
        encoded_transduce(encoded, (0,), budget=ResourceBudget(max_transitions=2))
    assert encoded.reference.dependencies
    assert encoded_transduce(encoded, (0,)) == (1,)
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, TransducerTable)
    exported = table.emissions
    exported.clear()
    assert encoded_transduce(encoded, (0,)) == (1,)


def test_output_layout_and_nonfinite_guard_do_not_enter_boolean_paths() -> None:
    from dataclasses import dataclass

    from naughtynodes.encoded.acceptor import FINITE_STORAGE
    from naughtynodes.encoded.operations import accepts as encoded_accepts
    from naughtynodes.encoded.repr import EncodedBody
    from naughtynodes.foundation import Type
    from naughtynodes.foundation.diagnostics import MissingImplementation
    from naughtynodes.semantics.acceptance import acceptor_schema
    from naughtynodes.semantics.finite import Effect, Guard, Rule
    from naughtynodes.semantics.words import Emission

    @dataclass(frozen=True)
    class OpaquePredicate:
        domain: Type[int]

    domain = FiniteSymbols([0, 1])
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        with pytest.raises(ContractError, match="finite-set guards"):
            b.add(Rule(q, Guard(OpaquePredicate(domain.type)), Effect(q), Emission(b.word(()))))
    encoded = compiler.lower(constant(domain, (1,), ()), to=EncodedIR)
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, TransducerTable)
    with pytest.raises(MissingImplementation):
        encoded_accepts(encoded, (0,))
    with pytest.raises(ContractError):
        EncodedBody(
            FINITE_STORAGE.publish(
                (acceptor_schema(domain.type), None), cast(AcceptorTable, table), trusted_native=True
            )
        )


def test_invalid_transducer_words_keep_usage_in_both_stages() -> None:
    from naughtynodes.encoded.operations import transduction_kernels as encoded_kernels
    from naughtynodes.machine.operations import transduction_kernels as machine_kernels

    domain = FiniteSymbols([0, 1])
    source = constant(domain, (0,), ())
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="outside") as error:
        machine_kernels().run(source.ir, (0,) * 100 + (2,), evaluation)
    assert evaluation.usage.operations >= 102
    assert error.value.diagnostic.code == "input-domain"
    encoded = compiler.lower(source, to=EncodedIR)
    evaluation = Evaluation()
    evaluation.snapshot(encoded)
    before = evaluation.usage.operations
    with pytest.raises(ContractError, match="outside") as error:
        encoded_kernels().run(encoded, (0,) * 100 + (2,), evaluation)
    assert evaluation.usage.operations >= before + 101
    assert error.value.diagnostic.code == "input-domain"


def test_encoded_transduction_selects_registered_alternatives() -> None:
    from naughtynodes.algorithms import Kernel
    from naughtynodes.encoded.operations import transduction_kernels
    from naughtynodes.encoded.repr import EncodedBody
    from naughtynodes.foundation import DefinitionKey, Snapshot
    from naughtynodes.foundation.native import charge, limits, native_errors

    domain = FiniteSymbols([0, 1])
    source = compiler.lower(constant(domain, (1,), (0,)), to=EncodedIR)
    kernels = transduction_kernels()
    called: list[bool] = []

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        called.append(True)
        data = snapshot.body.data
        assert isinstance(data, TransducerTable)
        with native_errors(evaluation):
            result = data.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return None if result.output is None else tuple(result.output)

    kernels.register(Kernel(DefinitionKey("tests", "alternate-transducer"), lambda _: True, run, priority=10))
    assert encoded_transduce(source, (0,), kernels=kernels) == (1, 0)
    assert called == [True]
