"""Output semantics reach a native kernel without weakening finite-acceptor contracts."""

from itertools import product
from random import Random
from typing import assert_type

import pytest

from naughtynodes import compiler
from naughtynodes._native import AcceptorDraft, TransducerStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContextMismatch,
    ContractError,
    MissingImplementation,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.machine.operations import transduce
from naughtynodes.machine.opt import determinize
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.semantics.finite import Effect, Guard, Rule
from naughtynodes.semantics.words import Emission
from naughtynodes.targets.regexp import ECMAScriptRegex


def test_predicate_and_output_atoms_preserve_domains(alphabet: FiniteSymbols[str]) -> None:
    zero = FinitePredicate(alphabet.type, frozenset({0}))
    one = ~zero
    assert one.indices == frozenset({1})
    assert (zero & one).indices == frozenset()
    assert (zero | one).indices == frozenset({0, 1})
    monoid = FreeMonoid(alphabet)
    left, right = monoid.word(("0",)), monoid.word(("1",))
    assert monoid.empty() + left == left == left + monoid.empty()
    assert left + right == monoid.word(("0", "1"))
    assert (left + right) + left == left + (right + left)
    other = FiniteSymbols(["0", "1"], context=alphabet.context)
    with pytest.raises(ContractError, match="domains"):
        _ = zero | FinitePredicate(other.type, frozenset({0}))
    with pytest.raises(ContractError, match="monoids"):
        _ = left + FreeMonoid(other).empty()


def test_subsequential_native_kernel_emits_words_and_final_suffix(alphabet: FiniteSymbols[str]) -> None:
    outputs = FiniteSymbols(["A", "B", "!"], context=alphabet.context)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("!",)))
        b.transition(source=q, input=b.symbol("0"), output=b.word(("A", "B")), target=q)
        b.add(Rule(q, Guard(b.symbol("1")), Effect(q), Emission(b.word(()))))
        machine = b.finish()
    assert_type(machine, FunctionalWordTransducer[str, str])
    result = machine.transduce(("0", "1", "0"))
    assert_type(result, tuple[str, ...] | None)
    assert result == ("A", "B", "A", "B", "!")
    assert machine.transduce(()) == ("!",)
    assert compiler.lower(machine, to=type(machine.ir)) is machine.ir
    with pytest.raises(ContractError):
        ExistentialAcceptor(alphabet, machine.ir)
    with pytest.raises(ContractError, match="Boolean"):
        determinize(machine.ir)
    assert compiler.lower(machine, to=EncodedIR).schema == machine.ir.schema
    with pytest.raises((ContractError, MissingImplementation)):
        compiler.compile(machine, target=ECMAScriptRegex())


def test_empty_output_rejection_and_control_effects_are_distinct(alphabet: FiniteSymbols[str]) -> None:
    outputs = FiniteSymbols[int]([], context=alphabet.context)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as b:
        initial, final = b.state(), b.state()
        b.set_initial(initial)
        b.set_final(final)
        b.transition(source=initial, input=b.guard(("0", "1")), output=b.word(()), target=final)
        machine = b.finish()
    assert machine.transduce(()) is None
    assert machine.transduce(("0",)) == ()
    assert machine.transduce(("1",)) == ()
    assert machine.transduce(("0", "1")) is None


def test_functional_word_model_rejects_a_multivalued_weighted_observation() -> None:
    from tests.test_weighted_output import machine

    relation = machine()
    assert len(relation.transduce(("a",))) > 1
    with pytest.raises(ContractError, match="observation"):
        FunctionalWordTransducer(relation.input_domain, relation.output_domain, relation.ir)


def test_transducer_construction_checks_scope_domains_and_overlapping_guards(alphabet: FiniteSymbols[str]) -> None:
    outputs = FiniteSymbols([7, 8], context=alphabet.context)
    foreign_outputs = FiniteSymbols([7, 8], context=alphabet.context)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as b:
        with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as other:
            q, foreign = b.state(), other.state()
            b.set_initial(q)
            b.set_final(q)
            with pytest.raises(ConstructionError):
                b.transition(source=foreign, input=b.guard(()), output=b.word(()), target=q)
            with pytest.raises(ContractError, match="domains"):
                b.transition(source=q, input=b.symbol("0"), output=FreeMonoid(foreign_outputs).word((7,)), target=q)
            b.transition(source=q, input=b.symbol("0"), output=b.word((7,)), target=q)
            with pytest.raises(ContractError, match="disjoint"):
                b.transition(source=q, input=b.guard(("0", "1")), output=b.word((8,)), target=q)
            # The failed multi-symbol insertion did not insert the otherwise valid "1" edge.
            b.transition(source=q, input=b.symbol("1"), output=b.word((8,)), target=q)
            machine = b.finish()
            with pytest.raises(ConstructionError, match="closed"):
                b.state()
    assert machine.transduce(("0", "1")) == (7, 8)
    with pytest.raises(ContextMismatch):
        FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=FiniteSymbols([7], context=Context()))


def test_native_transducer_boundary_rejects_epsilon_and_nondeterministic_control(alphabet: FiniteSymbols[str]) -> None:
    outputs = FiniteSymbols([7], context=alphabet.context)
    for epsilon in (True, False):
        draft = AcceptorDraft(alphabet.context.native, alphabet.type.identity)
        q = draft.state()
        draft.set_initial(q)
        draft.set_final(q)
        draft.transition(q, None if epsilon else draft.symbol(0), q)
        if not epsilon:
            draft.transition(q, draft.symbol(0), q)
        graph = draft.finish()
        with pytest.raises(ValueError, match="real-time|disjoint"):
            TransducerStorage(graph, outputs.type.identity, [[0]] * (1 if epsilon else 2), [[]])


def test_native_output_growth_failure_keeps_budget_consumption(alphabet: FiniteSymbols[str]) -> None:
    outputs = FiniteSymbols([7], context=alphabet.context)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("0"), output=b.word((7,) * 100), target=q)
        machine = b.finish()
    evaluation = Evaluation(ResourceBudget(max_operations=7))
    with pytest.raises(ResourceLimit):
        transduce(machine.ir, (0,), evaluation)
    assert evaluation.usage.operations == 6  # Scheduling + capability + input validation + three native operations.
    assert evaluation.remaining.max_operations == 1
    with pytest.raises(ResourceLimit):
        transduce(machine.ir, (0,), evaluation)
    assert evaluation.remaining.max_operations == 0
    assert machine.transduce(("0",)) == (7,) * 100
    with pytest.raises(ResourceLimit):
        machine.transduce((), budget=ResourceBudget(max_states=0))


def test_native_output_and_composition_cache_allocations_are_budgeted() -> None:
    from tests.test_word_configs import finite_identity

    from naughtynodes._native import Limits, TransducerComposition
    from naughtynodes._native import ResourceLimit as NativeResourceLimit
    from naughtynodes.machine.repr import SUBSEQUENTIAL

    source = finite_identity(FiniteSymbols[str](("a",)))
    request = Evaluation()
    storage = SUBSEQUENTIAL.require(request.snapshot(source)).storage
    before = request.usage
    with request.allowance(ResourceBudget(max_bytes=0)):
        with pytest.raises(ResourceLimit, match="native bytes"):
            transduce(source.ir, (0,) * 100_000, request)
    assert request.usage.operations > before.operations + 100_000
    assert request.usage.bytes == before.bytes
    with request.allowance(ResourceBudget(max_bytes=8)):
        with pytest.raises(ResourceLimit, match="native bytes"):
            transduce(source.ir, (0,) * 10, request)
    assert request.usage.bytes == before.bytes + 8
    small = storage.run((0,) * 10)
    large = storage.run((0,) * 100)
    assert small.usage.bytes == 40 and large.usage.bytes == 400
    composed = TransducerComposition(storage, storage)
    # The initial key fits, but cache records and pending work also need space.
    with pytest.raises(NativeResourceLimit):
        composed.run((0,) * 10, Limits(None, None, None, 40))
    first = composed.run((0,) * 10)
    deeper = TransducerComposition(composed, composed).run((0,) * 10)
    assert deeper.output == first.output == [0] * 10
    assert deeper.usage.bytes > first.usage.bytes > small.usage.bytes


def test_random_subsequential_machines_match_a_python_reference(alphabet: FiniteSymbols[str]) -> None:
    rng = Random(8743)
    outputs = FiniteSymbols([11, 22], context=alphabet.context)
    for _ in range(25):
        count = rng.randint(1, 4)
        transitions: dict[tuple[int, str], tuple[int, tuple[int, ...]]] = {}
        finals: dict[int, tuple[int, ...]] = {}
        initial = rng.randrange(count)
        with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=outputs) as b:
            states = [b.state() for _ in range(count)]
            b.set_initial(states[initial])
            for i, state in enumerate(states):
                if rng.choice((False, True)):
                    finals[i] = (11,) * rng.randrange(3)
                    b.set_final(state, output=b.word(finals[i]))
                for symbol in alphabet.symbols:
                    if rng.randrange(4) == 0:
                        continue
                    target = rng.randrange(count)
                    word = tuple(rng.choice(outputs.symbols) for _ in range(rng.randrange(3)))
                    transitions[i, symbol] = target, word
                    b.transition(source=state, input=b.symbol(symbol), output=b.word(word), target=states[target])
            machine = b.finish()
        for length in range(5):
            for word in product(alphabet.symbols, repeat=length):
                state, output = initial, ()
                expected: tuple[int, ...] | None = None
                for symbol in word:
                    edge = transitions.get((state, symbol))
                    if edge is None:
                        break
                    state, suffix = edge
                    output += suffix
                else:
                    if state in finals:
                        expected = output + finals[state]
                assert machine.transduce(word) == expected
