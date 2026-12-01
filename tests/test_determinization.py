"""Epsilon-NFA transformations and exact equivalence checked against independent language observations."""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from itertools import product
from random import Random
from typing import assert_type

import pytest

from naughtynodes import automata, compiler
from naughtynodes._native import AcceptorDraft, AcceptorStorage, Limits
from naughtynodes._native import determinize as native_determinize
from naughtynodes._native import equivalent as native_equivalent
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import (
    ContextMismatch,
    ContractError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, Ref, ResourceBudget
from naughtynodes.foundation.ir import Transaction
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.analysis import equivalent as machine_equivalent
from naughtynodes.machine.opt import determinize as machine_determinize
from naughtynodes.machine.opt import minimize as machine_minimize
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor
from naughtynodes.properties import Checkers, Deterministic, EpsilonFree, FiniteConfigurations, Proven, Refuted, check
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


def _storage(source: MachineIR) -> AcceptorStorage:
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation)
    assert isinstance(relation.storage, AcceptorStorage)
    return relation.storage


def _words(length: int) -> list[tuple[str, ...]]:
    return [word for size in range(length + 1) for word in product(("0", "1"), repeat=size)]


def _word[S: Hashable](alphabet: FiniteSymbols[S], word: tuple[S, ...]) -> ExistentialAcceptor[S]:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        state = b.state()
        b.set_initial(state)
        for symbol in word:
            target = b.state()
            b.transition(source=state, input=b.symbol(symbol), target=target)
            state = target
        b.set_final(state)
        return b.finish()


def _empty[S: Hashable](alphabet: FiniteSymbols[S]) -> ExistentialAcceptor[S]:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        b.set_initial(b.state())
        return b.finish()


def _suffix_bit(alphabet: FiniteSymbols[str], length: int, *, accept_empty: bool = False) -> ExistentialAcceptor[str]:
    """Track the nth symbol from the end; subset construction can generate 2**n states."""
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        states = [b.state() for _ in range(length + 1)]
        b.set_initial(states[0])
        b.set_final(states[-1])
        if accept_empty:
            b.set_final(states[0])
        for symbol in alphabet.symbols:
            b.transition(source=states[0], input=b.symbol(symbol), target=states[0])
            for i in range(1, length):
                b.transition(source=states[i], input=b.symbol(symbol), target=states[i + 1])
        b.transition(source=states[0], input=b.symbol("1"), target=states[1])
        return b.finish()


def test_expression_to_minimal_dfa_and_csr_is_deferred_and_stage_preserving(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.star(b.union(b.epsilon(), b.concat(b.symbol("0"), b.symbol("1")))))
    nfa = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    dfa = automata.determinize(nfa)
    minimal = automata.minimize(dfa)
    assert_type(dfa, ExistentialAcceptor[str])
    assert_type(minimal, ExistentialAcceptor[str])
    assert nfa.stage == dfa.stage == minimal.stage == STAGE
    assert nfa.ir.schema == dfa.ir.schema == minimal.ir.schema
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=0)).snapshot(minimal)
    assert isinstance(check(nfa, Deterministic), Refuted)
    proof = check(dfa, Deterministic)
    assert isinstance(proof, Proven)
    epsilon = check(dfa, EpsilonFree)
    assert isinstance(epsilon, Proven)
    finite = check(dfa, FiniteConfigurations)
    assert isinstance(finite, Proven)
    assert DFA[str].view(dfa, proofs=(proof.evidence, finite.evidence, epsilon.evidence)).accepts(("0", "1"))
    assert isinstance(automata.equivalent(nfa, automata.minimize(nfa)), automata.Equivalent)
    # Without a planner the stage-local operation still requires determinism.
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(machine_minimize(nfa.ir))
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(machine_minimize(dfa.ir, checkers=Checkers()))
    # Standard preparations can preserve an existing proof onto their output;
    # the supplied registry still receives no implicit checker registrations.
    checks = Checkers()
    request = Evaluation()
    prepared = automata.minimize(dfa, checkers=checks)
    assert prepared.accepts((), evaluation=request)
    assert not checks.can_evaluate(STAGE, Deterministic)
    assert isinstance(checks.evaluate(prepared, Deterministic, request), Proven)
    assert _storage(minimal.ir).state_count == 2
    with pytest.raises(ContractError, match="this snapshot"):
        DFA[str].view(minimal, proofs=(proof.evidence, finite.evidence, epsilon.evidence))
    assert isinstance(automata.equivalent(nfa, minimal), automata.Equivalent)
    assert isinstance(automata.equivalent(dfa, automata.determinize(dfa)), automata.Equivalent)
    encoded = compiler.lower(minimal, to=EncodedIR)
    for word in _words(6):
        expected = len(word) % 2 == 0 and all(word[i : i + 2] == ("0", "1") for i in range(0, len(word), 2))
        assert minimal.accepts(word) == nfa.accepts(word) == expected
        assert encoded_accepts(encoded, tuple(alphabet.index(symbol) for symbol in word)) == expected


def test_epsilon_cycles_duplicate_edges_and_unreachable_states(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        dead, start, via, final, left, right = [b.state() for _ in range(6)]
        b.set_initial(start)
        for state in (dead, final, right):
            b.set_final(state)
        for source, target in ((dead, dead), (start, via), (via, start), (via, final), (left, right), (right, left)):
            b.transition(source=source, input=None, target=target)
        for _ in range(2):
            b.transition(source=start, input=b.symbol("0"), target=left)
        b.transition(source=via, input=b.symbol("0"), target=right)
        for state in (final, left):
            b.transition(source=state, input=b.symbol("1"), target=state)
        nfa = b.finish()
    dfa = automata.determinize(nfa)
    storage = _storage(dfa.ir)
    assert storage.state_count == 3
    for state in range(storage.state_count):
        labels = [edge.input for edge in storage.transitions(state)]
        assert None not in labels and len(labels) == len(set(labels))
    assert isinstance(check(dfa, Deterministic), Proven)
    minimal = automata.minimize(dfa)
    assert _storage(minimal.ir).state_count == 2
    for word in _words(5):
        assert minimal.accepts(word) == (word == () or word == ("0",) + ("1",) * (len(word) - 1) or set(word) == {"1"})
    assert isinstance(automata.equivalent(nfa, minimal), automata.Equivalent)


def test_determinization_accepts_product_views_without_enumerating_the_cartesian_space(
    alphabet: FiniteSymbols[str],
) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        states = [b.state() for _ in range(200)]
        b.set_initial(states[137])
        b.set_final(states[137])
        b.transition(source=states[137], input=b.symbol("0"), target=states[137])
        source = b.finish()
    combined = automata.product(source, source)
    dfa = automata.determinize(combined)
    assert dfa.accepts(("0",) * 10, budget=ResourceBudget(max_states=210, max_transitions=10, max_operations=2000))
    assert _storage(dfa.ir).state_count == 1
    assert isinstance(automata.equivalent(combined, dfa), automata.Equivalent)


@pytest.mark.parametrize("accepts_empty", [False, True])
def test_empty_alphabet_and_empty_language_keep_a_single_initial_state(accepts_empty: bool) -> None:
    alphabet = FiniteSymbols[str]([])
    nfa = _word(alphabet, ()) if accepts_empty else _empty(alphabet)
    dfa = automata.determinize(nfa)
    minimal = automata.minimize(dfa)
    assert minimal.accepts(()) is accepts_empty
    assert _storage(dfa.ir).state_count == 1 and list(dfa.transitions(0)) == []
    assert _storage(minimal.ir).state_count == 1
    assert isinstance(automata.equivalent(nfa, minimal), automata.Equivalent)


def test_equivalence_distinguishes_epsilon_and_decodes_generic_symbols() -> None:
    alphabet = FiniteSymbols[tuple[str, int]]([("token", 2), ("token", 1)])
    empty = _empty(alphabet)
    for word in ((), (alphabet.symbols[1], alphabet.symbols[0])):
        source = _word(alphabet, word)
        result = automata.equivalent(source, empty)
        assert_type(result, automata.EquivalenceResult[tuple[str, int]])
        assert isinstance(result, automata.Inequivalent)
        decoded = result.counterexample.decode(Evaluation())
        assert_type(decoded, tuple[tuple[str, int], ...])
        assert decoded == word and result.left_accepts and not result.right_accepts
        reverse = automata.equivalent(empty, source)
        assert isinstance(reverse, automata.Inequivalent)
        assert reverse.counterexample.decode(Evaluation()) == word
        assert not reverse.left_accepts and reverse.right_accepts


def test_counterexample_is_shortest_with_domain_order_tie_breaking(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        root = b.union(b.concat(b.symbol("1"), b.symbol("0")), b.concat(b.symbol("0"), b.symbol("0")))
        nfa = ExistentialAcceptor(alphabet, compiler.lower(b.finish(root), to=MachineIR))
    empty = _empty(alphabet)
    result = automata.equivalent(nfa, empty)
    assert isinstance(result, automata.Inequivalent)
    decoded = result.counterexample.decode(Evaluation())
    assert decoded == ("0", "0")
    assert all(nfa.accepts(word) == empty.accepts(word) for word in _words(len(decoded) - 1))
    long_word = ("1",) * 128
    result = automata.equivalent(_word(alphabet, long_word), empty)
    assert isinstance(result, automata.Inequivalent) and result.counterexample.decode(Evaluation()) == long_word


def test_equivalence_treats_missing_transitions_as_a_rejecting_sink(alphabet: FiniteSymbols[str]) -> None:
    partial = _word(alphabet, ("0",))
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, final, dead = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.symbol("0"), target=final)
        b.transition(source=start, input=b.symbol("1"), target=dead)
        for state in (final, dead):
            for symbol in alphabet.symbols:
                b.transition(source=state, input=b.symbol(symbol), target=dead)
        complete = b.finish()
    assert isinstance(automata.equivalent(partial, complete), automata.Equivalent)
    assert isinstance(automata.equivalent(complete, partial), automata.Equivalent)


def test_counterexample_search_does_not_build_both_complete_dfas(alphabet: FiniteSymbols[str]) -> None:
    large = _suffix_bit(alphabet, 20, accept_empty=True)
    result = automata.equivalent(
        large, _empty(alphabet), budget=ResourceBudget(max_operations=500, max_states=30, max_transitions=50)
    )
    assert isinstance(result, automata.Inequivalent) and result.counterexample.decode(Evaluation()) == ()


@pytest.mark.parametrize("resource", ["operations", "states", "transitions"])
def test_subset_growth_is_bounded_and_failed_plans_can_be_retried(alphabet: FiniteSymbols[str], resource: str) -> None:
    source = _suffix_bit(alphabet, 5)
    original = Evaluation().snapshot(source)
    storage = _storage(source.ir)
    count = storage.transition_count
    assert count is not None
    budgets = {
        "operations": ResourceBudget(max_operations=12),
        "states": ResourceBudget(max_states=storage.state_count + 1),
        "transitions": ResourceBudget(max_transitions=count + 1),
    }
    dfa = automata.determinize(source)
    with pytest.raises(ResourceLimit, match=f"native {resource}"):
        Evaluation(budgets[resource]).snapshot(dfa)
    assert Evaluation().snapshot(source) is original
    assert _storage(dfa.ir).state_count == 32
    assert isinstance(check(dfa, Deterministic), Proven)
    with pytest.raises(ResourceLimit, match="states"):
        dfa.accepts((), budget=ResourceBudget(max_states=31))
    assert dfa.accepts(("1", "0", "0", "0", "0"))


def test_equivalence_unknown_is_not_treated_as_equivalent_or_cached(alphabet: FiniteSymbols[str]) -> None:
    nfa = _suffix_bit(alphabet, 5)
    dfa = automata.determinize(nfa)
    for budget in (ResourceBudget(max_operations=0), ResourceBudget(max_states=10), ResourceBudget(max_transitions=1)):
        result = automata.equivalent(nfa, dfa, budget=budget)
        assert isinstance(result, automata.EquivalenceUnknown) and "budget" in result.reason
    assert isinstance(automata.equivalent(nfa, dfa), automata.Equivalent)
    minimal = automata.minimize(dfa)
    result = automata.equivalent(dfa, minimal, budget=ResourceBudget(max_operations=2))
    assert isinstance(result, automata.EquivalenceUnknown) and "budget" in result.reason
    assert isinstance(automata.equivalent(nfa, minimal), automata.Equivalent)
    result = automata.equivalent(nfa, ExistentialAcceptor(alphabet, machine_minimize(nfa.ir)))
    assert isinstance(result, automata.EquivalenceUnknown) and "not proven" in result.reason


def test_sparse_large_domain_does_not_require_alphabet_enumeration() -> None:
    context = Context()
    domain = context.domain_type((1 << 32) - 1, str)
    draft = AcceptorDraft(context.native, domain.identity)
    start, final = draft.state(), draft.state()
    draft.set_initial(start)
    draft.set_final(final)
    label = (1 << 32) - 2
    draft.transition(start, draft.symbol(label), final)
    source = draft.finish()
    result = native_determinize(source, Limits(operations=200, states=10, transitions=10))
    assert result.storage.run((label,)).accepted
    draft = AcceptorDraft(context.native, domain.identity)
    draft.set_initial(draft.state())
    result = native_equivalent(source, draft.finish(), Limits(operations=200, states=10, transitions=10))
    assert result.counterexample == [label] and result.left_accepts and not result.right_accepts


def test_equivalence_rejects_mismatched_domains_and_contexts(acceptor: ExistentialAcceptor[str]) -> None:
    for context in (acceptor.context, Context()):
        other = _empty(FiniteSymbols(["0", "1"], context=context))
        with pytest.raises(ContextMismatch if context is not acceptor.context else ContractError):
            automata.equivalent(acceptor, other)
        with pytest.raises(ValueError, match="domains and contexts"):
            native_equivalent(_storage(acceptor.ir), _storage(other.ir))


def test_unsupported_relations_and_semantics_do_not_gain_finite_capabilities(alphabet: FiniteSymbols[str]) -> None:
    @dataclass(frozen=True)
    class OpaqueRelation:
        schema: MachineSchema

    schema = acceptor_schema(alphabet.type)
    body = MachineBody(schema, OpaqueRelation(schema))
    snapshot = Transaction[MachineBody](alphabet.context, STAGE, lambda _: None).commit(body)
    source = MachineIR(Ref.ready(alphabet.context, STAGE, snapshot, lambda _: None), schema)
    with pytest.raises(MissingImplementation, match="capabilities"):
        Evaluation().snapshot(machine_determinize(source))
    assert isinstance(machine_equivalent(source, source), automata.EquivalenceUnknown)
    schema = replace(schema, selection=DefinitionKey("tests", "universal-choice"))
    body = MachineBody(schema, OpaqueRelation(schema))
    snapshot = Transaction[MachineBody](alphabet.context, STAGE, lambda _: None).commit(body)
    source = MachineIR(Ref.ready(alphabet.context, STAGE, snapshot, lambda _: None), schema)
    with pytest.raises(MissingImplementation, match="capabilities"):
        Evaluation().snapshot(machine_determinize(source))
    # Acceptance is still the declared observation, but no finite construction
    # or exact comparison kernel implements this opaque selection semantics.
    assert isinstance(machine_equivalent(source, source), automata.EquivalenceUnknown)


def test_random_epsilon_nfas_against_an_independent_reference(alphabet: FiniteSymbols[str]) -> None:
    random = Random(873)
    word_machine = _word(alphabet, ("1", "0"))
    for _ in range(35):
        count = random.randrange(1, 5)
        initial = random.randrange(count)
        finals = {state for state in range(count) if random.randrange(2)}
        edges = [
            (source, symbol, target)
            for source in range(count)
            for target in range(count)
            for symbol in (None, "0", "1")
            if random.randrange(5) == 0
        ]
        with ExistentialAcceptor.builder(input_domain=alphabet) as b:
            states = [b.state() for _ in range(count)]
            b.set_initial(states[initial])
            for final in finals:
                b.set_final(states[final])
            for source, symbol, target in edges:
                b.transition(
                    source=states[source], input=None if symbol is None else b.symbol(symbol), target=states[target]
                )
            nfa = b.finish()

        def reference(word: tuple[str, ...]) -> bool:
            def close(states: set[int]) -> set[int]:
                pending = list(states)
                while pending:
                    state = pending.pop()
                    for source, symbol, target in edges:
                        if state == source and symbol is None and target not in states:
                            states.add(target)
                            pending.append(target)
                return states

            active = close({initial})
            for letter in word:
                active = close({target for source, symbol, target in edges if source in active and symbol == letter})
            return bool(active & finals)

        dfa = automata.determinize(nfa)
        minimal = automata.minimize(dfa)
        encoded = compiler.lower(minimal, to=EncodedIR)
        assert isinstance(check(dfa, Deterministic), Proven)
        assert isinstance(automata.equivalent(nfa, minimal), automata.Equivalent)
        for word in _words(5):
            expected = reference(word)
            assert nfa.accepts(word) == dfa.accepts(word) == minimal.accepts(word) == expected
            assert encoded_accepts(encoded, tuple(alphabet.index(symbol) for symbol in word)) == expected
        result = automata.equivalent(nfa, word_machine)
        if isinstance(result, automata.Inequivalent):
            decoded = result.counterexample.decode(Evaluation())
            assert result.left_accepts == reference(decoded)
            assert result.right_accepts == (decoded == ("1", "0"))
            assert result.left_accepts != result.right_accepts
        else:
            assert isinstance(result, automata.Equivalent)
            assert all(reference(word) == (word == ("1", "0")) for word in _words(5))
