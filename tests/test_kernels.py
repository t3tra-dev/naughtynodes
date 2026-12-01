"""Finite kernels preserve languages while keeping partial expansion and evidence contracts."""

from dataclasses import replace
from itertools import product
from random import Random
from typing import cast

import pytest

from naughtynodes import automata, compiler
from naughtynodes._native import AcceptorStorage, AcceptorTable, ProductAcceptor
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.acceptor import FINITE_STORAGE, FINITE_TABLE
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.machine.operations import materialize
from naughtynodes.machine.opt import minimize as machine_minimize
from naughtynodes.machine.repr import FiniteRelation, MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor
from naughtynodes.properties import Deterministic, FiniteConfigurations, Proven, Refuted, Unknown, check


def _words(length: int) -> list[tuple[str, ...]]:
    return [word for size in range(length + 1) for word in product(("0", "1"), repeat=size)]


def test_product_expands_only_demanded_pairs_and_cached_views_recheck_budgets(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        states = [b.state() for _ in range(200)]
        b.set_initial(states[0])
        b.set_final(states[0])
        b.transition(source=states[0], input=b.symbol("0"), target=states[0])
        source = b.finish()
    result = automata.product(source, source)
    body = Evaluation(ResourceBudget(max_states=200)).snapshot(result).body
    assert isinstance(body.relation, FiniteRelation)
    view = body.relation.storage
    assert view.is_view and view.cardinality == 40000 and view.transition_count is None
    residents = view.residents()
    assert len(residents) == 2  # One view plus its shared input storage.
    assert sum(r.states for r in residents) == 200
    budget = ResourceBudget(max_states=201, max_transitions=2, max_operations=1000)
    assert [(t.source, t.input, t.target) for t in result.transitions(0, budget=budget)] == [(0, 0, 0)]
    assert result.accepts(("0",) * 20, budget=budget)
    with pytest.raises(ResourceLimit, match="states"):
        list(result.transitions(0, budget=ResourceBudget(max_states=200)))
    assert result.accepts((), budget=budget)
    storage = materialize(result.ir, Evaluation(ResourceBudget(max_states=202, max_transitions=3)))
    assert storage.state_count == 1 and storage.transition_count == 1
    assert view.transition_count is None  # No partial graph was installed in the snapshot.


def test_epsilon_product_is_language_intersection_and_composes(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        left = b.finish(b.concat(b.union(b.epsilon(), b.symbol("0")), b.star(b.symbol("1"))))
    with LanguageBuilder(input_domain=alphabet) as b:
        right = b.finish(b.concat(b.star(b.symbol("0")), b.union(b.epsilon(), b.symbol("1"))))
    lhs = ExistentialAcceptor(alphabet, compiler.lower(left, to=MachineIR))
    rhs = ExistentialAcceptor(alphabet, compiler.lower(right, to=MachineIR))
    intersection = automata.product(lhs, rhs)
    nested = automata.product(lhs, automata.product(rhs, lhs))
    expected = {(), ("0",), ("1",), ("0", "1")}
    for word in _words(4):
        assert intersection.accepts(word) == nested.accepts(word) == (word in expected)
    encoded = compiler.lower(nested, to=EncodedIR)
    for word in _words(3):
        assert encoded_accepts(encoded, tuple(alphabet.index(symbol) for symbol in word)) == (word in expected)


def test_product_uses_sparse_configuration_keys_and_shared_dags(
    acceptor: ExistentialAcceptor[str], alphabet: FiniteSymbols[str]
) -> None:
    shared = acceptor
    for _ in range(50):
        shared = automata.product(shared, shared)
    assert shared.accepts((), budget=ResourceBudget(max_operations=1000, max_states=51, max_transitions=102))
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        states = [b.state() for _ in range(200)]
        b.set_initial(states[0])
        large = b.finish()
    for _ in range(4):
        large = automata.product(large, large)
    relation = Evaluation().snapshot(large).body.relation
    assert isinstance(relation, FiniteRelation) and relation.storage.cardinality is None
    assert not large.accepts((), budget=ResourceBudget(max_operations=1000))


def test_native_product_enforces_domain_and_context(acceptor: ExistentialAcceptor[str]) -> None:
    relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(relation, FiniteRelation)
    for context in (acceptor.context, Context()):
        domain = FiniteSymbols(["0"], context=context)
        with ExistentialAcceptor.builder(input_domain=domain) as b:
            b.set_initial(b.state())
            other = b.finish()
        other_relation = Evaluation().snapshot(other).body.relation
        assert isinstance(other_relation, FiniteRelation)
        with pytest.raises(ValueError, match="domains and contexts"):
            ProductAcceptor(relation.storage, other_relation.storage)


def test_product_state_keys_remain_stable_across_requests(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        yes, start = b.state(), b.state()
        b.set_initial(start)
        b.set_final(yes)
        b.transition(source=start, input=b.symbol("0"), target=yes)
        left = b.finish()
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        _, yes, start = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(yes)
        b.transition(source=start, input=b.symbol("0"), target=yes)
        right = b.finish()
    combined = automata.product(left, right)
    relation = Evaluation().snapshot(combined).body.relation
    assert isinstance(relation, FiniteRelation) and relation.storage.initial == 0
    with pytest.raises(ResourceLimit):
        list(combined.transitions(0, budget=ResourceBudget(max_transitions=2)))
    for _ in range(2):
        assert [(t.source, t.target) for t in combined.transitions(0)] == [(0, 1)]
        assert relation.storage.accepting(1).accepted
    assert combined.accepts(("0",)) and not combined.accepts(())
    minimized = automata.minimize(combined)
    assert isinstance(check(combined, Deterministic), Proven)
    assert [minimized.accepts(word) for word in _words(3)] == [word == ("0",) for word in _words(3)]


def test_minimization_removes_unreachable_states_and_equivalent_dead_states(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, yes0, yes1, dead, unreachable = (b.state() for _ in range(5))
        b.set_initial(start)
        b.set_final(yes0)
        b.set_final(yes1)
        b.set_final(unreachable)
        b.transition(source=start, input=b.symbol("0"), target=yes0)
        b.transition(source=start, input=b.symbol("1"), target=yes1)
        b.transition(source=yes0, input=b.symbol("0"), target=dead)
        b.transition(source=dead, input=b.symbol("0"), target=dead)
        source = b.finish()
    minimized = automata.minimize(source)
    relation = Evaluation().snapshot(minimized).body.relation
    assert isinstance(relation, FiniteRelation)
    assert relation.storage.cardinality == 2
    assert relation.storage.transition_count == 2
    for word in _words(4):
        assert minimized.accepts(word) == source.accepts(word) == (len(word) == 1)
    assert isinstance(check(minimized, Deterministic), Proven)
    proof = check(source, Deterministic)
    assert isinstance(proof, Proven)
    finite = check(source, FiniteConfigurations)
    assert isinstance(finite, Proven)
    with pytest.raises(ContractError, match="this snapshot"):
        DFA[str].view(minimized, proofs=(proof.evidence, finite.evidence))


def test_determinism_checks_unreachable_states_but_allows_identical_edges(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for _ in range(2):
            b.transition(source=q, input=b.symbol("0"), target=q)
        repeated = b.finish()
    assert isinstance(check(repeated, Deterministic), Proven)
    minimized = automata.minimize(repeated)
    assert len(list(minimized.transitions(0))) == 1
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, unreachable = b.state(), b.state()
        b.set_initial(start)
        b.transition(source=unreachable, input=None, target=unreachable)
        epsilon = b.finish()
    result = check(epsilon, Deterministic)
    assert isinstance(result, Refuted) and result.counterexample == 1
    with pytest.raises(PreconditionError, match="not proven"):
        Evaluation().snapshot(machine_minimize(epsilon.ir))
    assert not automata.minimize(epsilon).accepts(())
    assert isinstance(check(epsilon, Deterministic), Refuted)
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, other = b.state(), b.state()
        b.set_initial(start)
        b.transition(source=start, input=b.symbol("0"), target=start)
        b.transition(source=start, input=b.symbol("0"), target=other)
        ambiguous = b.finish()
    assert isinstance(check(ambiguous, Deterministic), Refuted)
    # Snapshot, scheduling and request-local proof indexing remain charged;
    # reusing the cached proof requires no kernel work.
    assert isinstance(check(repeated, Deterministic, budget=ResourceBudget(max_operations=6)), Proven)
    assert isinstance(check(repeated, Deterministic, budget=ResourceBudget(max_states=0)), Unknown)


def test_partial_dfa_minimization_against_random_languages_and_distinguishing_suffixes(
    alphabet: FiniteSymbols[str],
) -> None:
    random = Random(179)
    for _ in range(30):
        count = random.randrange(1, 6)
        initial = random.randrange(count)
        finals = {state for state in range(count) if random.choice((True, False))}
        rows: dict[tuple[int, str], int] = {}
        with ExistentialAcceptor.builder(input_domain=alphabet) as b:
            states = [b.state() for _ in range(count)]
            b.set_initial(states[initial])
            for state in finals:
                b.set_final(states[state])
            for state in range(count):
                for symbol in alphabet.symbols:
                    if random.randrange(3):
                        target = random.randrange(count)
                        rows[state, symbol] = target
                        b.transition(source=states[state], input=b.symbol(symbol), target=states[target])
            source = b.finish()

        def reference(word: tuple[str, ...]) -> bool:
            state = initial
            for symbol in word:
                target = rows.get((state, symbol))
                if target is None:
                    return False
                state = target
            return state in finals

        minimized = automata.minimize(source)
        relation = Evaluation().snapshot(minimized).body.relation
        assert isinstance(relation, FiniteRelation)
        storage = relation.storage
        assert isinstance(storage, AcceptorStorage)
        compact = {
            (state, edge.input): edge.target
            for state in range(storage.state_count)
            for edge in storage.transitions(state)
        }

        def residual(state: int, word: tuple[str, ...]) -> bool:
            for symbol in word:
                target = compact.get((state, alphabet.index(symbol)))
                if target is None:
                    return False
                state = target
            return storage.accepting(state).accepted

        words = _words(count)
        for word in words:
            assert minimized.accepts(word) == reference(word)
        signatures = {tuple(residual(state, word) for word in words) for state in range(storage.state_count)}
        assert len(signatures) == storage.state_count
        if storage.state_count > 1:
            assert tuple(False for _ in words) not in signatures


def test_minimization_handles_empty_domain_and_empty_language() -> None:
    for accepted in (False, True):
        alphabet = FiniteSymbols[str]([])
        with ExistentialAcceptor.builder(input_domain=alphabet) as b:
            q = b.state()
            b.set_initial(q)
            if accepted:
                b.set_final(q)
            machine = b.finish()
        result = automata.minimize(machine)
        assert result.accepts(()) is accepted
        assert list(result.transitions(0)) == []


def test_csr_layout_and_execution_preserve_epsilon_and_nondeterminism(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.star(b.union(b.epsilon(), b.concat(b.symbol("0"), b.symbol("1")))))
    machine = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    encoded = compiler.lower(machine, to=EncodedIR)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=0)).snapshot(encoded)
    body = Evaluation().snapshot(encoded).body
    table = body.data
    assert isinstance(table, AcceptorTable)
    assert body.layout == FINITE_TABLE
    assert len(table.offsets) == table.state_count + 1
    assert table.offsets[0] == 0 and table.offsets[-1] == table.transition_count
    assert table.offsets == sorted(table.offsets)
    assert len(table.inputs) == len(table.targets) == table.transition_count
    copied = table.targets
    copied[0] = 999999
    assert table.targets[0] != 999999
    for word in _words(4):
        assert encoded_accepts(encoded, tuple(alphabet.index(symbol) for symbol in word)) == machine.accepts(word)
    with pytest.raises(ResourceLimit, match="states"):
        encoded_accepts(encoded, (), budget=ResourceBudget(max_states=table.state_count - 1))
    with pytest.raises(ResourceLimit, match="operations"):
        encoded_accepts(encoded, (), budget=ResourceBudget(max_operations=0))
    assert encoded_accepts(encoded, (), budget=ResourceBudget(max_states=table.state_count))
    with pytest.raises(ContractError, match="representation type"):
        EncodedBody(
            FINITE_STORAGE.publish((encoded.schema, None), cast(AcceptorTable, b"not a CSR table"), trusted_native=True)
        )
    foreign = FiniteSymbols(["0", "1"], context=alphabet.context)
    with pytest.raises(ContractError, match="input domain"):
        EncodedBody(
            FINITE_STORAGE.publish((replace(encoded.schema, input=foreign.type), None), table, trusted_native=True)
        )
