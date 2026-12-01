from itertools import product

import pytest
from nn_demo.symbolic import END_INT, MIN_INT, SymbolicBuilder, checkers

from naughtynodes import automata
from naughtynodes._native import determinize as native_determinize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.labels import FINITE_BUILDER, FINITE_ENUMERATION, finite_enumeration, install_determinizer
from naughtynodes.machine.opt import DETERMINIZE, determinize, finite_kernels
from naughtynodes.models import CounterMachine, ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven, Refuted, check


def test_symbolic_determinization_preserves_overlapping_infinite_alphabet_guards() -> None:
    with SymbolicBuilder(Context()) as b:
        start, left, right, unreachable = (b.state() for _ in range(4))
        b.set_initial(start)
        b.set_final(left)
        b.set_final(right)
        b.transition(source=start, input=b.guard(MIN_INT, 20), target=left)
        b.transition(source=start, input=b.guard(10, END_INT), target=right)
        b.transition(source=left, input=b.guard(0, 5), target=left)
        b.transition(source=right, input=b.guard(3, 7), target=right)
        b.transition(source=unreachable, input=b.guard(0, 5), target=left)
        b.transition(source=unreachable, input=b.guard(0, 5), target=right)
        source = b.finish()
    registry = checkers(trusted=True)
    assert isinstance(check(source, Deterministic, checkers=registry), Refuted)
    dfa = automata.determinize(source)
    assert not dfa.ir.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=5)).snapshot(dfa)
    assert isinstance(check(dfa, Deterministic, checkers=registry), Proven)
    for size in range(4):
        for word in product((MIN_INT, 0, 3, 5, 10, 19, 20, END_INT - 1), repeat=size):
            assert source.accepts(word) == dfa.accepts(word)


def test_finite_predicates_use_the_same_algorithm_with_epsilon_cycles() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, middle, final = (b.state() for _ in range(3))
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=middle)
        b.transition(source=middle, input=None, target=start)
        b.transition(source=start, input=b.symbol("a"), target=middle)
        b.transition(source=middle, input=b.symbol("a"), target=final)
        b.transition(source=final, input=b.symbol("b"), target=final)
        source = b.finish()
    kernels = finite_kernels(DETERMINIZE, native_determinize)
    install_determinizer(kernels, FINITE_ENUMERATION, FINITE_BUILDER, priority=10)
    dfa = ExistentialAcceptor(domain, determinize(source.ir, kernels=kernels))
    assert isinstance(check(dfa, Deterministic), Proven)
    for size in range(5):
        for word in product(domain.symbols, repeat=size):
            assert source.accepts(word) == dfa.accepts(word)
    with CounterMachine.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        counter = b.finish(accept=b.boolean(True))
    enumeration = finite_enumeration(Evaluation().snapshot(counter))
    assert enumeration is not None
    graph, finals = enumeration.read(Evaluation())
    assert len(graph.rows) == 1 and finals == frozenset({0})
    from naughtynodes.properties import Scope

    assert graph.scope is Scope.REACHABLE
