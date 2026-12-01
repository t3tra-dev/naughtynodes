"""One finite-config algorithm works over enumerated symbols and int64 interval predicates."""

from dataclasses import replace
from random import Random
from typing import Never

import pytest
from nn_demo.symbolic import END_INT, INTERVAL_SOURCE, MIN_INT, IntervalRelation, SymbolicBuilder

from naughtynodes import automata
from naughtynodes._native import minimize as native_minimize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.machine.analysis import (
    EQUIVALENT,
    EquivalenceUnknown,
    Equivalent,
    Inequivalent,
    LanguageDifference,
    equivalent,
)
from naughtynodes.machine.labels import (
    FINITE_BUILDER,
    FINITE_ENUMERATION,
    FINITE_SOURCE,
    BooleanEnumeration,
    install_equivalence,
    install_minimizer,
    label_equivalent,
)
from naughtynodes.machine.opt import MINIMIZE, determinize, finite_kernels, minimize
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor


def finite_comparisons() -> Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]]:
    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(registry, FINITE_SOURCE, enumeration=FINITE_ENUMERATION)
    return registry


def test_symbolic_equivalence_uses_semantic_extreme_symbols_and_shortest_witness() -> None:
    context = Context()
    machines: list[ExistentialAcceptor[int]] = []
    for lower in (MIN_INT, MIN_INT + 1):
        with SymbolicBuilder(context) as b:
            start, middle, final = (b.state() for _ in range(3))
            b.set_initial(start)
            b.set_final(final)
            b.transition(source=start, input=b.guard(lower, END_INT), target=middle)
            b.transition(source=middle, input=b.guard(END_INT - 1, END_INT), target=final)
            machines.append(b.finish())
    left, right = machines
    result = automata.equivalent(left, right)
    assert isinstance(result, Inequivalent)
    decoded = result.counterexample.decode(Evaluation())
    assert decoded == (MIN_INT, END_INT - 1)
    assert left.accepts(decoded) and not right.accepts(decoded)
    assert isinstance(automata.equivalent(left, automata.minimize(automata.determinize(left))), Equivalent)
    assert isinstance(automata.equivalent(left, right, budget=ResourceBudget(max_operations=3)), EquivalenceUnknown)
    assert isinstance(automata.equivalent(left, right, budget=ResourceBudget(max_states=0)), EquivalenceUnknown)
    lhs = INTERVAL_SOURCE.require(Evaluation().snapshot(left))
    rhs = INTERVAL_SOURCE.require(Evaluation().snapshot(right))
    undecoded = label_equivalent(replace(lhs, witness=None), rhs, Evaluation())
    assert isinstance(undecoded, LanguageDifference)
    with pytest.raises(MissingImplementation, match="decoder"):
        undecoded.counterexample.decode(Evaluation())


def test_finite_equivalence_decodes_symbols_and_handles_epsilon_cycles() -> None:
    domain = FiniteSymbols((("letter", 7), ("letter", 99)))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, middle, final = (b.state() for _ in range(3))
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=middle)
        b.transition(source=middle, input=None, target=start)
        b.transition(source=middle, input=b.symbol(domain.symbols[1]), target=final)
        source = b.finish()
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start = b.state()
        b.set_initial(start)
        empty = b.finish()
    kernels = finite_comparisons()
    result = equivalent(source.ir, empty.ir, kernels=kernels)
    assert isinstance(result, Inequivalent) and result.counterexample.decode(Evaluation()) == (domain.symbols[1],)
    native = equivalent(source.ir, empty.ir)
    assert isinstance(native, Inequivalent)
    assert result.subjects == native.subjects and result.observation == native.observation
    assert result.counterexample.decode(Evaluation()) == native.counterexample.decode(Evaluation())
    assert (result.left_accepts, result.right_accepts) == (native.left_accepts, native.right_accepts)
    assert isinstance(equivalent(source.ir, determinize(source.ir), kernels=kernels), Equivalent)


def test_generic_minimization_matches_native_on_random_partial_dfas() -> None:
    rng = Random(719)
    domain = FiniteSymbols(("a", "b", "c"))
    kernels = finite_kernels(MINIMIZE, native_minimize)
    install_minimizer(kernels, FINITE_ENUMERATION, FINITE_BUILDER, priority=10)
    comparisons = finite_comparisons()
    for _ in range(30):
        with ExistentialAcceptor.builder(input_domain=domain) as b:
            states = [b.state() for _ in range(6)]
            b.set_initial(states[0])
            for state in states:
                if rng.randrange(2):
                    b.set_final(state)
                for symbol in domain.symbols:
                    if rng.randrange(3):
                        b.transition(source=state, input=b.symbol(symbol), target=rng.choice(states))
            source = b.finish()
        shared, native = minimize(source.ir, kernels=kernels), minimize(source.ir)
        assert isinstance(equivalent(source.ir, shared, kernels=comparisons), Equivalent)
        request = Evaluation()
        assert len(FINITE_ENUMERATION.require(request.snapshot(shared)).read(request)[0].rows) == len(
            FINITE_ENUMERATION.require(request.snapshot(native)).read(request)[0].rows
        )


def test_interval_minimization_removes_dead_unreachable_and_equivalent_states() -> None:
    with SymbolicBuilder(Context()) as b:
        start, one, two, dead, unreachable = (b.state() for _ in range(5))
        b.set_initial(start)
        b.set_final(one)
        b.set_final(two)
        b.set_final(unreachable)
        b.transition(source=start, input=b.guard(MIN_INT, 0), target=one)
        b.transition(source=start, input=b.guard(0, END_INT - 1), target=two)
        b.transition(source=start, input=b.guard(END_INT - 1, END_INT), target=dead)
        b.transition(source=dead, input=b.guard(MIN_INT, END_INT), target=dead)
        source = b.finish()
    result = automata.minimize(source)
    assert not result.ir.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(result)
    relation = Evaluation().snapshot(result).body.relation
    assert isinstance(relation, IntervalRelation) and len(relation.rows) == 2
    assert isinstance(automata.equivalent(source, result), Equivalent)
    with SymbolicBuilder(source.context) as b:
        a, c = b.state(), b.state()
        b.set_initial(a)
        b.transition(source=a, input=b.guard(0, 3), target=a)
        b.transition(source=a, input=b.guard(1, 4), target=c)
        nondeterministic = b.finish()
    prepared = automata.minimize(nondeterministic)
    assert isinstance(automata.equivalent(nondeterministic, prepared), Equivalent)


@pytest.mark.parametrize("accepts_empty", (False, True))
def test_interval_product_comparison_uses_only_configs_needed_for_the_shortest_witness(accepts_empty: bool) -> None:
    context = Context()

    def cycle(size: int) -> ExistentialAcceptor[int]:
        with SymbolicBuilder(context) as b:
            states = tuple(b.state() for _ in range(size))
            b.set_initial(states[0])
            b.set_final(states[0])
            for index, state in enumerate(states):
                b.transition(source=state, target=states[(index + 1) % size], input=b.guard(0, 1))
            return b.finish()

    source = automata.product(cycle(23), cycle(29))
    with SymbolicBuilder(context) as b:
        q = b.state()
        b.set_initial(q)
        if accepts_empty:
            b.set_final(q)
        b.transition(source=q, target=q, input=b.guard(0, 1))
        other = b.finish()
    result = automata.equivalent(source, other, budget=ResourceBudget(max_states=100))
    assert isinstance(result, Inequivalent)
    word = result.counterexample.decode(Evaluation())
    assert word == ((0,) if accepts_empty else ())
    assert source.accepts(word) == result.left_accepts != result.right_accepts == other.accepts(word)
    result.verify(Evaluation().snapshot(source), Evaluation().snapshot(other))


def test_finite_mixed_product_uses_the_standard_cursor_comparison_and_budgeted_failure() -> None:
    from naughtynodes.machine.labels import install_product
    from naughtynodes.machine.operations import product, product_kernels

    domain = FiniteSymbols[str](("a",))

    def cycle(size: int) -> ExistentialAcceptor[str]:
        with ExistentialAcceptor.builder(input_domain=domain) as b:
            states = tuple(b.state() for _ in range(size))
            b.set_initial(states[0])
            b.set_final(states[0])
            for index, state in enumerate(states):
                b.transition(source=state, target=states[(index + 1) % size], input=b.symbol("a"))
            return b.finish()

    registry = product_kernels()
    install_product(registry, FINITE_SOURCE, builder=FINITE_BUILDER, priority=10)
    identity = cycle(1)
    generic = product(cycle(23).ir, identity.ir, kernels=registry)
    native = product(cycle(29).ir, identity.ir)
    source = product(generic, native)
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        reject = b.finish().ir
    request = Evaluation(ResourceBudget(max_states=100))
    result = equivalent(source, reject, evaluation=request)
    assert isinstance(result, Inequivalent) and result.counterexample.decode(Evaluation()) == ()
    assert request.usage.states < 100

    def no_enumeration(_e: Evaluation) -> Never:
        raise AssertionError("An epsilon-free query must not materialize a complete graph.")

    left = FINITE_SOURCE.require(Evaluation().snapshot(source))
    right = FINITE_SOURCE.require(Evaluation().snapshot(reject))
    # This is also an external-provider contract: the algorithm only opens its cursor.
    query = label_equivalent(
        left,
        right,
        Evaluation(),
        left_enumeration=BooleanEnumeration(no_enumeration),
        right_enumeration=BooleanEnumeration(no_enumeration),
    )
    assert isinstance(query, LanguageDifference) and query.counterexample.decode(Evaluation()) == ()

    limited = Evaluation(ResourceBudget(max_states=5))
    assert isinstance(equivalent(source, reject, evaluation=limited), EquivalenceUnknown)
    assert limited.usage.operations > 0
    assert isinstance(equivalent(source, reject), Inequivalent)
