"""Boolean intersection shares predicate operations and representation-owned builders."""

from itertools import product as words

import pytest
from nn_demo.symbolic import END_INT, INTERVAL_ENUMERATION, MIN_INT, SymbolicBuilder

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.machine.analysis import Equivalent
from naughtynodes.machine.labels import FINITE_BUILDER, FINITE_SOURCE, install_product
from naughtynodes.machine.operations import product, product_kernels
from naughtynodes.machine.predicate_product import LabelProduct
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Scope


def test_interval_product_is_lazy_and_intersects_guards_without_enumerating_the_domain() -> None:
    context = Context()
    with SymbolicBuilder(context) as b:
        q, r, unreachable = b.state(), b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, input=b.guard(MIN_INT, 10), target=r)
        b.transition(source=q, input=b.guard(0, END_INT), target=q)
        b.transition(source=r, input=b.guard(0, 5), target=r)
        b.transition(source=unreachable, input=b.guard(MIN_INT, END_INT), target=unreachable)
        left = b.finish()
    with SymbolicBuilder(context) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(3, END_INT), target=q)
        right = b.finish()
    combined = automata.product(left, right)
    assert not combined.ir.reference.cached
    # No partial snapshot is published when graph construction is interrupted.
    for budget in (ResourceBudget(max_bytes=0), ResourceBudget(max_states=0)):
        with pytest.raises(ResourceLimit):
            Evaluation(budget).snapshot(combined)
        assert not combined.ir.reference.cached
    request = Evaluation(ResourceBudget(max_operations=200, max_bytes=8192, max_states=10))
    relation = request.snapshot(combined).body.relation
    assert isinstance(relation, LabelProduct)
    graph, _ = INTERVAL_ENUMERATION.require(request.snapshot(combined)).read(request)
    assert len(graph.rows) == 2
    assert all(lo >= 3 for row in graph.rows for guard, _ in row for lo, _hi in guard.ranges)
    for size in range(4):
        for word in words((MIN_INT, 0, 3, 4, 9, 10, END_INT - 1), repeat=size):
            assert combined.accepts(word) == (left.accepts(word) and right.accepts(word))


def test_finite_product_uses_the_same_algorithm_and_preserves_nondeterministic_choices() -> None:
    domain = FiniteSymbols(("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, input=b.symbol("a"), target=q)
        b.transition(source=q, input=b.symbol("a"), target=r)
        b.transition(source=r, input=b.symbol("b"), target=r)
        left = b.finish()
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("a"), target=q)
        right = b.finish()
    registry = product_kernels()
    install_product(registry, FINITE_SOURCE, builder=FINITE_BUILDER, priority=10)
    generic = ExistentialAcceptor(domain, product(left.ir, right.ir, kernels=registry))
    native = ExistentialAcceptor(domain, product(left.ir, right.ir))
    for size in range(5):
        for word in words(domain.symbols, repeat=size):
            assert generic.accepts(word) == native.accepts(word) == (left.accepts(word) and right.accepts(word))
    from naughtynodes import automata
    from naughtynodes.compiler import Compiler
    from naughtynodes.encoded.repr import EncodedIR
    from naughtynodes.machine.opt import trim

    assert isinstance(automata.equivalent(generic, native), Equivalent)
    continued = ExistentialAcceptor(domain, product(generic.ir, right.ir))
    assert isinstance(automata.equivalent(continued, native), Equivalent)
    for lhs, rhs in ((generic, native), (native, generic)):
        mixed = ExistentialAcceptor(domain, product(lhs.ir, rhs.ir))
        for size in range(4):
            for word in words(domain.symbols, repeat=size):
                assert mixed.accepts(word) == native.accepts(word)
        assert isinstance(automata.equivalent(mixed, native), Equivalent)
    assert isinstance(automata.equivalent(ExistentialAcceptor(domain, trim(generic.ir)), native), Equivalent)
    deterministic = automata.determinize(generic)
    assert isinstance(automata.equivalent(automata.minimize(deterministic), native), Equivalent)
    encoded = Compiler().lower(generic, to=EncodedIR)
    Evaluation().snapshot(encoded)
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, input=None, target=r)
        epsilon = b.finish()
    # Predicate product rejects epsilon factors during selection; native remains applicable.
    fallback = product(epsilon.ir, right.ir, kernels=registry)
    request = Evaluation()
    assert ExistentialAcceptor(domain, fallback).accepts((), evaluation=request)
    assert any(dict(d.details).get("phase") == "applicability" for d in request.diagnostics)
    assert ExistentialAcceptor(domain, product(epsilon.ir, right.ir)).accepts(())
    with pytest.raises(MissingImplementation, match="verified pair"):
        Evaluation().snapshot(product(generic.ir, product(epsilon.ir, right.ir)))
    from naughtynodes.standard import acceptance

    runtime = acceptance()
    mixed_epsilon = product(
        generic.ir, product(epsilon.ir, right.ir), planner=runtime.planner, checkers=runtime.checkers
    )
    assert not ExistentialAcceptor(domain, mixed_epsilon).accepts(())


def test_empty_query_does_not_enumerate_product_and_full_graph_remains_available() -> None:
    context = Context()

    def cycle(size: int) -> ExistentialAcceptor[int]:
        with SymbolicBuilder(context) as b:
            states = tuple(b.state() for _ in range(size))
            b.set_initial(states[0])
            b.set_final(states[0])
            for i, state in enumerate(states):
                b.transition(source=state, input=b.guard(0, 1), target=states[(i + 1) % size])
            return b.finish()

    source = automata.product(cycle(23), cycle(29))
    assert source.accepts((), budget=ResourceBudget(max_states=100))
    assert not source.accepts((0,), budget=ResourceBudget(max_states=100))
    assert not source.accepts((1,), budget=ResourceBudget(max_states=100))
    request = Evaluation()
    provider = INTERVAL_ENUMERATION.require(request.snapshot(source))
    graph, finals = provider.read(request)
    assert graph.scope is Scope.REACHABLE and len(graph.rows) == 667 and finals == frozenset((0,))
    assert isinstance(automata.equivalent(automata.determinize(source), source), Equivalent)
    assert isinstance(automata.equivalent(automata.minimize(source), source), Equivalent)
    # Shared definitions are idempotent Boolean factors, not exponentially many mutable occurrences.
    shared = cycle(2)
    for _ in range(25):
        shared = automata.product(shared, shared)
    assert shared.accepts((), budget=ResourceBudget(max_states=100))


def test_mixed_native_and_predicate_views_keep_demand_configs_and_budget_native_final_work() -> None:
    from naughtynodes.machine.operations import materialize
    from naughtynodes.machine.repr import FiniteRelation

    domain = FiniteSymbols[str](("a",))

    def cycle(size: int) -> ExistentialAcceptor[str]:
        with ExistentialAcceptor.builder(input_domain=domain) as b:
            states = tuple(b.state() for _ in range(size))
            b.set_initial(states[0])
            b.set_final(states[0])
            for i, state in enumerate(states):
                b.transition(source=state, target=states[(i + 1) % size], input=b.symbol("a"))
            return b.finish()

    identity = cycle(1)
    registry = product_kernels()
    install_product(registry, FINITE_SOURCE, builder=FINITE_BUILDER, priority=10)
    generic = product(cycle(23).ir, identity.ir, kernels=registry)
    native = product(cycle(29).ir, identity.ir)
    source = ExistentialAcceptor(domain, product(generic, native))
    assert source.accepts((), budget=ResourceBudget(max_states=100))
    assert not source.accepts(("a",), budget=ResourceBudget(max_states=100))
    with pytest.raises(ResourceLimit):
        materialize(source.ir, Evaluation(ResourceBudget(max_states=100)))
    assert materialize(source.ir, Evaluation()).state_count == 667
    # Opaque native handles do not depend on the representability of the full Cartesian size.
    leaf = cycle(2).ir
    deep = leaf
    for _ in range(64):
        deep = product(deep, leaf)
    snapshot = Evaluation().snapshot(deep)
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation) and relation.storage.cardinality is None
    assert ExistentialAcceptor(domain, product(generic, deep)).accepts((), budget=ResourceBudget(max_states=100))
    request = Evaluation(ResourceBudget(max_operations=10))
    with pytest.raises(ResourceLimit):
        relation.accepting(relation.storage.initial, request)
    assert request.usage.operations == 10
    assert relation.accepting(relation.storage.initial, Evaluation())


def test_product_determinism_uses_scoped_input_proofs_without_enumerating_the_product() -> None:
    from nn_demo.symbolic import checkers

    from naughtynodes.properties import (
        Checkers,
        Deterministic,
        FiniteConfigurations,
        FiniteControl,
        Proven,
        Scope,
        Unknown,
    )

    context = Context()

    def cycle(size: int) -> ExistentialAcceptor[int]:
        with SymbolicBuilder(context) as b:
            states = tuple(b.state() for _ in range(size))
            b.set_initial(states[0])
            b.set_final(states[0])
            for i, state in enumerate(states):
                b.transition(source=state, input=b.guard(0, 1), target=states[(i + 1) % size])
            return b.finish()

    left, right = cycle(23), cycle(29)
    source = automata.product(left, right)
    for property_ in (p.within(scope) for p in (Deterministic, FiniteConfigurations, FiniteControl) for scope in Scope):
        checks = checkers(trusted=True, registry=Checkers(cache_size=0))
        for _ in range(2):
            request = Evaluation(ResourceBudget(max_states=100))
            result = checks.evaluate(source, property_, request)
            assert isinstance(result, Proven), result
            result.evidence.verify(request.snapshot(source), property_)
            assert result.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)
            assert request.usage.states < 100
            assert not any(d.code == "ResourceLimit" for d in request.diagnostics)
            invalid = checks.derive(result.evidence.checker, (left, left), source, Evaluation())
            assert isinstance(invalid, Unknown) and "structural" in invalid.reason
    assert isinstance(checkers().evaluate(source, Deterministic, Evaluation()), Unknown)


def test_product_proof_does_not_promote_scope_or_refute_from_an_inconclusive_premise() -> None:
    from nn_demo.symbolic import checkers

    from naughtynodes.properties import Deterministic, Proven, Refuted, Scope, Unknown

    context = Context()
    with SymbolicBuilder(context) as b:
        q, dead, other = b.state(), b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(0, 1), target=q)
        b.transition(source=dead, input=b.guard(0, 1), target=dead)
        b.transition(source=dead, input=b.guard(0, 1), target=other)
        left = b.finish()
    source = automata.product(left, left)
    checks = checkers(trusted=True)
    assert isinstance(checks.evaluate(left, Deterministic, Evaluation()), Refuted)
    assert isinstance(checks.evaluate(source, Deterministic.within(Scope.REACHABLE), Evaluation()), Proven)
    # The fallback enumerates reachable configs only. It cannot turn that success into an ALL_CONFIGS proof.
    assert isinstance(checks.evaluate(source, Deterministic, Evaluation()), Unknown)
    with SymbolicBuilder(context) as b:
        q, other = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(0, 1), target=q)
        b.transition(source=q, input=b.guard(0, 1), target=other)
        ambiguous = b.finish()
    # A failed derivation must still allow a concrete reachable counterexample.
    for scope in Scope:
        assert isinstance(
            checks.evaluate(automata.product(ambiguous, ambiguous), Deterministic.within(scope), Evaluation()), Refuted
        )
