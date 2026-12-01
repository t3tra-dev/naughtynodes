"""Demand Boolean products keep total config execution separate from finite enumeration."""

from dataclasses import replace
from itertools import product as words

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.automata import determinize, equivalent, minimize, product
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.analysis import Equivalent
from naughtynodes.machine.config import ConfigRule, expression_types
from naughtynodes.machine.config_opt import NORMALIZE, normalize_evaluation
from naughtynodes.machine.labels import FINITE_ENUMERATION, FINITE_SOURCE
from naughtynodes.machine.opt import finite_table
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import DFA, CounterMachine, ExistentialAcceptor, RegisterMachine
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Deterministic,
    FiniteConfigurations,
    Proven,
    Scope,
    Unknown,
    Verdict,
    check,
)
from naughtynodes.standard import acceptance
from naughtynodes.transition import Selection


def counter(domain: FiniteSymbols[str], *, limit: int | None = None) -> CounterMachine[str]:
    with CounterMachine.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True) if limit is None else b.less(b.counter, b.integer(limit)),
            update=b.add(b.counter, b.integer(1)),
        )
        return b.finish(accept=b.boolean(True))


def test_product_ignores_undemanded_extensions_without_preparation_or_finite_factors() -> None:
    domain = FiniteSymbols[str](("a",))
    integer, _ = expression_types(domain.context)
    extension = ConfigRule(OpSchema(DefinitionKey("tests.product", "unused"), (integer,), integer, stage=STAGE))
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(extension,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.add(x, b.integer(1))})
        b.transition(source=q, target=q, guard=b.boolean(False), updates={"x": b.expression(extension.schema, x)})
        source = b.finish(accept=b.boolean(True))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        blocker = b.finish()
    assert source.accepts(("a", "a"))
    original = Evaluation().snapshot(source)
    assert FINITE_SOURCE.resolve(original) is not None
    interpreted = replace(source, ir=normalize_evaluation(source.ir))
    assert FINITE_SOURCE.resolve(Evaluation().snapshot(interpreted)) is not None
    for factor in (source, interpreted):
        combined = product(blocker, factor)
        request = Evaluation(ResourceBudget(max_operations=20_000, max_states=100))
        assert combined.accepts((), evaluation=request)
        assert not combined.accepts(("a",))
        graph, _ = FINITE_ENUMERATION.require(request.snapshot(combined)).read(request)
        assert len(graph.rows) == 1
        assert not any(str(NORMALIZE.definition) in str(diagnostic) for diagnostic in request.diagnostics)
    assert Evaluation().snapshot(source) is original
    assert not isinstance(check(source, FiniteConfigurations), Proven)


def test_unbounded_product_is_demand_driven_and_shared() -> None:
    domain = FiniteSymbols[str](("a",))
    left, right = counter(domain), counter(domain)
    combined = product(left, right)
    assert not combined.ir.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=0)).snapshot(combined)
    assert not combined.ir.reference.cached
    for size in (0, 10):
        request = Evaluation(ResourceBudget(max_states=100))
        assert combined.accepts(("a",) * size, evaluation=request)
        assert request.usage.states < 100
    # A shared composition DAG retains a single factor config per distinct snapshot.
    for _ in range(50):
        combined = product(combined, combined)
    assert combined.accepts(("a",) * 10, budget=ResourceBudget(max_states=200))
    assert isinstance(check(combined, FiniteConfigurations), Unknown)


def test_bounded_product_can_be_enumerated_optimized_and_lowered() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    bounded = counter(domain, limit=2)
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=r, input=b.symbol("a"))
        b.transition(source=r, target=q, input=b.symbol("a"))
        finite = b.finish()
    for left, right in ((bounded, finite), (finite, bounded), (bounded, bounded)):
        combined = product(left, right)
        snapshot = Evaluation().snapshot(combined)
        graph, _ = FINITE_ENUMERATION.require(snapshot).read(Evaluation())
        assert graph.scope is Scope.REACHABLE and len(graph.rows) <= 3
        assert isinstance(check(combined, FiniteConfigurations.within(Scope.REACHABLE)), Proven)
        # Reachable materialization is not evidence for the source's entire config space.
        assert isinstance(check(combined, FiniteConfigurations), Unknown)
        explicit = ExistentialAcceptor(domain, finite_table(combined.ir))
        dfa = minimize(determinize(combined))
        assert isinstance(equivalent(explicit, dfa), Equivalent)
        Evaluation().snapshot(Compiler().lower(combined, to=EncodedIR))
        for size in range(4):
            for word in words(domain.symbols, repeat=size):
                expected = left.accepts(word) and right.accepts(word)
                assert combined.accepts(word) == dfa.accepts(word) == explicit.accepts(word) == expected


def cutoff(domain: FiniteSymbols[str], length: int) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        states = tuple(b.state() for _ in range(length + 1))
        b.set_initial(states[0])
        b.set_final(states[-1])
        for left, right in zip(states, states[1:]):
            b.transition(source=left, target=right, input=b.symbol("a"))
        return b.finish()


@pytest.mark.parametrize("length", (0, 3))
@pytest.mark.parametrize("reverse", (False, True))
def test_product_establishes_its_own_finite_closure_with_an_unbounded_factor(length: int, reverse: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    finite, infinite = cutoff(domain, length), counter(domain)
    runtime = acceptance(checkers=Checkers())
    combined = replace(product(infinite, finite) if reverse else product(finite, infinite), runtime=runtime)
    request = Evaluation(ResourceBudget(max_states=100, max_operations=20_000))
    snapshot = request.snapshot(combined)
    claim = FiniteConfigurations.within(Scope.REACHABLE)
    proof = runtime.checkers.evaluate(combined, claim, request)
    assert isinstance(proof, Proven)
    proof.evidence.verify(snapshot, claim)
    assert isinstance(runtime.checkers.evaluate(combined, FiniteConfigurations, request), Unknown)
    graph, finals = FINITE_ENUMERATION.require(snapshot).read(request)
    assert graph.scope is Scope.REACHABLE and len(graph.rows) == length + 1
    assert finals == frozenset((length,))
    assert sum(d.code == "reachable-exploration" for d in request.diagnostics) == 1
    explicit = ExistentialAcceptor(domain, finite_table(combined.ir))
    minimized = minimize(determinize(combined))
    encoded = Compiler().lower(combined, to=EncodedIR)
    Evaluation().snapshot(encoded)
    for size in range(length + 3):
        word = ("a",) * size
        assert explicit.accepts(word) == minimized.accepts(word) == combined.accepts(word) == (size == length)


def test_incomplete_reachable_exploration_publishes_neither_proof_nor_table_and_can_retry() -> None:
    domain = FiniteSymbols[str](("a",))
    combined = product(cutoff(domain, 50), counter(domain))
    runtime = acceptance(checkers=Checkers())
    claim = FiniteConfigurations.within(Scope.REACHABLE)
    limited = Evaluation(ResourceBudget(max_operations=2000))
    result = runtime.checkers.evaluate(combined, claim, limited)
    assert isinstance(result, Unknown) and result.diagnostic is not None
    assert result.diagnostic.code == "ResourceLimit" and limited.usage.operations > 0
    snapshot = Evaluation().snapshot(combined)
    assert runtime.checkers.known(snapshot, claim) is None
    table = finite_table(combined.ir)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=2000)).snapshot(table)
    assert not table.reference.cached
    enough = Evaluation(ResourceBudget(max_operations=100_000, max_states=1000))
    assert isinstance(runtime.checkers.evaluate(combined, claim, enough), Proven)
    graph, _ = FINITE_ENUMERATION.require(snapshot).read(enough)
    assert len(graph.rows) == 51
    enough.snapshot(table)
    assert table.reference.cached


def test_exploration_of_an_infinite_product_is_unknown_not_a_refutation() -> None:
    domain = FiniteSymbols[str](("a",))
    combined = product(counter(domain), counter(domain))
    runtime = acceptance(checkers=Checkers())
    for budget in (ResourceBudget(max_states=20), ResourceBudget(max_operations=500)):
        request = Evaluation(budget)
        result = runtime.checkers.evaluate(combined, FiniteConfigurations.within(Scope.REACHABLE), request)
        assert isinstance(result, Unknown) and result.diagnostic is not None
        assert result.diagnostic.code == "ResourceLimit" and request.usage.operations > 0
    # Requests without any explicit limit still use a finite probe allowance.
    unlimited = Evaluation()
    result = runtime.checkers.evaluate(combined, FiniteConfigurations.within(Scope.REACHABLE), unlimited)
    assert isinstance(result, Unknown)
    assert any(
        d.code == "reachable-exploration" and dict(d.details)["default_operations"] == "100000"
        for d in unlimited.diagnostics
    )


@pytest.mark.parametrize("selection", (Selection.EXISTENTIAL, Selection.PRIORITY))
def test_config_product_preserves_selection_and_terminal_conditions(selection: Selection) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with CounterMachine.builder(input_domain=domain, selection=selection) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for increment in (1, 2):
            b.transition(source=q, target=q, guard=b.symbol("a"), update=b.add(b.counter, b.integer(increment)))
        source = b.finish(accept=b.equal(b.counter, b.integer(2)))
    result = product(source, counter(domain))
    for size in range(4):
        for word in words(domain.symbols, repeat=size):
            assert result.accepts(word) == source.reference_accepts(word)


def test_partial_updates_do_not_silently_become_boolean_cursor_semantics() -> None:
    domain = FiniteSymbols[str](("a",))
    with CounterMachine.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), update=b.subtract(b.counter, b.integer(1)))
        source = b.finish(accept=b.boolean(True))
    provider = FINITE_SOURCE.require(Evaluation().snapshot(source))
    with pytest.raises(MissingImplementation, match="total"):
        provider.open(Evaluation())


def test_dfa_view_requires_finiteness_even_with_deterministic_evidence() -> None:
    domain = FiniteSymbols[str](("a",))
    combined = product(counter(domain), counter(domain))
    checks = Checkers()
    # This construction has exactly one enabled successor at every config.
    checks.register(
        Checker(
            DefinitionKey("tests.config-product", "deterministic"),
            Deterministic,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
            priority=100,
        ),
        trusted=True,
    )
    combined = replace(combined, runtime=acceptance(checkers=checks))
    proof = checks.evaluate(combined, Deterministic, Evaluation())
    assert isinstance(proof, Proven)
    assert isinstance(
        checks.evaluate(combined, FiniteConfigurations, Evaluation(ResourceBudget(max_states=20))), Unknown
    )
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        finite = b.finish()
    unrelated = check(finite, FiniteConfigurations)
    assert isinstance(unrelated, Proven)
    with pytest.raises(ContractError, match="snapshot and property"):
        DFA[str].view(combined, proofs=(proof.evidence, unrelated.evidence))
