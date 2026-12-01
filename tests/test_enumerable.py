"""Enumeration is a scoped graph claim, independent of finiteness and callable capabilities."""

from collections.abc import Hashable
from dataclasses import dataclass, replace

import pytest
from nn_demo.symbolic import SymbolicBuilder
from nn_demo.symbolic import checkers as symbolic_checkers
from tests.test_config_bounds import bounded
from tests.test_graph_properties import machine
from tests.test_stack_machine import brackets

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.labels import FINITE_ENUMERATION, LabelGraph, LabelSource, install_label_checkers
from naughtynodes.machine.operations import product
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Checkers,
    Enumerable,
    FiniteConfigurations,
    Proven,
    Scope,
    Terminating,
    Unknown,
    UnknownCause,
)


class EnumerableAcceptor[S: Hashable](ExistentialAcceptor[S], requires=(Enumerable,)):
    pass


class EnumerableHalting[S: Hashable](EnumerableAcceptor[S], requires=(Terminating,)):
    pass


class SameAtoms[S: Hashable](ExistentialAcceptor[S], requires=(Terminating, Enumerable)):
    pass


@dataclass(frozen=True, slots=True)
class Graph:
    value: LabelGraph[FinitePredicate[str]]

    def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[str]]:
        evaluation.consume(operations=1)
        return self.value


def graph_checkers(
    source: ExistentialAcceptor[str], graph: LabelGraph[FinitePredicate[str]], *, trusted: bool = True
) -> Checkers:
    snapshot = Evaluation().snapshot(source)

    def resolve(subject: Snapshot[object]) -> LabelSource[FinitePredicate[str]] | None:
        return Graph(graph) if subject is snapshot else None

    checks = Checkers()
    install_label_checkers(checks, Capability(DefinitionKey("tests.enumerable", "labels"), resolve), trusted=trusted)
    return checks


def test_symbolic_enumeration_does_not_enumerate_input_values() -> None:
    with SymbolicBuilder(Context()) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.guard(-(1 << 62), 1 << 62), target=final)
        source = b.finish()
    checks = symbolic_checkers(trusted=True)
    assert source.context.domain_size(source.ir.schema.input) is None
    for scope in Scope:
        request = Evaluation(ResourceBudget(max_operations=5000, max_states=30))
        result = checks.evaluate(source, Enumerable.within(scope), request)
        assert isinstance(result, Proven)
        result.evidence.verify(request.snapshot(source), Enumerable.within(scope))


def test_reachable_enumeration_needs_guard_decisions_but_finite_extent_does_not() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    algebra = replace(
        FinitePredicate.algebra(source.input_domain.type, Evaluation()),
        intersection=None,
        difference=None,
        is_empty=None,
        witness=None,
        laws=frozenset(),
    )
    graph = LabelGraph(algebra, 0, (((algebra.universe, 1),), ()), ((), ()))
    checks = graph_checkers(source, graph)
    request = Evaluation()
    for claim in (FiniteConfigurations, FiniteConfigurations.within(Scope.REACHABLE), Enumerable):
        assert isinstance(checks.evaluate(source, claim, request), Proven)
    result = checks.evaluate(source, Enumerable.within(Scope.REACHABLE), request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.UNSUPPORTED
    assert checks.known(request.snapshot(source), Enumerable.within(Scope.REACHABLE), request) is None


@pytest.mark.parametrize("trusted", (False, True))
def test_reachable_provider_is_not_an_all_config_enumerator(trusted: bool) -> None:
    source = machine(((),), frozenset({0}))
    algebra = FinitePredicate.algebra(source.input_domain.type, Evaluation())
    graph = LabelGraph(algebra, 0, ((),), ((),), Scope.REACHABLE)
    checks = graph_checkers(source, graph, trusted=trusted)
    assert isinstance(checks.evaluate(source, Enumerable, Evaluation()), Unknown)
    result = checks.evaluate(source, Enumerable.within(Scope.REACHABLE), Evaluation())
    assert isinstance(result, Proven if trusted else Unknown)
    if isinstance(result, Proven):
        with pytest.raises(ContractError):
            result.evidence.verify(Evaluation().snapshot(source), Enumerable)


@pytest.mark.parametrize("budget", (ResourceBudget(max_bytes=0), ResourceBudget(max_operations=4)))
def test_invalid_or_incomplete_enumeration_never_publishes_a_fact(budget: ResourceBudget) -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    algebra = FinitePredicate.algebra(source.input_domain.type, Evaluation())
    graph = LabelGraph(algebra, 0, (((algebra.universe, 2),), ()), ((), ()))
    checks, request = graph_checkers(source, graph), Evaluation()
    with pytest.raises(ContractError):
        checks.evaluate(source, Enumerable, request)
    assert checks.known(request.snapshot(source), Enumerable, request) is None

    graph = replace(graph, rows=(((algebra.universe, 1),), ()))
    checks = graph_checkers(source, graph)
    snapshot = request.snapshot(source)
    before = request.usage
    with request.allowance(budget):
        result = checks.evaluate(source, Enumerable, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations >= before.operations
    if budget.max_operations is not None:
        assert request.usage.operations > before.operations
    assert checks.known(snapshot, Enumerable, request) is None
    assert isinstance(checks.evaluate(source, Enumerable, Evaluation()), Proven)


def test_enumerability_and_finiteness_have_no_implicit_implication() -> None:
    host = Compiler(checkers=Checkers())
    finite = bounded(0)
    assert isinstance(
        host.checkers.evaluate(finite, FiniteConfigurations.within(Scope.REACHABLE), Evaluation()), Proven
    )
    # The invariant bounds configs; it does not supply a label-graph enumerator.
    assert isinstance(host.checkers.evaluate(finite, Enumerable, Evaluation()), Unknown)

    source, request = brackets(), Evaluation()
    proof = host.checkers.evaluate(source, Enumerable, request)
    halting = host.checkers.evaluate(source, Terminating, request)
    assert isinstance(proof, Proven) and isinstance(halting, Proven)
    for scope in Scope:
        assert isinstance(host.checkers.evaluate(source, Enumerable.within(scope), request), Proven)
        assert isinstance(host.checkers.evaluate(source, FiniteConfigurations.within(scope), request), Unknown)
    assert FINITE_ENUMERATION.resolve(request.snapshot(source)) is None
    view = EnumerableHalting[str].view(source, proofs=(proof.evidence, halting.evidence), evaluation=request)
    assert view.ir is source.ir and view.accepts("((()))")
    assert SameAtoms.refines(EnumerableHalting) and EnumerableHalting.refines(SameAtoms)
    assert issubclass(SameAtoms, EnumerableHalting) and isinstance(view, SameAtoms)


@pytest.mark.parametrize("scope", tuple(Scope))
def test_native_product_derives_exact_scoped_enumerability(scope: Scope) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    left, right = (machine(((("a", 0),),), frozenset({0}), domain) for _ in range(2))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    claim = Enumerable.within(scope)
    for source in (left, right):
        assert isinstance(host.checkers.evaluate(source, claim, request), Proven)
    combined = product(left.ir, right.ir, checkers=host.checkers)
    assert not combined.reference.cached
    result = host.checkers.evaluate(combined, claim, request)
    assert isinstance(result, Proven)
    assert result.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)
    other_scope = Scope.REACHABLE if scope is Scope.ALL_CONFIGS else Scope.ALL_CONFIGS
    # Both the source scope and the absence of a different derivation are preserved.
    assert host.checkers.known(request.snapshot(combined), Enumerable.within(other_scope), request) is None
    assert FINITE_ENUMERATION.resolve(request.snapshot(combined)) is not None


def test_lowering_transports_enumeration_only_to_its_actual_artifact() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for scope in Scope:
        assert isinstance(host.checkers.evaluate(source, Enumerable.within(scope), request), Proven)
    target = lower(source.ir, checkers=host.checkers)
    snapshot = request.snapshot(target)
    for scope in Scope:
        claim = Enumerable.within(scope)
        preserved = host.checkers.known(snapshot, claim, request)
        assert isinstance(preserved, Proven)
        assert preserved.evidence.premises == (request.snapshot(source).identity,)
        with pytest.raises(ContractError):
            preserved.evidence.verify(request.snapshot(source), claim)
    restored = loads(dumps(target))
    independent = Compiler(checkers=Checkers()).checkers
    for scope in Scope:
        result = independent.evaluate(restored, Enumerable.within(scope), Evaluation())
        assert isinstance(result, Proven) and not result.evidence.premises
