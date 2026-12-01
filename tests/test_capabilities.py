"""Capability dispatch preserves registration order and shares registrations, not model occurrences."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.machine.labels import LabelGraph, LabelSource, finite_labels, install_label_checkers
from naughtynodes.machine.output_analysis import OutputSource
from naughtynodes.machine.output_analysis import install as install_output_checkers
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Checkers,
    Deterministic,
    FiniteConfigurations,
    Functional,
    Proven,
    Scope,
    Unknown,
    check,
)
from naughtynodes.word_analysis import OutputGraph


def test_preparation_selects_satisfied_candidates_and_accounts_for_rejected_trials(
    acceptor: ExistentialAcceptor[str],
) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    key = DefinitionKey("tests.capabilities", "prepared")
    first = Capability[object, str](key, lambda _: "first")
    second = Capability[object, str](key, lambda _: "second")
    bundle = first.combine(second, first)
    calls: list[str] = []

    def check(provider: str, request: Evaluation) -> str:
        calls.append(provider)
        request.consume(operations=7, bytes=32)
        if provider == "first":
            raise PreconditionError("not ready")
        return provider

    assert bundle.require(snapshot) == "first"
    request = Evaluation()
    assert bundle.prepare(snapshot, request, check) == "second"
    assert calls == ["first", "second"]
    assert request.usage.operations >= 16 and request.usage.bytes >= 64
    with pytest.raises(PreconditionError, match="not ready"):
        first.prepare(snapshot, Evaluation(), check)
    calls.clear()
    with pytest.raises(ResourceLimit):
        bundle.prepare(snapshot, Evaluation(ResourceBudget(max_operations=0)), check)
    assert calls == []


def test_repinning_executables_preserves_adapters_without_recursive_wrapping() -> None:
    def identity(value: int, *, scale: int) -> int:
        return value * scale

    original = PureFunction(identity)
    pinned = original
    for _ in range(2000):
        pinned = PureFunction(pinned)
    assert pinned(3, scale=2) == 6

    def adapter(value: int, *, scale: int) -> int:
        return pinned(value, scale=scale) + 1

    adapted = PureFunction(adapter)
    for _ in range(2000):
        adapted = PureFunction(adapted)
    assert adapted(3, scale=2) == 7

    class Offset(PureFunction[[int], int]):
        def __call__(self, value: int) -> int:
            return self.function(value) + 1

    shifted = PureFunction(Offset(lambda value: value * 2))
    for _ in range(2000):
        shifted = PureFunction(shifted)
    assert shifted(3) == 7


def test_combination_keeps_order_and_identity_without_nested_callbacks(acceptor: ExistentialAcceptor[str]) -> None:
    calls: list[str] = []

    def missing(_snapshot: Snapshot[object]) -> str | None:
        calls.append("miss")
        return None

    def present(_snapshot: Snapshot[object]) -> str | None:
        calls.append("hit")
        return "result"

    definition = DefinitionKey("tests", "capability")
    first = Capability(definition, missing)
    # Same definition/callback does not make this a shared registration.
    second = Capability(definition, missing)
    last = Capability(definition, present)
    assert first.combine(first) is first
    composed = first.combine(second, last)
    for _ in range(2000):
        composed = first.combine(composed, second, composed, last)
    snapshot = Evaluation().snapshot(acceptor)
    assert composed.definition == definition
    assert composed.require(snapshot) == "result"
    assert calls == ["miss", "miss", "hit"]
    calls.clear()
    assert last.combine(composed).require(snapshot) == "result"
    assert calls == ["hit"]


@pytest.mark.parametrize("same_definition", (False, True))
def test_composed_providers_extend_checkers_without_losing_identity_or_cached_work(
    acceptor: ExistentialAcceptor[str], same_definition: bool
) -> None:
    assert isinstance(acceptor.input_domain, FiniteSymbols)
    with ExistentialAcceptor.builder(input_domain=acceptor.input_domain) as b:
        q = b.state()
        b.set_initial(q)
        other = b.finish()
    left, right = Evaluation().snapshot(acceptor), Evaluation().snapshot(other)
    reads: list[str] = []

    @dataclass(frozen=True)
    class Counted:
        source: LabelSource[FinitePredicate[object]]
        name: str

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            reads.append(self.name)
            return self.source.graph(evaluation)

    def provider(name: str, subject: Snapshot[object]) -> Capability[object, LabelSource[FinitePredicate[object]]]:
        def resolve(snapshot: Snapshot[object]) -> LabelSource[FinitePredicate[object]] | None:
            source = finite_labels(snapshot) if snapshot is subject else None
            return None if source is None else Counted(source, name)

        return Capability(DefinitionKey("tests.providers", "same" if same_definition else name), resolve)

    a, b = provider("a", left), provider("b", right)
    combined = a.combine(b, a)
    registry = Checkers()
    install_label_checkers(registry, a, trusted=True)
    request = Evaluation()
    assert isinstance(registry.evaluate(acceptor, Deterministic, request), Proven)
    assert isinstance(registry.evaluate(other, Deterministic, request), Unknown)
    install_label_checkers(registry, combined, trusted=True)
    assert combined.resolve(right) is not None
    assert isinstance(registry.evaluate(other, Deterministic, request), Proven)
    install_label_checkers(registry, b, trusted=True)
    install_label_checkers(registry, combined, trusted=True)
    for source in (acceptor, other):
        assert isinstance(check(source, Deterministic, checkers=registry), Proven)
    assert reads == ["a", "b"]
    fresh = Checkers()
    install_label_checkers(fresh, combined, trusted=True)
    for source in (acceptor, other):
        assert isinstance(check(source, Deterministic, checkers=fresh), Proven)
    assert reads == ["a", "b", "a", "b"]


def test_overlapping_providers_keep_registration_order_and_separate_host_trust(
    acceptor: ExistentialAcceptor[str],
) -> None:
    reads: list[str] = []

    @dataclass(frozen=True)
    class Source:
        name: str

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            reads.append(self.name)
            source = finite_labels(evaluation.snapshot(acceptor))
            assert source is not None
            return source.graph(evaluation)

    a = Capability[object, LabelSource[FinitePredicate[object]]](DefinitionKey("tests", "a"), lambda _: Source("a"))
    b = Capability[object, LabelSource[FinitePredicate[object]]](DefinitionKey("tests", "b"), lambda _: Source("b"))
    registry = Checkers()
    install_label_checkers(registry, a.combine(b), trusted=True)
    install_label_checkers(registry, b.combine(a), trusted=True)
    assert isinstance(check(acceptor, Deterministic, checkers=registry), Proven)
    assert reads == ["a"]
    reverse = Checkers()
    install_label_checkers(reverse, b.combine(a), trusted=True)
    assert isinstance(check(acceptor, Deterministic, checkers=reverse), Proven)
    assert reads == ["a", "b"]
    untrusted = Checkers()
    install_label_checkers(untrusted, a)
    assert isinstance(check(acceptor, Deterministic, checkers=untrusted), Unknown)
    install_label_checkers(untrusted, b, trusted=True)
    assert isinstance(check(acceptor, Deterministic, checkers=untrusted), Proven)
    assert reads[-1] == "b"


@pytest.mark.parametrize("missing_method", (False, True))
def test_output_analysis_uses_the_same_provider_registration_contract(
    acceptor: ExistentialAcceptor[str], missing_method: bool
) -> None:
    from naughtynodes.models import FunctionalWordTransducer

    assert isinstance(acceptor.input_domain, FiniteSymbols)
    with FunctionalWordTransducer.builder(input_domain=acceptor.input_domain, output_domain=acceptor.input_domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()
    domain = source.input_domain.type
    snapshot = Evaluation().snapshot(source)
    reads: list[int] = []

    @dataclass(frozen=True)
    class Source:
        def read(self, evaluation: Evaluation) -> OutputGraph:
            reads.append(1)
            return OutputGraph(domain, domain, 0, ((),), (((),),))

    @dataclass(frozen=True)
    class Missing:
        def read(self, evaluation: Evaluation) -> OutputGraph:
            evaluation.consume(operations=1)
            raise MissingImplementation("No output support graph for this snapshot")

    key = DefinitionKey("tests", "output-providers")
    missing = Capability[object, OutputSource](key, lambda _: Missing() if missing_method else None)
    available = Capability[object, OutputSource](key, lambda s: Source() if s is snapshot else None)
    registry = Checkers()
    install_output_checkers(registry, missing, trusted=True)
    assert isinstance(check(source, Functional, checkers=registry), Unknown)
    install_output_checkers(registry, missing.combine(available), trusted=True)
    assert isinstance(check(source, Functional, checkers=registry), Proven)
    install_output_checkers(registry, available.combine(missing), trusted=True)
    assert isinstance(check(source, Functional, checkers=registry), Proven)
    assert reads == [1]


def test_analysis_alternatives_match_the_requested_scope_and_reuse_their_own_results(
    acceptor: ExistentialAcceptor[str],
) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    reads: list[Scope] = []

    @dataclass(frozen=True)
    class Source:
        scope: Scope

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            reads.append(self.scope)
            provider = finite_labels(snapshot)
            assert provider is not None
            return replace(provider.graph(evaluation), scope=self.scope)

    name = DefinitionKey("tests.providers", "scoped-labels")
    reachable = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(Scope.REACHABLE))
    complete = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(Scope.ALL_CONFIGS))
    checks = Checkers()
    install_label_checkers(checks, reachable.combine(complete), trusted=True)
    request = Evaluation()
    for property_ in (FiniteConfigurations, Deterministic, FiniteConfigurations.within(Scope.REACHABLE)):
        proof = checks.evaluate(acceptor, property_, request)
        assert isinstance(proof, Proven)
        proof.evidence.verify(snapshot, property_)
    assert reads == [Scope.REACHABLE, Scope.ALL_CONFIGS]
    assert isinstance(check(acceptor, FiniteConfigurations, checkers=checks), Proven)
    assert isinstance(check(acceptor, Deterministic, checkers=checks), Proven)
    assert reads == [Scope.REACHABLE, Scope.ALL_CONFIGS]

    reverse = Checkers()
    install_label_checkers(reverse, complete.combine(reachable), trusted=True)
    assert isinstance(check(acceptor, FiniteConfigurations, checkers=reverse), Proven)
    assert reads[-1] is Scope.ALL_CONFIGS and len(reads) == 3


def test_analysis_falls_back_only_for_the_missing_operations(acceptor: ExistentialAcceptor[str]) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    reads: list[bool] = []

    @dataclass(frozen=True)
    class Source:
        partition: bool

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            reads.append(self.partition)
            provider = finite_labels(snapshot)
            assert provider is not None
            graph = provider.graph(evaluation)
            return graph if self.partition else replace(graph, algebra=replace(graph.algebra, difference=None))

    name = DefinitionKey("tests.providers", "optional-partition")
    first = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(False))
    second = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(True))
    checks = Checkers()
    install_label_checkers(checks, first.combine(second), trusted=True)
    request = Evaluation()
    assert isinstance(checks.evaluate(acceptor, FiniteConfigurations, request), Proven)
    assert reads == [False]
    assert isinstance(checks.evaluate(acceptor, Deterministic, request), Proven)
    assert reads == [False, True]


@pytest.mark.parametrize("failure", (MissingImplementation, ContractError, ResourceLimit))
def test_provider_fallback_keeps_failure_costs_and_does_not_hide_contract_or_resource_errors(
    acceptor: ExistentialAcceptor[str], failure: type[MissingImplementation] | type[ContractError] | type[ResourceLimit]
) -> None:
    reads: list[bool] = []

    @dataclass(frozen=True)
    class Source:
        failing: bool

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            reads.append(self.failing)
            if self.failing:
                evaluation.consume(operations=17, bytes=128)
                raise failure("Provider could not complete the analysis")
            provider = finite_labels(evaluation.snapshot(acceptor))
            assert provider is not None
            return provider.graph(evaluation)

    name = DefinitionKey("tests.providers", "fallible-analysis")
    first = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(True))
    second = Capability[object, LabelSource[FinitePredicate[object]]](name, lambda _: Source(False))
    checks = Checkers()
    install_label_checkers(checks, first.combine(second), trusted=True)
    request = Evaluation()
    if failure is ContractError:
        with pytest.raises(ContractError, match="Provider could not complete"):
            checks.evaluate(acceptor, Deterministic, request)
    else:
        result = checks.evaluate(acceptor, Deterministic, request)
        assert isinstance(result, Proven if failure is MissingImplementation else Unknown)
    assert reads == ([True, False] if failure is MissingImplementation else [True])
    assert request.usage.operations >= 17 and request.usage.bytes >= 128
