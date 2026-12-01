"""Predicate capabilities, scopes, reusable analyses, and compositional evidence."""

from dataclasses import dataclass, replace

import pytest
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.symbolic import SymbolicBuilder
from nn_demo.symbolic import checkers as interval_checkers
from tests.test_config_bounds import bounded
from tests.test_counter import balanced

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate, partition
from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD, NATURAL
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.ir import Attributes
from naughtynodes.foundation.semantics import SemanticMapping, compare_observations
from naughtynodes.machine.analysis import PRODUCT_DETERMINISM, install_checkers
from naughtynodes.machine.labels import (
    FINITE_ENUMERATION,
    LabelConflict,
    LabelGraph,
    LabelSource,
    finite_labels,
    install_label_checkers,
)
from naughtynodes.machine.operations import product
from naughtynodes.machine.opt import determinize
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Analysis,
    Assessment,
    Checker,
    Checkers,
    Complete,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Proven,
    Refuted,
    Scope,
    Unknown,
    UnknownCause,
    Verdict,
    check,
)
from naughtynodes.semantics.weights import NATURAL_RESULT, WEIGHTED_RELATION
from naughtynodes.standard import install_checkers as install_standard_checkers


def test_finite_and_interval_checkers_share_a_registry(acceptor: ExistentialAcceptor[str]) -> None:
    registry = Checkers()
    install_checkers(registry)
    interval_checkers(registry=registry, trusted=True)
    with SymbolicBuilder(acceptor.context) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(-3, 4), target=q)
        interval = b.finish()
    for machine in (acceptor, interval):
        assert isinstance(check(machine, Deterministic, checkers=registry), Proven)
        assert isinstance(check(machine, FiniteConfigurations, checkers=registry), Proven)
    assert isinstance(check(acceptor, Complete, checkers=registry), Proven)
    assert isinstance(check(interval, Complete, checkers=registry), Refuted)


def test_partition_is_shared_by_two_properties_and_respects_scope(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, unreachable = b.state(), b.state()
        b.set_initial(start)
        for symbol in alphabet.symbols:
            b.transition(source=start, input=b.symbol(symbol), target=start)
        b.transition(source=unreachable, input=b.symbol("0"), target=start)
        b.transition(source=unreachable, input=b.symbol("0"), target=unreachable)
        source = b.finish()
    calls: list[int] = []

    @dataclass(frozen=True)
    class Counted:
        inner: LabelSource[FinitePredicate[object]]

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            calls.append(1)
            return self.inner.graph(evaluation)

    def resolve(snapshot: Snapshot[object]) -> LabelSource[FinitePredicate[object]] | None:
        labels = finite_labels(snapshot)
        return None if labels is None else Counted(labels)

    registry = Checkers()
    install_label_checkers(registry, Capability(DefinitionKey("tests", "counted-labels"), resolve), trusted=True)
    assert isinstance(check(source, Deterministic, checkers=registry), Refuted)
    assert isinstance(check(source, Complete, checkers=registry), Refuted)
    reachable = check(source, Deterministic.within(Scope.REACHABLE), checkers=registry)
    assert isinstance(reachable, Proven)
    assert isinstance(check(source, Complete.within(Scope.REACHABLE), checkers=registry), Proven)
    assert calls == [1]
    with pytest.raises(ContractError):
        reachable.evidence.verify(Evaluation().snapshot(source), Deterministic)
    parts = partition(
        FinitePredicate.algebra(alphabet.type, Evaluation()),
        (FinitePredicate(alphabet.type, frozenset({0})), FinitePredicate(alphabet.type, frozenset({0, 1}))),
        Evaluation(),
    )
    assert {cell.predicate.indices: cell.labels for cell in parts} == {
        frozenset({0}): frozenset({0, 1}),
        frozenset({1}): frozenset({1}),
    }


def test_finite_control_does_not_imply_finite_configs_or_enumeration() -> None:
    counter = balanced()
    assert isinstance(check(counter, FiniteControl), Proven)
    assert isinstance(check(counter, FiniteConfigurations), Refuted)
    assert isinstance(check(counter, FiniteConfigurations.within(Scope.REACHABLE)), Unknown)
    assert isinstance(check(counter, Deterministic), Unknown)
    assert finite_labels(Evaluation().snapshot(counter)) is None


def test_finiteness_uses_the_completed_analysis_scope_and_is_shared() -> None:
    source = bounded(0)
    snapshot = Evaluation().snapshot(source)
    calls: list[int] = []

    @dataclass(frozen=True)
    class Reached:
        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[str]]:
            calls.append(1)
            algebra = FinitePredicate.algebra(source.input_domain.type, evaluation)
            # Exactly the reachable complete config (location 0, counter 0).
            graph = LabelGraph(algebra, 0, ((),), ((),))
            return replace(graph, scope=Scope.REACHABLE)

    registry = Checkers()
    install_label_checkers(
        registry,
        Capability(DefinitionKey("tests", "reachable-labels"), lambda s: Reached() if s is snapshot else None),
        trusted=True,
    )
    assert isinstance(check(source, FiniteConfigurations), Refuted)
    for property_ in (FiniteControl, FiniteConfigurations, Deterministic):
        assert isinstance(check(source, property_, checkers=registry), Unknown)
        proof = check(source, property_.within(Scope.REACHABLE), checkers=registry)
        assert isinstance(proof, Proven)
        proof.evidence.verify(snapshot, property_.within(Scope.REACHABLE))
        with pytest.raises(ContractError):
            proof.evidence.verify(snapshot, property_)
    assert calls == [1, 1]  # Extent and partition are independently cached across requests.

    @dataclass(frozen=True)
    class Unavailable:
        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[str]]:
            evaluation.consume(operations=1)
            raise MissingImplementation("Complete configs cannot be enumerated.")

    registry = Checkers()
    install_label_checkers(
        registry,
        Capability(DefinitionKey("tests", "unavailable-labels"), lambda _s: Unavailable()),
        trusted=True,
    )
    for scope in Scope:
        assert isinstance(check(source, FiniteConfigurations.within(scope), checkers=registry), Unknown)


@pytest.mark.parametrize("scope", tuple(Scope))
def test_finite_extent_needs_no_predicate_decision_procedures(scope: Scope) -> None:
    source = bounded(0)
    reads: list[int] = []

    @dataclass(frozen=True)
    class Graph:
        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[str]]:
            reads.append(1)
            algebra = replace(
                FinitePredicate.algebra(source.input_domain.type, evaluation),
                intersection=None,
                difference=None,
                is_empty=None,
                laws=frozenset(),
                witness=None,
            )
            return LabelGraph(algebra, 0, (((algebra.universe, 0),),), ((),), scope)

    checks = Checkers()
    install_label_checkers(checks, Capability(DefinitionKey("tests", "extent-only"), lambda _: Graph()), trusted=True)
    request = Evaluation()
    for claim in (FiniteConfigurations, FiniteControl):
        assert isinstance(checks.evaluate(source, claim.within(Scope.REACHABLE), request), Proven)
        result = checks.evaluate(source, claim, request)
        assert isinstance(result, Proven if scope is Scope.ALL_CONFIGS else Unknown)
    assert reads == [1]
    for claim in (Deterministic, Complete):
        assert isinstance(checks.evaluate(source, claim.within(Scope.REACHABLE), request), Unknown)
    assert reads == [1]  # Extent and partition attempts reuse this request's validated graph.
    assert isinstance(checks.evaluate(source, FiniteConfigurations.within(Scope.REACHABLE), Evaluation()), Proven)
    assert reads == [1]


@pytest.mark.parametrize("available", (False, True))
def test_label_witnesses_are_requested_only_for_explanation(alphabet: FiniteSymbols[str], available: bool) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, input=b.symbol(alphabet.symbols[0]), target=q)
        b.transition(source=q, input=b.symbol(alphabet.symbols[0]), target=r)
        source = b.finish()
    provider = finite_labels(Evaluation().snapshot(source))
    assert provider is not None
    calls: list[int] = []

    def witness(_predicate: FinitePredicate[object], evaluation: Evaluation) -> int:
        calls.append(1)
        evaluation.consume(operations=1, bytes=1024)
        return 0

    @dataclass(frozen=True)
    class Graph:
        inner: LabelSource[FinitePredicate[object]]

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            graph = self.inner.graph(evaluation)
            return replace(graph, algebra=replace(graph.algebra, witness=witness if available else None))

    checks = Checkers()
    install_label_checkers(
        checks, Capability(DefinitionKey("tests", "deferred-witness"), lambda _: Graph(provider)), trusted=True
    )
    assert isinstance(check(source, FiniteConfigurations, checkers=checks), Proven)
    result = check(source, Deterministic, checkers=checks)
    assert isinstance(result, Refuted) and isinstance(result.counterexample, LabelConflict)
    assert calls == []
    assert result.counterexample.targets == (0, 1)
    if not available:
        with pytest.raises(MissingImplementation, match="representative"):
            result.counterexample.witness(Evaluation())
        assert check(source, Deterministic, checkers=checks) is result
        return
    with pytest.raises(ResourceLimit):
        result.counterexample.witness(Evaluation(ResourceBudget(max_bytes=100)))
    assert check(source, Deterministic, checkers=checks) is result
    assert result.counterexample.witness(Evaluation()) == 0
    assert calls == [1, 1]


def test_finite_extent_rejects_invalid_complete_config_references(acceptor: ExistentialAcceptor[str]) -> None:
    provider = finite_labels(Evaluation().snapshot(acceptor))
    assert provider is not None

    @dataclass(frozen=True)
    class Graph:
        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            graph = provider.graph(evaluation)
            return replace(graph, initial=len(graph.rows))

    checks = Checkers()
    install_label_checkers(
        checks, Capability(DefinitionKey("tests", "invalid-extent"), lambda _: Graph()), trusted=True
    )
    with pytest.raises(ContractError, match="enumeration"):
        check(acceptor, FiniteConfigurations, checkers=checks)


def test_checker_fallback_trust_and_ambiguity(acceptor: ExistentialAcceptor[str]) -> None:
    registry = Checkers()
    slow = Checker(DefinitionKey("tests", "fallback"), Deterministic, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN))

    def unknown_inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        return Assessment(Verdict.UNKNOWN, "No decision procedure.")

    unknown = replace(
        slow,
        definition=DefinitionKey("tests", "unknown"),
        priority=5,
        inspect=unknown_inspect,
    )
    registry.register(unknown, trusted=True)
    registry.register(slow, trusted=True)
    assert isinstance(check(acceptor, Deterministic, checkers=registry), Proven)
    registry.register(replace(slow, definition=DefinitionKey("tests", "untrusted")))
    assert isinstance(check(acceptor, Deterministic, checkers=registry), Proven)
    registry.register(replace(slow, definition=DefinitionKey("tests", "ambiguous")), trusted=True)
    with pytest.raises(ContractError, match="Ambiguous"):
        check(acceptor, Deterministic, checkers=registry)


@pytest.mark.parametrize("capability", (False, True))
@pytest.mark.parametrize("refuted", (False, True))
def test_conclusive_checker_does_not_resolve_lower_priorities(
    acceptor: ExistentialAcceptor[str], capability: bool, refuted: bool
) -> None:
    registry = Checkers()
    install_standard_checkers(registry)
    source = balanced() if refuted else acceptor
    property_ = FiniteConfigurations if refuted else FiniteControl
    attempts: list[str] = []

    def unavailable(_snapshot: Snapshot[object]) -> bool:
        attempts.append("optional")
        raise MissingImplementation("Optional provider is unavailable.")

    registry.register(
        Checker(
            DefinitionKey("tests", "optional-checker"),
            property_,
            STAGE,
            lambda _s, _e: Assessment(Verdict.UNKNOWN),
            supports=(lambda _: True) if capability else unavailable,
            priority=-100,
            capabilities=(Capability(DefinitionKey("tests", "optional-provider"), unavailable),) if capability else (),
        ),
        trusted=True,
    )
    # Both fresh analysis and its cached result leave irrelevant providers alone.
    for _ in range(2):
        assert isinstance(registry.evaluate(source, property_, Evaluation()), Refuted if refuted else Proven)
    assert attempts == []


@pytest.mark.parametrize("capability", (False, True))
@pytest.mark.parametrize("priority", (0, 10))
def test_unavailable_applicability_excludes_only_its_checker(
    acceptor: ExistentialAcceptor[str], capability: bool, priority: int
) -> None:
    registry = Checkers()
    attempts: list[str] = []

    def unavailable(_snapshot: Snapshot[object]) -> bool:
        attempts.append("optional")
        raise MissingImplementation("Optional provider is unavailable.")

    optional = Checker(
        DefinitionKey("tests", "optional-checker"),
        FiniteControl,
        STAGE,
        lambda _s, _e: pytest.fail("Unavailable checker must not inspect or issue evidence."),
        supports=(lambda _: True) if capability else unavailable,
        priority=priority,
        capabilities=(Capability(DefinitionKey("tests", "optional-provider"), unavailable),) if capability else (),
    )
    registry.register(optional, trusted=True)
    request = Evaluation()
    unresolved = registry.evaluate(acceptor, FiniteControl, request)
    assert isinstance(unresolved, Unknown) and unresolved.cause is UnknownCause.UNSUPPORTED
    assert "Optional provider" in unresolved.reason
    assert any(
        diagnostic.code == "inconclusive-checker"
        and dict(diagnostic.details).get("checker") == str(optional.definition)
        for diagnostic in request.diagnostics
    )
    assert registry.known(request.snapshot(acceptor), FiniteControl, request) is None

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        attempts.append("inspect")
        return Assessment(Verdict.PROVEN)

    registry.register(Checker(DefinitionKey("tests", "available-checker"), FiniteControl, STAGE, inspect), trusted=True)
    assert isinstance(registry.evaluate(acceptor, FiniteControl, request), Proven)
    assert attempts == ["optional", "optional", "inspect"]


@pytest.mark.parametrize("capability", (False, True))
def test_checker_applicability_contract_failure_does_not_fall_back(
    acceptor: ExistentialAcceptor[str], capability: bool
) -> None:
    registry = Checkers()

    def invalid(_snapshot: Snapshot[object]) -> bool:
        raise ContractError("Invalid provider contract.")

    first = Checker(
        DefinitionKey("tests", "invalid-provider"),
        FiniteControl,
        STAGE,
        lambda _s, _e: pytest.fail("Invalid provider must not be used."),
        supports=(lambda _: True) if capability else invalid,
        priority=10,
        capabilities=(Capability(DefinitionKey("tests", "invalid-capability"), invalid),) if capability else (),
    )
    registry.register(first, trusted=True)
    registry.register(
        Checker(DefinitionKey("tests", "fallback"), FiniteControl, STAGE, first.inspect),
        trusted=True,
    )
    request = Evaluation()
    with pytest.raises(ContractError, match="Invalid provider contract"):
        registry.evaluate(acceptor, FiniteControl, request)
    assert registry.known(request.snapshot(acceptor), FiniteControl, request) is None


def test_nonboolean_analysis_rejects_mutable_results_and_definition_changes(acceptor: ExistentialAcceptor[str]) -> None:
    registry = Checkers()
    snapshot = Evaluation().snapshot(acceptor)

    def mutable(_snapshot: Snapshot[object], _options: Attributes, _evaluation: Evaluation) -> list[int]:
        return [1]

    bad = Analysis(DefinitionKey("tests", "mutable-analysis"), STAGE, mutable)
    with pytest.raises(ContractError, match="Mutable"):
        registry.analyze(bad, snapshot, Evaluation())

    def other(_snapshot: Snapshot[object], _options: Attributes, _evaluation: Evaluation) -> list[int]:
        return [2]

    with pytest.raises(ContractError, match="cannot change"):
        registry.analyze(replace(bad, compute=other), snapshot, Evaluation())


def test_product_proof_records_exact_multiple_premises(acceptor: ExistentialAcceptor[str]) -> None:
    registry = Checkers()
    install_checkers(registry)
    other = determinize(acceptor.ir)
    target = product(acceptor.ir, other)
    evaluation = Evaluation()
    result = registry.derive(PRODUCT_DETERMINISM, (acceptor.ir, other), target, evaluation)
    assert isinstance(result, Proven)
    assert result.evidence.premises == (evaluation.snapshot(acceptor).identity, evaluation.snapshot(other).identity)
    assert check(target, Deterministic, checkers=registry) is result
    assert isinstance(check(target, FiniteConfigurations, checkers=registry), Proven)
    assert finite_labels(evaluation.snapshot(target)) is None
    graph, _ = FINITE_ENUMERATION.require(evaluation.snapshot(target)).read(evaluation)
    assert graph.scope is Scope.REACHABLE
    wrong = product(other, other)
    assert isinstance(registry.derive(PRODUCT_DETERMINISM, (acceptor.ir, other), wrong, Evaluation()), Unknown)


def test_path_aggregation_keeps_multiplicity_and_its_observation(alphabet: FiniteSymbols[str]) -> None:
    assert BOOLEAN.aggregate((True, True), Evaluation()) is True
    assert NATURAL.aggregate((1, 1), Evaluation()) == 2
    with pytest.raises(MissingImplementation, match="laws"):
        NATURAL.require(IDEMPOTENT_ADD)
    parallel = CountingRelation(alphabet.type, 0, (0, 3), ((WeightedArc(0, 1, 2), WeightedArc(0, 1, 2)), ()))
    deduplicated = replace(parallel, rows=((WeightedArc(0, 1, 2),), ()))
    before, after = MachineIR.from_relation(parallel), MachineIR.from_relation(deduplicated)
    assert parallel.weight((0,), Evaluation()) == 12
    assert deduplicated.weight((0,), Evaluation()) == 6
    assert not isinstance(check(before, Deterministic), Proven)
    with pytest.raises(ContractError, match="Boolean acceptance"):
        determinize(before)
    assert before.observation is not None and after.observation is not None
    binding = SemanticMapping.preserve(WEIGHTED_RELATION).bind(before.observation, after.observation)
    comparison = compare_observations(
        binding,
        ((), (0,), (1,)),
        lambda word: parallel.weight(_indices(word), Evaluation()),
        lambda word: deduplicated.weight(_indices(word), Evaluation()),
        source_result=NATURAL_RESULT,
    )
    assert comparison.mismatch is not None and comparison.mismatch.expected == 12


def _indices(value: object) -> tuple[int, ...]:
    from typing import cast

    return cast(tuple[int, ...], value)
