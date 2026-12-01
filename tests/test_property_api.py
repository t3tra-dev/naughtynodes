"""Typed user-facing checks, relation adapters and verifier binding share the core contracts."""

from collections.abc import Hashable
from dataclasses import replace
from typing import assert_type

import pytest
from nn_demo.symbolic import IntervalLabels, IntervalRelation, Intervals, SymbolicBuilder
from tests.test_config_bounds import bounded
from tests.test_graph_properties import machine
from tests.test_output_properties import branching

from naughtynodes import machine as machine_api
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.foundation.ir import Snapshot, Stage, Transaction
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import ConfigBounds, validate_bounds
from naughtynodes.machine.labels import LabelSource, install_label_checkers
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import (
    DFA,
    CompleteDFA,
    ExistentialAcceptor,
    FunctionalWordTransducer,
    ModelCheck,
    WeightedTransducer,
)
from naughtynodes.properties import (
    Assessment,
    CertificateVerifier,
    Checker,
    Checkers,
    Deterministic,
    Enumerable,
    EpsilonFree,
    FiniteConfigurations,
    Functional,
    Proven,
    Refuted,
    Scope,
    Sequential,
    Unambiguous,
    Unknown,
    UnknownCause,
    Verdict,
)


class SequentialWords[I: Hashable, O: Hashable](FunctionalWordTransducer[I, O], requires=(Sequential, Functional)):
    pass


class UniqueWeights[I: Hashable, O: Hashable](WeightedTransducer[I, O], requires=(Functional, Unambiguous)):
    pass


def test_model_check_reuses_exact_input_proofs_and_keeps_static_result_type() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    request = Evaluation()
    report = DFA[str].check(source, evaluation=request)
    assert_type(report, ModelCheck[DFA[str]])
    view = report.require()
    assert_type(view, DFA[str])
    assert view.ir is source.ir and view.runtime is source.runtime
    assert all(isinstance(result, Proven) for result in report.outcomes)
    assert view.accepts("a") and not view.accepts("aa")
    independent = DFA[str].check(view, checkers=Checkers(cache_size=0)).require()
    assert independent.ir is source.ir
    assert {proof.property for proof in independent.proofs} == DFA.requires
    # An explicitly empty host must not fall back to the standard checker registry.
    unknown = DFA[str].check(source, checkers=Checkers())
    assert all(isinstance(result, Unknown) for result in unknown.outcomes)
    with pytest.raises(PreconditionError):
        unknown.require()
    with pytest.raises(ContractError):
        DFA[str].view(source)  # Binding remains separate from inspection.


def test_refuted_and_unknown_outcomes_do_not_trigger_preparation_or_change_the_machine() -> None:
    source = machine(((("a", 0), ("a", 1)), ()), frozenset({1}))
    before = Evaluation().snapshot(source)
    report = CompleteDFA[str].check(source)
    assert any(isinstance(result, Refuted) for result in report.outcomes)
    with pytest.raises(PreconditionError):
        report.require()
    assert Evaluation().snapshot(source) is before
    assert isinstance(Compiler(checkers=Checkers()).checkers.evaluate(source, Deterministic, Evaluation()), Refuted)


def test_model_checks_share_observation_specific_binding() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("b",)))
        b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(("a",)))
        source = b.finish()
    view = SequentialWords[str, str].check(source).require()
    assert_type(view, SequentialWords[str, str])
    assert view.ir is source.ir and view.transduce("a") == ("a", "b")
    report = UniqueWeights[str, str].check(branching(different=False))
    assert any(isinstance(result, Proven) and result.evidence.property == Functional for result in report.outcomes)
    assert any(isinstance(result, Refuted) and result.property == Unambiguous for result in report.outcomes)
    with pytest.raises(PreconditionError):
        report.require()


def test_scope_requirements_remain_distinct_and_resource_failure_stops_checks() -> None:
    source = machine(((),), frozenset({0}))
    calls: list[str] = []
    checks = Checkers()

    def run(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        calls.append("deterministic")
        evaluation.consume(operations=1000)
        return Assessment(Verdict.PROVEN)

    checks.register(Checker(DefinitionKey("tests.api", "limit"), Deterministic, STAGE, run), trusted=True)
    request = Evaluation(ResourceBudget(max_operations=100))
    report = DFA[str].check(source, checkers=checks, evaluation=request)
    assert len(report.outcomes) == 1 and isinstance(report.outcomes[0], Unknown)
    assert report.outcomes[0].cause is UnknownCause.RESOURCE_LIMIT
    assert calls == ["deterministic"] and request.usage.operations > 0
    with pytest.raises(ResourceLimit):
        report.require()
    with pytest.raises(ResourceLimit):
        DFA[str].check(source, budget=ResourceBudget(max_bytes=0))
    with pytest.raises(ContractError):
        DFA[str].check(source, budget=ResourceBudget(), evaluation=Evaluation())

    class Reachable[S: Hashable](ExistentialAcceptor[S], requires=(EpsilonFree.within(Scope.REACHABLE),)):
        pass

    reached = Reachable[str].check(source).require()
    assert all(proof.property.scope is Scope.REACHABLE for proof in reached.proofs)
    report = DFA[str].check(reached, checkers=Checkers())
    assert all(isinstance(result, Unknown) for result in report.outcomes)


def interval_provider(relation: IntervalRelation) -> LabelSource[Intervals]:
    return IntervalLabels(relation)


def test_typed_relation_factory_reuses_checkers_without_granting_trust_or_changing_stage() -> None:
    adapter = machine_api.capability(interval_provider)
    with SymbolicBuilder(Context()) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(-2, 3), target=q)
        source = b.finish()
    subject = Evaluation().snapshot(source)
    assert isinstance(adapter.require(subject), IntervalLabels)
    assert adapter.definition.name.endswith("interval_provider")
    for trusted in (False, True):
        checks = Checkers()
        install_label_checkers(checks, adapter, trusted=trusted)
        for claim in (Deterministic, FiniteConfigurations, Enumerable):
            result = checks.evaluate(source, claim, Evaluation())
            assert isinstance(result, Proven if trusted else Unknown)
    foreign = Stage(DefinitionKey("tests.api", "foreign"), MachineBody, validate=lambda _c, _b, _e: None)
    other = Transaction[MachineBody](subject.context, foreign, lambda _: None).commit(subject.body)
    assert adapter.resolve(other) is None
    finite = machine(((),), frozenset({0}))
    assert adapter.resolve(Evaluation().snapshot(finite)) is None


def test_verifier_binds_exact_payload_subject_and_scope_without_granting_authority() -> None:
    source = bounded(4)
    claim = FiniteConfigurations.within(Scope.REACHABLE)
    verifier = CertificateVerifier(DefinitionKey("tests.api", "bounds"), claim, STAGE, validate_bounds)
    proposed = ConfigBounds(((Interval(0, 4),),))
    checks = Checkers(cache_size=0)
    with pytest.raises(ContractError):
        checks.verify(source, verifier=verifier, payload=proposed)
    checks.register_verifier(verifier, trusted=True)
    result = checks.verify(source, verifier=verifier, payload=proposed)
    assert isinstance(result, Proven)
    result.evidence.verify(Evaluation().snapshot(source), claim)
    with pytest.raises(ContractError):
        result.evidence.verify(Evaluation().snapshot(source), FiniteConfigurations)
    with pytest.raises(ContractError):
        checks.verify(source, verifier=replace(verifier), payload=proposed)
    invalid = checks.verify(source, verifier=verifier, payload=ConfigBounds(((Interval(0, 0),),)))
    assert isinstance(invalid, Unknown)  # A failed candidate is not a counterexample to finiteness.
    untrusted = Checkers()
    untrusted.register_verifier(verifier)
    assert isinstance(untrusted.verify(source, verifier=verifier, payload=proposed), Unknown)
    request = Evaluation(ResourceBudget(max_operations=10))
    failed = checks.verify(source, verifier=verifier, payload=proposed, evaluation=request)
    assert isinstance(failed, Unknown) and failed.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations > 0
