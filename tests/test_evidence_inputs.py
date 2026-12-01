"""Views retain exact input evidence across deferred operations, independently of caches."""

from dataclasses import replace

import pytest

from naughtynodes import automata
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Checkers,
    Deterministic,
    EpsilonFree,
    FiniteConfigurations,
    Passes,
    Proven,
    Scope,
    Transformation,
    Unknown,
    UnknownCause,
    check,
    require,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT


@pytest.fixture
def view(acceptor: ExistentialAcceptor[str]) -> DFA[str]:
    deterministic, finite = check(acceptor, Deterministic), check(acceptor, FiniteConfigurations)
    assert isinstance(deterministic, Proven) and isinstance(finite, Proven)
    epsilon = check(acceptor, EpsilonFree)
    assert isinstance(epsilon, Proven)
    checks = Checkers(cache_size=0)
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), checkers=checks, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.evidence-inputs", "accept"), MachineIR, acceptance_kernels())
    return DFA[str].view(
        replace(acceptor, runtime=runtime), proofs=(deterministic.evidence, finite.evidence, epsilon.evidence)
    )


def test_minimize_uses_retained_view_evidence_with_an_independent_registry(view: DFA[str]) -> None:
    assert view.runtime is not None
    checks = view.runtime.checkers
    assert view.accepts(("0", "1"))
    with pytest.raises((MissingImplementation, PreconditionError)):
        automata.minimize(ExistentialAcceptor(view.input_domain, view.ir, runtime=view.runtime)).accepts(("0", "1"))
    for registry in (checks, Checkers(cache_size=0)):
        planned = automata.minimize(view, checkers=registry)
        assert not planned.ir.reference.cached
        request = Evaluation()
        assert planned.accepts(("0", "1"), evaluation=request)
        before, after = request.snapshot(view), request.snapshot(planned)
        assert before.identity != after.identity
        assert registry.known(before, Deterministic, request) is not None
        # Only the transformation's declared preservation transfers a proof.
        require(planned, Deterministic, registry, request)
        assert registry.known(after, Deterministic) is not None
        assert registry.known(before, Deterministic, Evaluation()) is None
        assert planned.accepts(())  # Completed calls remain reusable in another request.


@pytest.mark.parametrize("warm", (False, True))
def test_preserved_proofs_survive_completed_call_reuse(view: DFA[str], warm: bool) -> None:
    first = automata.minimize(view)
    if warm:
        assert first.accepts(("0", "1"))
    second = automata.minimize(first)
    assert second.accepts(("0", "1"))
    assert view.runtime is not None
    checks = Checkers(cache_size=0)
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), checkers=checks, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.evidence-inputs", "fresh-accept"), MachineIR, acceptance_kernels())
    retained = replace(first, runtime=runtime)
    # This registry has no checker and no adopted input proofs. The completed
    # result itself retains the fact issued by the earlier trusted pass.
    proof = checks.evaluate(retained, Deterministic, Evaluation())
    assert isinstance(proof, Proven)
    assert proof.evidence.premises == (Evaluation().snapshot(view).identity,)
    assert automata.minimize(retained).accepts(("0", "1"))


def test_determinize_and_product_retain_proofs_for_their_actual_inputs(view: DFA[str]) -> None:
    assert view.runtime is not None
    checks = view.runtime.checkers
    copied = ExistentialAcceptor(
        view.input_domain, MachineIR.from_relation(Evaluation().snapshot(view).body.relation), runtime=view.runtime
    )
    deterministic, finite = check(copied, Deterministic), check(copied, FiniteConfigurations)
    assert isinstance(deterministic, Proven) and isinstance(finite, Proven)
    epsilon = check(copied, EpsilonFree)
    assert isinstance(epsilon, Proven)
    other = DFA[str].view(copied, proofs=(deterministic.evidence, finite.evidence, epsilon.evidence))
    for planned, inputs in (
        (automata.determinize(view), (view,)),
        (automata.product(view, other), (view, other)),
    ):
        assert not planned.ir.reference.cached
        request = Evaluation()
        assert planned.accepts(("0", "1"), evaluation=request)
        for source in inputs:
            require(source.ir, Deterministic, checks, request)
            require(source.ir, FiniteConfigurations, checks, request)


def test_comparison_adopts_view_evidence_in_its_request_and_preserves_unknown(view: DFA[str]) -> None:
    assert view.runtime is not None
    request = Evaluation()
    assert isinstance(automata.equivalent(view, view, evaluation=request), automata.Equivalent)
    require(view.ir, FiniteConfigurations, view.runtime.checkers, request)
    assert isinstance(
        automata.equivalent(view, view, budget=ResourceBudget(max_operations=0)), automata.EquivalenceUnknown
    )


def test_bound_input_proofs_precede_semantic_obligations_and_do_not_prove_the_result(view: DFA[str]) -> None:
    checks = Checkers(cache_size=0)
    events: list[str] = []

    def run(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        events.append("run")
        return evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))

    contract = OptimizationContract(
        DefinitionKey("tests.evidence-inputs", "copy"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({FiniteConfigurations.definition})),
    )
    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, run, requires=(FiniteConfigurations,)), trusted=True)
    result = MachineIR(passes.plan(view.ir, contract.definition, lambda _: None, checkers=checks), view.ir.schema)
    retained = checks.bind_inputs(result, view)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(retained)
    assert not events and not retained.reference.cached
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(result)
    assert not events
    request = Evaluation()
    after = request.snapshot(retained)
    assert events == ["run"]
    assert checks.known(request.snapshot(view), FiniteConfigurations, request) is not None
    assert checks.known(after, FiniteConfigurations, request) is None
    assert after.identity != request.snapshot(view).identity


def test_binding_rejects_evidence_from_an_unrelated_call_input(view: DFA[str]) -> None:
    checks = Checkers(cache_size=0)
    other = ExistentialAcceptor(view.input_domain, MachineIR.from_relation(Evaluation().snapshot(view).body.relation))
    with pytest.raises(ContractError, match="declared input"):
        checks.bind_inputs(automata.determinize(other).ir, view)

    class WrongView:
        ir = view.ir
        context = view.context
        stage = view.stage

        @property
        def proofs(self) -> tuple[object, ...]:
            proof = check(other, Deterministic)
            assert isinstance(proof, Proven)
            return (proof.evidence,)

        def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
            return evaluation.snapshot(self.ir)

    pending = checks.bind_inputs(
        automata.determinize(ExistentialAcceptor(view.input_domain, view.ir, runtime=view.runtime)).ir, WrongView()
    )
    with pytest.raises(ContractError, match="this snapshot"):
        Evaluation().snapshot(pending)
    assert not pending.reference.cached


@pytest.mark.parametrize("warm", (False, True))
def test_property_query_resolves_preserved_proofs_from_lazy_plans(view: DFA[str], warm: bool) -> None:
    first = automata.minimize(view)
    second = automata.minimize(first)
    assert not first.ir.reference.cached and not second.ir.reference.cached
    if warm:
        Evaluation().snapshot(second)
    checks, request = Checkers(cache_size=0), Evaluation()
    proof = checks.evaluate(second, Deterministic, request)
    assert isinstance(proof, Proven)
    after = request.snapshot(second)
    proof.evidence.verify(after, Deterministic)
    assert proof.evidence.premises == (request.snapshot(first).identity,)
    assert first.ir.reference.cached and second.ir.reference.cached
    assert isinstance(Checkers(cache_size=0).evaluate(second, Deterministic, Evaluation()), Proven)
    # Retained facts still require the exact scope and subject.
    assert isinstance(checks.evaluate(second, Deterministic.within(Scope.REACHABLE), request), Unknown)
    assert isinstance(checks.evaluate(second, replace(Deterministic, parameters=(("option", 1),)), request), Unknown)
    assert checks.known(request.snapshot(view), Deterministic, request) is None
    assert request.usage.operations > 0 and request.usage.bytes > 0


def test_property_query_retries_unfinished_preservation_with_the_same_request(view: DFA[str]) -> None:
    planned = automata.minimize(view)
    checks, request = Checkers(cache_size=0), Evaluation()
    with request.allowance(ResourceBudget(max_bytes=0)):
        result = checks.evaluate(planned, Deterministic, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert planned.ir.reference.peek() is None
    assert checks.known(request.snapshot(view), Deterministic, request) is None
    proof = checks.evaluate(planned, Deterministic, request)
    assert isinstance(proof, Proven)
    proof.evidence.verify(request.snapshot(planned), Deterministic)


@pytest.mark.parametrize("trusted,retained,preserved", ((False, True, True), (True, False, True), (True, True, False)))
def test_property_queries_cannot_turn_preservation_declarations_into_evidence(
    view: DFA[str], trusted: bool, retained: bool, preserved: bool
) -> None:
    producer, consumer = Checkers(cache_size=0), Checkers(cache_size=0)
    calls: list[Snapshot[MachineBody]] = []

    def copy(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        after = evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))
        calls.append(after)
        return after

    contract = OptimizationContract(
        DefinitionKey("tests.evidence-inputs", "conditional-preservation"),
        (STAGE,),
        STAGE,
        preserves=frozenset({Deterministic.definition}) if preserved else frozenset(),
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )
    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, copy), trusted=trusted)
    result = MachineIR(passes.plan(view.ir, contract.definition, lambda _: None, checkers=producer), view.ir.schema)
    if retained:
        result = producer.bind_inputs(result, view)
    request = Evaluation()
    proof = consumer.evaluate(result, Deterministic, request)
    assert isinstance(proof, Unknown) and proof.cause is UnknownCause.UNSUPPORTED
    assert len(calls) == 1 and request.snapshot(result) is calls[0]
    assert consumer.known(calls[0], Deterministic, request) is None
    assert producer.known(calls[0], Deterministic, request) is None


@pytest.mark.parametrize("phase", ("prerequisite", "execution", "validation"))
def test_property_query_cannot_publish_evidence_from_a_failed_transformation(view: DFA[str], phase: str) -> None:
    producer, consumer = Checkers(cache_size=0), Checkers(cache_size=0)
    completed: list[Snapshot[MachineBody]] = []
    invalid = ContractError("Transformation result failed validation.")

    def copy(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        evaluation.consume(operations=7, bytes=16)
        after = evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))
        completed.append(after)
        if phase == "execution":
            with evaluation.allowance(ResourceBudget(max_bytes=0)):
                evaluation.consume(bytes=8)
        return after

    def validate(_snapshot: Snapshot[MachineBody]) -> None:
        if phase == "validation":
            raise invalid

    contract = OptimizationContract(
        DefinitionKey("tests.evidence-inputs", "failed-preservation"),
        (STAGE,),
        STAGE,
        preserves=frozenset({Deterministic.definition}),
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({Deterministic.definition})),
    )
    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, copy, requires=(Deterministic,)), trusted=True)
    result = MachineIR(passes.plan(view.ir, contract.definition, validate, checkers=producer), view.ir.schema)
    if phase != "prerequisite":
        result = producer.bind_inputs(result, view)
    request = Evaluation()
    if phase == "execution":
        proof = consumer.evaluate(result, Deterministic, request)
        assert isinstance(proof, Unknown) and proof.cause is UnknownCause.RESOURCE_LIMIT
    else:
        with pytest.raises(PreconditionError if phase == "prerequisite" else ContractError) as error:
            consumer.evaluate(result, Deterministic, request)
        if phase == "validation":
            assert error.value is invalid
    assert result.reference.peek() is None
    assert len(completed) == (0 if phase == "prerequisite" else 1)
    for snapshot in completed:
        assert producer.known(snapshot, Deterministic, request) is None
        assert consumer.known(snapshot, Deterministic, request) is None
    assert request.usage.operations > 0 and request.usage.bytes > 0
