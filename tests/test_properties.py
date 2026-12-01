"""Evidence belongs to a snapshot, and only explicitly trusted checkers may issue it."""

from dataclasses import dataclass, replace
from typing import assert_type

import pytest

from naughtynodes import automata, compiler
from naughtynodes._native import AcceptorStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.execution import Execution
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import (
    Evaluation,
    LegalizationContract,
    OptimizationContract,
    Ref,
    ResourceBudget,
)
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.opt import minimize
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Certificate,
    CertificateVerifier,
    Checker,
    Checkers,
    CheckResult,
    Derivation,
    Determinism,
    Deterministic,
    EpsilonFree,
    Evidence,
    FiniteConfigurations,
    FiniteControl,
    Premise,
    Proven,
    Refuted,
    Scope,
    Transformation,
    Unknown,
    Verdict,
    check,
    require,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.target_contracts import Support, SupportReport
from naughtynodes.transition import MachineSchema


def test_missing_and_untrusted_checkers_are_unknown(acceptor: ExistentialAcceptor[str]) -> None:
    assert isinstance(check(acceptor, Deterministic, checkers=Checkers()), Unknown)
    assert isinstance(check(acceptor, Deterministic), Proven)
    untrusted = Checkers()
    untrusted.register(
        Checker(
            DefinitionKey("tests", "untrusted"),
            Deterministic,
            STAGE,
            lambda snapshot, evaluation: Assessment(Verdict.PROVEN),
        )
    )
    result = check(acceptor, Deterministic, checkers=untrusted)
    assert isinstance(result, Unknown)
    assert "not trusted" in result.reason
    with pytest.raises(ContractError, match="trusted checker"):
        Evidence[Determinism]()


def test_evidence_is_bound_to_an_exact_snapshot(
    acceptor: ExistentialAcceptor[str], alphabet: FiniteSymbols[str], checkers: Checkers
) -> None:
    result = check(acceptor, Deterministic, checkers=checkers)
    assert_type(result, CheckResult[Determinism])
    assert isinstance(result, Proven)
    epsilon = check(acceptor, EpsilonFree)
    assert isinstance(epsilon, Proven)
    finite = check(acceptor, FiniteConfigurations)
    assert isinstance(finite, Proven)
    view = DFA[str].view(acceptor, proofs=(result.evidence, finite.evidence, epsilon.evidence))
    assert_type(view, DFA[str])
    assert view.ir is acceptor.ir
    assert isinstance(compiler.lower(view, to=EncodedIR), EncodedIR)
    assert_type(automata.product(view, acceptor), ExistentialAcceptor[str])
    with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
        state = builder.state()
        builder.set_initial(state)
        other = builder.finish()
    with pytest.raises(ContractError, match="this snapshot"):
        DFA[str].view(other, proofs=(result.evidence, finite.evidence, epsilon.evidence))


@pytest.mark.parametrize("cache_size", (0, 1))
def test_dfa_retains_explicit_finite_evidence_independently_of_the_registry_cache(
    acceptor: ExistentialAcceptor[str], cache_size: int
) -> None:
    checks = Checkers(cache_size=cache_size)
    definition = DefinitionKey("tests.view", "finite-certificate")

    def verify(snapshot: Snapshot[object], size: int, evaluation: Evaluation) -> Assessment:
        evaluation.consume(operations=1)
        body = snapshot.body
        valid = (
            isinstance(body, MachineBody)
            and isinstance(body.relation, FiniteRelation)
            and isinstance(body.relation.storage, AcceptorStorage)
            and body.relation.storage.state_count == size
        )
        return Assessment(Verdict.PROVEN if valid else Verdict.UNKNOWN)

    checks.register_verifier(CertificateVerifier(definition, FiniteConfigurations, STAGE, verify), trusted=True)
    before = Evaluation().snapshot(acceptor)
    deterministic = check(acceptor, Deterministic)
    epsilon = check(acceptor, EpsilonFree)
    assert isinstance(epsilon, Proven)
    assert isinstance(deterministic, Proven)
    finite = checks.verify_certificate(
        definition, before, Certificate(before.identity, FiniteConfigurations, acceptor.ir.observation, 1), Evaluation()
    )
    assert isinstance(finite, Proven)
    # This runtime intentionally has only the verifier, not a finite-config checker.
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), checkers=checks, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.view", "accept"), MachineIR, acceptance_kernels())
    source = replace(acceptor, runtime=runtime)
    first = DFA[str].view(source, proofs=(deterministic.evidence, finite.evidence, epsilon.evidence))
    other = Evaluation().snapshot(MachineIR.from_relation(before.body.relation))
    checks.verify_certificate(
        definition, other, Certificate(other.identity, FiniteConfigurations, source.ir.observation, 1), Evaluation()
    )
    assert checks.known(before, FiniteConfigurations) is None
    assert isinstance(checks.evaluate(source, FiniteConfigurations, Evaluation()), Unknown)
    finite.evidence.verify(before, FiniteConfigurations)
    second = DFA[str].view(source, proofs=(deterministic.evidence, finite.evidence, epsilon.evidence))
    assert finite.evidence in first.proofs and first.proofs == second.proofs
    assert second.runtime is runtime and second.ir is source.ir
    assert first.accepts(("0", "1")) and second.accepts(("0", "1"))

    class FiniteBackend:
        legalization = LegalizationContract(
            DefinitionKey("tests.view", "finite-artifact"), (STAGE,), ENCODED, SemanticMapping.preserve(LANGUAGE)
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(Support.REQUIRES_PROPERTIES, requires=(FiniteConfigurations, Deterministic))

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            return from_machine.lower(source, checkers=checks)

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> str:
            evaluation.snapshot(target)
            return "artifact"

    pipeline = Compiler(planner=Planner(), checkers=checks)
    assert pipeline.compile(first, target=FiniteBackend()) == "artifact"
    # Passing just the representation does not silently adopt proofs from a prior request.
    with pytest.raises(PreconditionError):
        pipeline.compile(first.ir, target=FiniteBackend())
    request = Evaluation()
    checks.adopt_view(first, request)
    assert pipeline.compile(first.ir, target=FiniteBackend(), evaluation=request) == "artifact"
    assert checks.known(before, FiniteConfigurations, request) is not None
    with pytest.raises(ContractError, match="snapshot"):
        checks.adopt(other, finite.evidence, request)
    # Scope is part of the property; all-config evidence is not silently relabelled as reachable evidence.
    with pytest.raises(PreconditionError):
        require(first.ir, FiniteConfigurations.within(Scope.REACHABLE), checks, request)

    def copy(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))

    transform = Transformation(
        OptimizationContract(
            DefinitionKey("tests.view", "copy"),
            (STAGE,),
            STAGE,
            preserves=frozenset({FiniteConfigurations.definition}),
            semantic_mapping=SemanticMapping.preserve(LANGUAGE),
        ),
        copy,
        requires=(FiniteConfigurations,),
    )
    after = checks.apply(transform, first.ir, request, lambda _: None, trusted=True)
    after_ir = MachineIR(Ref.ready(after.context, after.stage, after, lambda _: None), first.ir.schema)
    require(after_ir, FiniteConfigurations, checks, request)
    assert after.identity != before.identity
    assert checks.known(after, FiniteConfigurations) is not None
    untrusted = checks.apply(transform, first.ir, request, lambda _: None)
    untrusted_ir = MachineIR(Ref.ready(untrusted.context, untrusted.stage, untrusted, lambda _: None), first.ir.schema)
    with pytest.raises(PreconditionError):
        require(untrusted_ir, FiniteConfigurations, checks, request)

    from_machine.install_derivations(checks)
    encoded = from_machine.lower(first.ir, checkers=checks)
    require(encoded, FiniteConfigurations, checks, request)
    connected = checks.known(request.snapshot(encoded), FiniteConfigurations, request)
    assert connected is not None and connected.evidence.premises == (before.identity,)


def test_dfa_checks_finite_evidence_subject_and_scope(acceptor: ExistentialAcceptor[str]) -> None:
    deterministic = check(acceptor, Deterministic)
    epsilon = check(acceptor, EpsilonFree)
    assert isinstance(epsilon, Proven)
    assert isinstance(deterministic, Proven)
    other = ExistentialAcceptor(
        acceptor.input_domain, MachineIR.from_relation(Evaluation().snapshot(acceptor).body.relation)
    )
    for source, property_ in ((other, FiniteConfigurations), (acceptor, FiniteConfigurations.within(Scope.REACHABLE))):
        finite = check(source, property_)
        assert isinstance(finite, Proven)
        with pytest.raises(ContractError, match="snapshot and property"):
            DFA[str].view(acceptor, proofs=(deterministic.evidence, finite.evidence, epsilon.evidence))


def test_refutation_and_unknown_block_optimization(
    alphabet: FiniteSymbols[str], acceptor: ExistentialAcceptor[str], checkers: Checkers
) -> None:
    pending = minimize(acceptor.ir, checkers=Checkers())
    with pytest.raises(PreconditionError, match="not proven"):
        Evaluation().snapshot(pending)
    with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
        state = builder.state()
        builder.set_initial(state)
        builder.transition(source=state, input=None, target=state)
        ambiguous = builder.finish()
    assert isinstance(check(ambiguous, Deterministic, checkers=checkers), Refuted)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(minimize(ambiguous.ir, checkers=checkers))
    minimized = minimize(acceptor.ir, checkers=checkers)
    assert ExistentialAcceptor(alphabet, minimized).accepts(("0", "1"))


def test_budget_unknown_is_not_reused_for_a_larger_budget(
    acceptor: ExistentialAcceptor[str], checkers: Checkers
) -> None:
    limited = check(acceptor, Deterministic, checkers=checkers, budget=ResourceBudget(max_operations=0))
    assert isinstance(limited, Unknown)
    assert isinstance(check(acceptor, Deterministic, checkers=checkers), Proven)


def test_checker_returned_evidence_is_bound_and_requires_host_trust(acceptor: ExistentialAcceptor[str]) -> None:
    proof = check(acceptor, Deterministic)
    assert isinstance(proof, Proven)
    registry = Checkers(cache_size=0)
    declaration = Checker(DefinitionKey("tests", "retained-proof"), Deterministic, STAGE, lambda _s, _e: proof)
    registry.register(declaration, trusted=True)
    assert registry.evaluate(acceptor, Deterministic, Evaluation()) is proof
    assert isinstance(acceptor.input_domain, FiniteSymbols)
    with ExistentialAcceptor.builder(input_domain=acceptor.input_domain) as b:
        b.set_initial(b.state())
        different = b.finish()
    with pytest.raises(ContractError, match="snapshot"):
        registry.evaluate(different, Deterministic, Evaluation())
    untrusted = Checkers(cache_size=0)
    untrusted.register(declaration)
    assert isinstance(untrusted.evaluate(acceptor, Deterministic, Evaluation()), Unknown)


def test_same_stage_derivations_validate_declared_observations_before_issuing_evidence() -> None:
    @dataclass(frozen=True)
    class Relation:
        schema: MachineSchema

    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    assert schema.observation is not None
    source = MachineIR.from_relation(Relation(schema))
    target = MachineIR.from_relation(Relation(schema))
    incompatible = MachineIR.from_relation(
        Relation(replace(schema, observation=replace(schema.observation, parameters=(("mode", "other"),))))
    )
    checks = Checkers()
    checks.register(
        Checker(
            DefinitionKey("tests.derivations", "finite"),
            FiniteControl,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    validated: list[bool] = []

    def validate(*_: object) -> bool:
        validated.append(True)
        return True

    key = DefinitionKey("tests.derivations", "same-stage")
    checks.register_derivation(
        Derivation(
            key,
            FiniteControl,
            STAGE,
            (Premise(STAGE, (FiniteControl,), mapping=SemanticMapping.preserve(LANGUAGE)),),
            validate,
        ),
        trusted=True,
    )
    with pytest.raises(ContractError, match="parameters"):
        checks.derive(key, (source,), incompatible, Evaluation())
    assert not validated and checks.known(Evaluation().snapshot(incompatible), FiniteControl) is None
    proof = checks.derive(key, (source,), target, Evaluation())
    assert isinstance(proof, Proven) and validated == [True]
    proof.evidence.verify(Evaluation().snapshot(target), FiniteControl)

    # A structural same-stage derivation may deliberately omit observation transport.
    structural = DefinitionKey("tests.derivations", "structural")
    checks.register_derivation(
        Derivation(structural, FiniteControl, STAGE, (Premise(STAGE, (FiniteControl,)),), validate), trusted=True
    )
    assert isinstance(checks.derive(structural, (source,), incompatible, Evaluation()), Proven)
