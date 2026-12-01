"""Every §5.1 atom participates in exact views, transformation obligations and evidence lifetimes."""

from dataclasses import dataclass, replace

import pytest
from tests.test_graph_properties import machine

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract, Ref
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Checkers,
    Coaccessible,
    Complete,
    Deterministic,
    Enumerable,
    EpsilonFree,
    Evidence,
    FiniteAlphabet,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Passes,
    Property,
    Proven,
    Scope,
    Sequential,
    Terminating,
    Transformation,
    Unambiguous,
    Unknown,
    UnknownCause,
)
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema

# FiniteReachable is the same property atom at a different exact scope.
CLAIMS: tuple[Property[object], ...] = (
    FiniteControl,
    FiniteConfigurations,
    FiniteConfigurations.within(Scope.REACHABLE),
    FiniteAlphabet,
    Enumerable,
    Deterministic,
    Complete,
    EpsilonFree,
    Acyclic,
    Accessible,
    Coaccessible,
    Functional,
    Unambiguous,
    Sequential,
    Terminating,
)
CLAIM_IDS = tuple(f"{p.definition.name}.{p.scope.name}" for p in CLAIMS)


def source_for(claim: Property[object]) -> ExistentialAcceptor[str] | FunctionalWordTransducer[str, str]:
    domain = FiniteSymbols[str](("a", "b"))
    if claim in (Functional, Unambiguous, Sequential):
        with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
            q, r = b.state(), b.state()
            b.set_initial(q)
            b.set_final(r, output=b.word(("b",)))
            b.transition(source=q, input=b.symbol("a"), target=r, output=b.word(("a",)))
            return b.finish()
    if claim == Complete:
        return machine(((("a", 0), ("b", 0)),), frozenset({0}), domain)
    return machine(((("a", 1),), ()), frozenset({1}), domain)


def bind(
    source: ExistentialAcceptor[str] | FunctionalWordTransducer[str, str],
    claim: Property[object],
    proofs: tuple[Evidence[object], ...],
) -> ExistentialAcceptor[str] | FunctionalWordTransducer[str, str]:
    if isinstance(source, FunctionalWordTransducer):

        class Words(FunctionalWordTransducer[str, str], requires=(claim,)):
            pass

        return Words.view(source, proofs=proofs)

    class Accepted(ExistentialAcceptor[str], requires=(claim,)):
        pass

    return Accepted.view(source, proofs=proofs)


@pytest.mark.parametrize("claim", CLAIMS, ids=CLAIM_IDS)
def test_every_atom_binds_only_exact_snapshot_scope_and_parameters(claim: Property[object]) -> None:
    source, request = source_for(claim), Evaluation()
    checks = Compiler(checkers=Checkers()).checkers
    result = checks.evaluate(source, claim, request)
    assert isinstance(result, Proven)
    snapshot = request.snapshot(source)
    result.evidence.verify(snapshot, claim)
    with pytest.raises(ContractError):
        bind(source, claim, ())
    view = bind(source, claim, (result.evidence,))
    assert view.ir is source.ir and view.proofs == (result.evidence,)

    # A known fact never proves a new snapshot, even when the entire relation is shared.
    copy = MachineIR.from_relation(snapshot.body.relation)
    with pytest.raises(ContractError):
        result.evidence.verify(request.snapshot(copy), claim)
    scope = Scope.REACHABLE if claim.scope is Scope.ALL_CONFIGS else Scope.ALL_CONFIGS
    for different in (claim.within(scope), replace(claim, parameters=(("variant", 1),))):
        with pytest.raises(ContractError):
            bind(source, different, (result.evidence,))
        with pytest.raises(ContractError):
            result.evidence.verify(snapshot, different)

    if isinstance(source, FunctionalWordTransducer):
        assert isinstance(view, FunctionalWordTransducer)
        assert view.transduce(()) is None
        assert view.transduce("a") == ("a", "b")
    else:
        assert isinstance(view, ExistentialAcceptor)
        assert view.accepts("a")


@pytest.mark.parametrize("claim", CLAIMS, ids=CLAIM_IDS)
@pytest.mark.parametrize("deferred", (False, True), ids=("direct", "deferred"))
def test_every_atom_is_a_checked_precondition_and_only_explicit_preservation_transfers_it(
    claim: Property[object], deferred: bool
) -> None:
    source, request = source_for(claim), Evaluation()
    result = Compiler(checkers=Checkers()).checkers.evaluate(source, claim, request)
    assert isinstance(result, Proven)
    view = bind(source, claim, (result.evidence,))
    before = request.snapshot(source)
    observation = before.body.observation
    assert observation is not None
    runs: list[Snapshot[MachineBody]] = []

    def copy(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        after = evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))
        runs.append(after)
        return after

    def validate(snapshot: Snapshot[MachineBody]) -> None:
        validate_snapshot(snapshot, source.context, source.ir.schema)

    for preserved in (False, True):
        # This registry has no algorithms for proving anything. It must use the
        # view's explicit input evidence and retain only a trusted declaration.
        checks = Checkers(cache_size=0)
        mapping = SemanticMapping(frozenset({observation.meaning}), requires=frozenset({claim.definition}))
        contract = OptimizationContract(
            DefinitionKey("tests.properties", f"copy.{claim.definition.name}.{preserved}"),
            (STAGE,),
            STAGE,
            preserves=frozenset({claim.definition}) if preserved else frozenset(),
            semantic_mapping=mapping,
        )
        transformation = Transformation(contract, copy, (claim,))
        passes = Passes[MachineBody]()
        passes.register(transformation, trusted=True)
        count = len(runs)
        with pytest.raises(PreconditionError):
            if deferred:
                pending = passes.plan(source.ir, contract.definition, validate, checkers=checks)
                Evaluation().resolve(pending)
            else:
                checks.apply(transformation, source.ir, Evaluation(), validate, trusted=True)
        assert len(runs) == count
        if deferred:
            pending = MachineIR(passes.plan(view.ir, contract.definition, validate, checkers=checks), source.ir.schema)
            pending = checks.bind_inputs(pending, view)
            assert not pending.reference.cached
            after = Evaluation().snapshot(pending)
        else:
            after = checks.apply(transformation, view, Evaluation(), validate, trusted=True)
        assert len(runs) == count + 1 and after.identity != before.identity
        # Neither a fresh registry nor a cold analysis cache changes retained derivation metadata.
        independent = Checkers(cache_size=0)
        target = MachineIR(Ref.ready(after.context, STAGE, after, validate), source.ir.schema)
        retained = independent.evaluate(target, claim, Evaluation())
        if preserved:
            assert isinstance(retained, Proven)
            assert retained.evidence.premises == (before.identity,)
            assert contract.definition in retained.evidence.assumptions
        else:
            assert isinstance(retained, Unknown)
        assert (
            independent.known(
                after, claim.within(Scope.REACHABLE if claim.scope is Scope.ALL_CONFIGS else Scope.ALL_CONFIGS)
            )
            is None
        )


@dataclass(frozen=True, slots=True)
class Opaque:
    schema: MachineSchema

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)


@pytest.mark.parametrize("claim", CLAIMS, ids=CLAIM_IDS)
def test_missing_analysis_and_resource_exhaustion_never_become_refutations(claim: Property[object]) -> None:
    context = Context()
    opaque_input = context.intern_type(DefinitionKey("tests.properties", "opaque-domain"), str)
    source = MachineIR.from_relation(Opaque(acceptor_schema(opaque_input)))
    checks = Compiler(checkers=Checkers()).checkers
    request = Evaluation()
    result = checks.evaluate(source, claim, request)
    assert isinstance(result, Unknown)
    assert checks.known(request.snapshot(source), claim, request) is None

    source = source_for(claim).ir
    result = checks.evaluate(source, claim, Evaluation(ResourceBudget(max_operations=0)))
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    # A failed request has not installed a partial fact for a later request.
    assert checks.known(Evaluation().snapshot(source), claim) is None
    assert isinstance(checks.evaluate(source, claim, Evaluation()), Proven)
