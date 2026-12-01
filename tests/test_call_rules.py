"""Call-bound derivation uses actual operands, stage mappings and an iterative dependency DAG."""

from dataclasses import replace

import pytest
from tests.test_graph_properties import machine

from naughtynodes.encoded.lowering.from_machine import CONTRACT as LOWER
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Call, OperationContract, Ref
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR, validate_snapshot
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    EpsilonFree,
    Proven,
    Scope,
    Unknown,
    UnknownCause,
    Verdict,
)

COPY = OperationContract(DefinitionKey("tests.rules", "copy"), (STAGE,), STAGE)


def copy(source: MachineIR, *, fail: bool = False, contract: OperationContract = COPY) -> MachineIR:
    def run(evaluation: Evaluation) -> Snapshot[MachineBody]:
        original = evaluation.snapshot(source)
        return evaluation.snapshot(MachineIR.from_relation(original.body.relation))

    def validate(snapshot: Snapshot[MachineBody]) -> None:
        validate_snapshot(snapshot, source.context, source.schema)
        if fail:
            raise ContractError("Publication failed.")

    return MachineIR(
        Ref.deferred(
            Call(source.context, contract, (source.reference,), run, validate, observation=source.observation)
        ),
        source.schema,
    )


def same_relation(sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation) -> bool:
    evaluation.consume(operations=len(sources))
    return isinstance(target.body, MachineBody) and all(
        isinstance(source.body, MachineBody) and source.body.relation is target.body.relation for source in sources
    )


def seed(checks: Checkers, source: MachineIR) -> None:
    origin = Evaluation().snapshot(source)
    checks.register(
        Checker(
            DefinitionKey("tests.rules", "seed"),
            EpsilonFree,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
            supports=lambda s: s is origin,
        ),
        trusted=True,
    )


def test_rule_wires_checker_and_call_inputs_without_manual_derivation_or_cache_retention() -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers(cache_size=0)
    seed(checks, source)
    definition = checks.register_rule(
        COPY, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=same_relation, trusted=True
    )
    target = copy(source)
    assert not target.reference.cached
    request = Evaluation()
    snapshot = request.snapshot(target)
    ready = MachineIR(
        Ref.ready(source.context, STAGE, snapshot, lambda s: validate_snapshot(s, source.context, source.schema)),
        target.schema,
    )
    assert isinstance(Checkers().evaluate(ready, EpsilonFree, Evaluation()), Unknown)
    result = checks.evaluate(target, EpsilonFree, request)
    assert isinstance(result, Proven)
    assert result.evidence.checker == definition
    assert result.evidence.premises == (request.snapshot(source).identity,)
    assert result.evidence.subject == request.snapshot(target).identity
    assert isinstance(checks.evaluate(target, EpsilonFree, Evaluation()), Proven)
    assert isinstance(checks.evaluate(target, EpsilonFree.within(Scope.REACHABLE), Evaluation()), Unknown)

    # Once checked, the fact follows the snapshot even without the original Call,
    # checker registry or analysis cache. An unexecuted rule alone grants nothing.
    del target, checks, request, result
    retained = Checkers(cache_size=0).evaluate(ready, EpsilonFree, Evaluation())
    assert isinstance(retained, Proven) and retained.evidence.checker == definition


def test_standard_product_rule_derives_from_unchecked_inputs() -> None:
    from naughtynodes.machine.analysis import PRODUCT_PROPERTIES, install_checkers
    from naughtynodes.properties import Acyclic

    source = machine(((("a", 1),), ()), frozenset({1})).ir
    checks = Checkers(cache_size=0)
    install_checkers(checks)
    target = product(source, source, checkers=checks)
    request = Evaluation()
    assert checks.known(request.snapshot(source), Acyclic, request) is None
    result = checks.evaluate(target, Acyclic, request)
    assert isinstance(result, Proven) and result.evidence.checker == PRODUCT_PROPERTIES[Acyclic]
    assert result.evidence.premises == (request.snapshot(source).identity,) * 2


@pytest.mark.parametrize(
    "trusted,corresponds,matching_contract", ((False, True, True), (True, False, True), (True, True, False))
)
def test_rule_trust_correspondence_and_complete_operation_contract_are_required(
    trusted: bool, corresponds: bool, matching_contract: bool
) -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)
    calls: list[bool] = []

    def validate(_before: tuple[Snapshot[object], ...], _after: Snapshot[object], _e: Evaluation) -> bool:
        calls.append(True)
        return corresponds

    checks.register_rule(COPY, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=validate, trusted=trusted)
    target = copy(source, contract=COPY if matching_contract else replace(COPY, materializes=True))
    assert isinstance(checks.evaluate(target, EpsilonFree, Evaluation()), Unknown)
    assert calls == ([True] if trusted and matching_contract else [])


def test_unknown_premise_can_fall_back_without_refuting_the_conclusion() -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)
    checks.register_rule(
        COPY,
        proves=EpsilonFree,
        requires=((EpsilonFree.within(Scope.REACHABLE),),),
        correspondence=same_relation,
        trusted=True,
        definition=DefinitionKey("tests.rules", "first"),
    )
    checks.register_rule(
        COPY,
        proves=EpsilonFree,
        requires=((EpsilonFree,),),
        correspondence=same_relation,
        trusted=True,
        definition=DefinitionKey("tests.rules", "second"),
    )
    result = checks.evaluate(copy(source), EpsilonFree, Evaluation())
    assert isinstance(result, Proven) and result.evidence.checker == DefinitionKey("tests.rules", "second")


def test_deep_rule_chain_is_iterative_and_linear_in_the_requested_dependency_dag() -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers(cache_size=0)
    seed(checks, source)
    calls: list[int] = []

    def validate(before: tuple[Snapshot[object], ...], after: Snapshot[object], e: Evaluation) -> bool:
        calls.append(1)
        return same_relation(before, after, e)

    checks.register_rule(COPY, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=validate, trusted=True)
    target = source
    for _ in range(1200):
        target = copy(target)
    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=10))
    result = checks.evaluate(target, EpsilonFree, request)
    assert isinstance(result, Proven) and len(calls) == 1200
    assert request.usage.operations < 100_000


def test_failed_execution_or_budget_does_not_publish_a_rule_proof() -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)
    calls: list[bool] = []

    def validate(before: tuple[Snapshot[object], ...], after: Snapshot[object], e: Evaluation) -> bool:
        calls.append(True)
        e.consume(operations=1000)
        return same_relation(before, after, e)

    checks.register_rule(COPY, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=validate, trusted=True)
    target = copy(source, fail=True)
    with pytest.raises(ContractError):
        checks.evaluate(target, EpsilonFree, Evaluation())
    assert not target.reference.cached and not calls
    target = copy(source)
    request = Evaluation(ResourceBudget(max_operations=100))
    result = checks.evaluate(target, EpsilonFree, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert calls == [True] and request.usage.operations > 0
    assert checks.known(Evaluation().snapshot(target), EpsilonFree) is None
    assert isinstance(checks.evaluate(target, EpsilonFree, Evaluation()), Proven)


def test_existing_native_product_uses_a_registered_binary_rule() -> None:
    source = machine(((("a", 0),),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)

    def factors(before: tuple[Snapshot[object], ...], after: Snapshot[object], e: Evaluation) -> bool:
        from naughtynodes._native import ProductAcceptor

        e.consume(operations=len(before))
        if not isinstance(after.body, MachineBody) or not isinstance(after.body.relation, FiniteRelation):
            return False
        storage = after.body.relation.storage
        if not isinstance(storage, ProductAcceptor):
            return False
        return tuple(
            s.body.relation.storage.identity
            for s in before
            if isinstance(s.body, MachineBody) and isinstance(s.body.relation, FiniteRelation)
        ) == (storage.left_identity, storage.right_identity)

    checks.register_rule(
        OperationContract(PRODUCT, (STAGE, STAGE), STAGE),
        proves=EpsilonFree,
        requires=((EpsilonFree,), (EpsilonFree,)),
        correspondence=factors,
        trusted=True,
    )
    target = product(source, source, checkers=checks)
    result = checks.evaluate(target, EpsilonFree, Evaluation(ResourceBudget(max_states=10)))
    assert isinstance(result, Proven) and len(result.evidence.premises) == 2


def test_lowering_rule_uses_declared_observation_mapping_and_exact_origin() -> None:
    from naughtynodes._native import AcceptorTable

    source = machine(((),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)

    def origin(before: tuple[Snapshot[object], ...], after: Snapshot[object], e: Evaluation) -> bool:
        e.consume(operations=1)
        return (
            isinstance(before[0].body, MachineBody)
            and isinstance(before[0].body.relation, FiniteRelation)
            and isinstance(after.body, EncodedBody)
            and isinstance(after.body.data, AcceptorTable)
            and after.body.data.origin_identity == before[0].body.relation.storage.identity
        )

    with pytest.raises(ContractError, match="mapping"):
        checks.register_rule(
            OperationContract(LOWER.definition, LOWER.inputs, LOWER.output),
            proves=EpsilonFree,
            requires=((EpsilonFree,),),
            correspondence=origin,
            trusted=True,
        )
    checks.register_rule(LOWER, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=origin, trusted=True)
    target = lower(source, checkers=checks)
    result = checks.evaluate(target, EpsilonFree, Evaluation())
    assert isinstance(result, Proven) and result.evidence.premises == (Evaluation().snapshot(source).identity,)


def test_repeated_rule_requires_actual_nonempty_ir_operands() -> None:
    source = machine(((),), frozenset({0})).ir
    checks = Checkers()
    seed(checks, source)
    checks.register_rule(
        COPY, proves=EpsilonFree, requires=((EpsilonFree,),), correspondence=same_relation, repeated=True, trusted=True
    )
    target = copy(source, contract=COPY)
    original = target.reference.plan
    assert original is not None
    call = replace(original, inputs=(source.reference,) * 3, contract=replace(COPY, inputs=(STAGE,) * 3))
    repeated = MachineIR(Ref.deferred(call), source.schema)
    proof = checks.evaluate(repeated, EpsilonFree, Evaluation())
    assert isinstance(proof, Proven) and len(proof.evidence.premises) == 3
    with pytest.raises(ContractError):
        checks.register_rule(replace(COPY, inputs=()), proves=EpsilonFree, requires=(), correspondence=same_relation)
