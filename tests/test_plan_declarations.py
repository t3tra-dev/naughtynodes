"""Published deferred declarations retain their checked dependencies and obligations."""

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest

from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import (
    AnalysisContract,
    Call,
    LegalizationContract,
    LoweringContract,
    Obligation,
    OperationContract,
    OptimizationContract,
    Ref,
)
from naughtynodes.foundation.ir import Stage
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import LANGUAGE


def test_conditional_call_cannot_retain_a_mutable_obligation_list(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []
    condition = DefinitionKey("tests.declarations", "condition")

    def verify(_evaluation: Evaluation) -> None:
        events.append("verify")
        raise PreconditionError("Condition is false.")

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        events.append("execute")
        return evaluation.snapshot(acceptor)

    contract = OptimizationContract(
        DefinitionKey("tests.declarations", "conditional"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({condition})),
    )
    obligations = [Obligation(condition, verify)]
    with pytest.raises(ContractError, match="immutable tuple"):
        Call(
            acceptor.context,
            contract,
            (acceptor.ir.reference,),
            execute,
            lambda _: None,
            obligations=cast(tuple[Obligation, ...], obligations),
        )
    planned = Ref.deferred(
        Call(
            acceptor.context,
            contract,
            (acceptor.ir.reference,),
            execute,
            lambda _: None,
            obligations=tuple(obligations),
        )
    )
    obligations.clear()
    for _ in range(2):
        with pytest.raises(PreconditionError, match="Condition is false"):
            Evaluation().resolve(planned)
    assert events == ["verify", "verify"] and not planned.cached


@pytest.mark.parametrize(
    "member", ("inputs", "prerequisites", "obligations", "preparations", "semantic_steps", "options")
)
def test_call_rejects_mutable_declaration_containers(acceptor: ExistentialAcceptor[str], member: str) -> None:
    call = Call(
        acceptor.context,
        OperationContract(DefinitionKey("tests.declarations", "read"), (STAGE,), STAGE),
        (acceptor.ir.reference,),
        lambda evaluation: evaluation.snapshot(acceptor),
        lambda _: None,
    )
    with pytest.raises(ContractError, match="immutable tuple"):
        replace(call, **{member: list(getattr(call, member))})


@pytest.mark.parametrize("member", ("inputs", "prerequisites", "obligations", "preparations", "semantic_steps"))
def test_call_rejects_invalid_declaration_members(acceptor: ExistentialAcceptor[str], member: str) -> None:
    call = Call(
        acceptor.context,
        OperationContract(DefinitionKey("tests.declarations", "read"), (STAGE,), STAGE),
        (acceptor.ir.reference,),
        lambda evaluation: evaluation.snapshot(acceptor),
        lambda _: None,
    )
    with pytest.raises(ContractError):
        replace(call, **{member: (object(),)})


@pytest.mark.parametrize("kind", ("operation", "analysis", "optimization", "lowering", "legalization"))
def test_every_operation_contract_checks_immutable_stage_declarations(kind: str) -> None:
    key = DefinitionKey("tests.declarations", kind)
    target = Stage(DefinitionKey("tests.declarations", "target"), object)
    inputs = cast(tuple[Stage | None, ...], [STAGE])
    with pytest.raises(ContractError, match="immutable tuple"):
        match kind:
            case "analysis":
                AnalysisContract(key, inputs, None)
            case "optimization":
                OptimizationContract(key, inputs, STAGE)
            case "lowering":
                LoweringContract(key, inputs, target, SemanticMapping.preserve(LANGUAGE))
            case "legalization":
                LegalizationContract(key, inputs, target, SemanticMapping.preserve(LANGUAGE))
            case _:
                OperationContract(key, inputs, STAGE)


def test_contracts_reject_invalid_stage_and_execution_metadata() -> None:
    contract = OperationContract(DefinitionKey("tests.declarations", "plain"), (STAGE,), STAGE)
    for changes in ({"inputs": (object(),)}, {"output": object()}, {"pure": 1}, {"materializes": 1}):
        with pytest.raises(ContractError):
            replace(contract, **changes)
    with pytest.raises(ContractError):
        Obligation(contract.definition, cast(Callable[[Evaluation], None], None))
