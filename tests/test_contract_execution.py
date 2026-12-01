from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest

from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Transaction
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Assessment, Checker, Checkers, Passes, Property, Transformation, Verdict
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.weights import WEIGHTED_WORDS


def test_optimization_requires_bound_semantic_conditions_at_construction() -> None:
    required = DefinitionKey("tests.optimization", "condition")
    contract = OptimizationContract(
        DefinitionKey("tests.optimization", "copy"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({required})),
    )
    with pytest.raises(ContractError, match="bound"):
        Transformation[MachineBody](contract, lambda s, _e: s)


@pytest.mark.parametrize("requirements", ([], [object()], (object(),)))
def test_optimization_rejects_mutable_or_untyped_prerequisites(requirements: object) -> None:
    contract = OptimizationContract(
        DefinitionKey("tests.optimization", "immutable-declaration"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )
    with pytest.raises(ContractError, match="immutable tuple of properties"):
        Transformation[MachineBody](contract, lambda s, _e: s, cast(tuple[Property[object], ...], requirements))


def test_optimization_rejects_a_mutable_bound_condition() -> None:
    condition = Property(DefinitionKey("tests.optimization", "bound-condition"), bool)
    contract = OptimizationContract(
        DefinitionKey("tests.optimization", "mutable-condition"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({condition.definition})),
    )
    with pytest.raises(ContractError, match="immutable tuple of properties"):
        Transformation[MachineBody](contract, lambda s, _e: s, cast(tuple[Property[object], ...], [condition]))
    with pytest.raises(ContractError, match="executable implementation"):
        Transformation[MachineBody](
            contract, cast(Callable[[Snapshot[MachineBody], Evaluation], Snapshot[MachineBody]], None), (condition,)
        )


@pytest.mark.parametrize("planned", (False, True))
@pytest.mark.parametrize("verdict", tuple(Verdict))
def test_optimization_checks_exact_source_before_run_and_transfer(
    acceptor: ExistentialAcceptor[str],
    planned: bool,
    verdict: Verdict,
) -> None:
    condition = Property(DefinitionKey("tests.optimization", "condition"), bool)
    events: list[str] = []
    request = Evaluation()
    before = request.snapshot(acceptor)
    checkers = Checkers()

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert snapshot is before and evaluation is request
        events.append("check")
        return Assessment(verdict, "condition")

    checkers.register(Checker(DefinitionKey("tests.optimization", "checker"), condition, STAGE, inspect), trusted=True)
    contract = OptimizationContract(
        DefinitionKey("tests.optimization", "conditional-copy"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({condition.definition})),
        preserves=frozenset({condition.definition}),
    )

    def run(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        assert snapshot is before and evaluation is request
        events.append("run")
        return Transaction[MachineBody](snapshot.context, STAGE, lambda _: None).commit(snapshot.body)

    requirements = [condition]
    transformation = Transformation(contract, run, tuple(requirements))
    passes = Passes[MachineBody]()
    passes.register(transformation, trusted=True)
    plan = passes.plan(acceptor.ir, contract.definition, lambda _: None, checkers=checkers) if planned else None
    requirements.clear()

    def apply() -> Snapshot[MachineBody]:
        return (
            request.resolve(plan)
            if plan is not None
            else checkers.apply(
                transformation,
                acceptor.ir,
                request,
                lambda _: None,
                trusted=True,
            )
        )

    if verdict is Verdict.PROVEN:
        after = apply()
        assert events == ["check", "run"]
        assert checkers.known(after, condition) is not None
    else:
        with pytest.raises(PreconditionError):
            apply()
        assert events == ["check"]
        assert plan is None or not plan.cached
    # An inapplicable observation is rejected before the transform body as well.
    invalid = Transformation(replace(contract, semantic_mapping=SemanticMapping.preserve(WEIGHTED_WORDS)), run)
    with pytest.raises(ContractError, match="source observation"):
        checkers.apply(invalid, acceptor.ir, request, lambda _: None)
