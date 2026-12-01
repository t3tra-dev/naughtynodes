"""Analysis failure classification survives diagnostic customization and derivations."""

from dataclasses import replace

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    FiniteConfigurations,
    FiniteControl,
    Premise,
    Unknown,
    UnknownCause,
    Verdict,
    require,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.semantics.words import INDEX_WORD_INPUT


def exhausted(code: str, evaluation: Evaluation) -> None:
    try:
        with evaluation.allowance(ResourceBudget(max_operations=3)):
            evaluation.consume(operations=3)
            evaluation.consume(operations=1)
    except ResourceLimit as error:
        raise ResourceLimit(str(error), diagnostic=replace(error.diagnostic, code=code)) from error


@pytest.mark.parametrize("code", ("ResourceLimit", "solver-cutoff"))
def test_resource_cause_blocks_kernel_fallback_independently_of_code(
    acceptor: ExistentialAcceptor[str], code: str
) -> None:
    checks = Checkers()

    def inspect(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        exhausted(code, evaluation)
        return Assessment(Verdict.PROVEN)

    checks.register(Checker(DefinitionKey("tests.causes", "exhausted"), FiniteControl, STAGE, inspect), trusted=True)
    request = Evaluation()
    result = checks.evaluate(acceptor, FiniteControl, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert result.diagnostic is not None and result.diagnostic.code == code
    assert request.usage.operations >= 3
    with pytest.raises(ResourceLimit) as failure:
        require(acceptor, FiniteControl, checks, Evaluation())
    assert failure.value.diagnostic.code == code

    calls: list[str] = []
    kernels = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests.causes", "dispatch"), STAGE, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT
    )

    def run(_snapshot: Snapshot[MachineBody], _word: tuple[int, ...], _evaluation: Evaluation) -> bool:
        calls.append("executed")
        return True

    kernels.register(
        Kernel(DefinitionKey("tests.causes", "requires"), lambda _: True, run, requires=(FiniteControl,), priority=10)
    )
    kernels.register(Kernel(DefinitionKey("tests.causes", "fallback"), lambda _: True, run))
    with pytest.raises(ResourceLimit) as failure:
        kernels.run(acceptor, (), Evaluation(), checkers=checks)
    assert failure.value.diagnostic.code == code and calls == []


def test_diagnostic_code_cannot_turn_missing_implementation_into_exhaustion(acceptor: ExistentialAcceptor[str]) -> None:
    checks = Checkers()

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        error = ResourceLimit("No solver for this theory.")
        raise MissingImplementation(str(error), diagnostic=error.diagnostic)

    checks.register(Checker(DefinitionKey("tests.causes", "missing"), FiniteControl, STAGE, inspect), trusted=True)
    result = checks.evaluate(acceptor, FiniteControl, Evaluation())
    assert isinstance(result, Unknown) and result.cause is UnknownCause.UNSUPPORTED
    with pytest.raises(PreconditionError):
        require(acceptor, FiniteControl, checks, Evaluation())
    missing = Checkers().evaluate(acceptor, FiniteControl, Evaluation())
    assert isinstance(missing, Unknown) and missing.cause is UnknownCause.UNSUPPORTED


def test_resource_cause_survives_a_derivation_without_trying_another_checker(
    acceptor: ExistentialAcceptor[str],
) -> None:
    checks = Checkers()
    body = Evaluation().snapshot(acceptor).body
    target = MachineIR.from_relation(body.relation)
    rule = DefinitionKey("tests.causes", "derived-finite")
    attempts: list[str] = []

    def inspect(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        exhausted("external-solver-budget", evaluation)
        return Assessment(Verdict.PROVEN)

    def fallback(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        attempts.append("fallback")
        return Assessment(Verdict.PROVEN)

    checks.register(Checker(DefinitionKey("tests.causes", "leaf"), FiniteControl, STAGE, inspect), trusted=True)
    checks.register_derivation(
        Derivation(rule, FiniteConfigurations, STAGE, (Premise(STAGE, (FiniteControl,)),), lambda _s, _t, _e: True),
        trusted=True,
    )
    checks.register(
        Checker(
            DefinitionKey("tests.causes", "parent"),
            FiniteConfigurations,
            STAGE,
            lambda _s, _e: Derive(rule, (acceptor.ir,), target),
            priority=10,
        ),
        trusted=True,
    )
    checks.register(
        Checker(DefinitionKey("tests.causes", "fallback"), FiniteConfigurations, STAGE, fallback), trusted=True
    )
    result = checks.evaluate(target, FiniteConfigurations, Evaluation())
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert result.diagnostic is not None and result.diagnostic.code == "external-solver-budget"
    assert not attempts
    with pytest.raises(ResourceLimit):
        require(target, FiniteConfigurations, checks, Evaluation())
    assert not attempts
