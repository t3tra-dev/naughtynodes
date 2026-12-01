"""Explicit same-snapshot implications reuse evidence without inferring a universal scope order."""

from collections.abc import Callable
from dataclasses import replace

import pytest
from tests.test_alternation import both_letters
from tests.test_buchi import recurring_a
from tests.test_closed_epsilon import rational_machine

from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    FiniteConfigurations,
    Property,
    Proven,
    Scope,
    Unknown,
    UnknownCause,
    Verdict,
)
from naughtynodes.standard import install_checkers


@pytest.mark.parametrize("model", (lambda: both_letters().ir, lambda: recurring_a().ir, lambda: rational_machine().ir))
def test_standard_finiteness_implication_is_model_independent(model: Callable[[], MachineIR]) -> None:
    source = model()
    checks = Checkers(cache_size=0)
    install_checkers(checks)
    install_checkers(checks)
    request = Evaluation()
    before = checks.evaluate(source, FiniteConfigurations, request)
    after = checks.evaluate(source, FiniteConfigurations.within(Scope.REACHABLE), request)
    assert isinstance(before, Proven) and isinstance(after, Proven)
    assert before.evidence.subject == after.evidence.subject == request.snapshot(source).identity
    assert after.evidence.observation == before.evidence.observation
    assert after.evidence.premises == (before.evidence.subject,)
    after.evidence.verify(request.snapshot(source), FiniteConfigurations.within(Scope.REACHABLE))
    with pytest.raises(ContractError):
        after.evidence.verify(request.snapshot(source), FiniteConfigurations)


@pytest.mark.parametrize("cache_size", (0, 8))
def test_implication_reuses_exact_parameterized_evidence_and_retains_assumptions(
    acceptor: ExistentialAcceptor[str], cache_size: int
) -> None:
    source = Property(DefinitionKey("tests.scope", "bounded"), bool, parameters=(("bound", 2),))
    target = source.within(Scope.REACHABLE)
    rule = DefinitionKey("tests.scope", "restrict")
    assumption = DefinitionKey("tests.scope", "host-assumption")
    calls: list[bool] = []
    checks = Checkers(cache_size=cache_size)

    def inspect(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        evaluation.consume(operations=7)
        calls.append(True)
        return Assessment(Verdict.PROVEN, assumptions=(assumption,))

    checks.register(Checker(source.definition, source, STAGE, inspect), trusted=True)
    checks.register_implication(rule, source, target, STAGE, trusted=True)
    request = Evaluation()
    assert isinstance(checks.evaluate(acceptor, source, request), Proven)
    result = checks.evaluate(acceptor, target, request)
    assert isinstance(result, Proven) and calls == [True]
    assert result.evidence.assumptions == (rule, assumption)
    assert result.evidence.property == target
    assert isinstance(checks.evaluate(acceptor, replace(target, parameters=(("bound", 3),)), request), Unknown)
    other = MachineIR.from_relation(request.snapshot(acceptor).body.relation)
    with pytest.raises(ContractError):
        result.evidence.verify(request.snapshot(other), target)
    assert isinstance(checks.derive(rule, (acceptor.ir,), other, request), Unknown)


@pytest.mark.parametrize("verdict", (Verdict.REFUTED, Verdict.UNKNOWN, None))
def test_unproven_all_configs_does_not_refute_reachable_configs(
    acceptor: ExistentialAcceptor[str], verdict: Verdict | None
) -> None:
    checks = Checkers()
    if verdict is not None:
        checks.register(
            Checker(
                DefinitionKey("tests.scope", "all"),
                FiniteConfigurations,
                STAGE,
                lambda _s, _e: Assessment(verdict),
            ),
            trusted=True,
        )
    reachable = FiniteConfigurations.within(Scope.REACHABLE)
    checks.register_implication(
        DefinitionKey("tests.scope", "finite"), FiniteConfigurations, reachable, STAGE, trusted=True
    )
    assert isinstance(checks.evaluate(acceptor, reachable, Evaluation()), Unknown)
    checks.register(
        Checker(DefinitionKey("tests.scope", "direct"), reachable, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)),
        trusted=True,
    )
    assert isinstance(checks.evaluate(acceptor, reachable, Evaluation()), Proven)


def test_implications_require_host_trust_and_do_not_create_reverse_rules(acceptor: ExistentialAcceptor[str]) -> None:
    checks = Checkers()
    reachable = FiniteConfigurations.within(Scope.REACHABLE)
    checks.register(
        Checker(
            DefinitionKey("tests.scope", "base"), FiniteConfigurations, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)
        ),
        trusted=True,
    )
    checks.register_implication(DefinitionKey("tests.scope", "untrusted"), FiniteConfigurations, reachable, STAGE)
    assert isinstance(checks.evaluate(acceptor, reachable, Evaluation()), Unknown)
    reverse = Checkers()
    reverse.register_implication(
        DefinitionKey("tests.scope", "forward"), FiniteConfigurations, reachable, STAGE, trusted=True
    )
    reverse.register(
        Checker(DefinitionKey("tests.scope", "reachable"), reachable, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)),
        trusted=True,
    )
    assert isinstance(reverse.evaluate(acceptor, FiniteConfigurations, Evaluation()), Unknown)
    arbitrary = Property(DefinitionKey("tests.scope", "arbitrary"), bool)
    reverse.register(
        Checker(arbitrary.definition, arbitrary, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
    )
    assert isinstance(reverse.evaluate(acceptor, arbitrary.within(Scope.REACHABLE), Evaluation()), Unknown)


def test_implication_resource_exhaustion_keeps_unknown_retryable(acceptor: ExistentialAcceptor[str]) -> None:
    checks = Checkers(cache_size=0)
    reachable = FiniteConfigurations.within(Scope.REACHABLE)

    def inspect(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        evaluation.consume(operations=500)
        return Assessment(Verdict.PROVEN)

    checks.register(Checker(DefinitionKey("tests.scope", "costly"), FiniteConfigurations, STAGE, inspect), trusted=True)
    checks.register_implication(
        DefinitionKey("tests.scope", "finite"), FiniteConfigurations, reachable, STAGE, trusted=True
    )
    request = Evaluation()
    request.snapshot(acceptor)
    with request.allowance(ResourceBudget(max_operations=100)):
        result = checks.evaluate(acceptor, reachable, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations > 0
    result = checks.evaluate(acceptor, reachable, request)
    assert isinstance(result, Proven)
