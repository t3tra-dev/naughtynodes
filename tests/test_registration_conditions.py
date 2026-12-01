"""Registered conditions and issued proof assumptions cannot follow mutable working lists."""

from dataclasses import replace
from typing import cast

import pytest

from naughtynodes.algorithms import BinaryKernel, Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Certificate,
    CertificateVerifier,
    Checker,
    Checkers,
    FiniteControl,
    Property,
    Proven,
    Unknown,
    Verdict,
)


@pytest.mark.parametrize(
    "kind,member",
    (
        ("kernel", "requires"),
        ("kernel", "capabilities"),
        ("binary", "requires"),
        ("binary", "capabilities"),
        ("binary", "right_requires"),
        ("binary", "right_capabilities"),
        ("checker", "capabilities"),
    ),
)
@pytest.mark.parametrize("invalid", ([], [object()], (object(),)))
def test_registration_rejects_mutable_or_untyped_conditions(kind: str, member: str, invalid: object) -> None:
    key = DefinitionKey("tests.conditions", kind)
    if kind == "checker":
        checker = Checker(key, FiniteControl, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN))
        with pytest.raises(ContractError, match="immutable tuple"):
            replace(checker, **{member: invalid})
    else:
        kernel: Kernel[MachineBody, Snapshot[MachineBody], bool] = (
            BinaryKernel(key, lambda _: True, lambda _s, _a, _e: True)
            if kind == "binary"
            else Kernel(key, lambda _: True, lambda _s, _a, _e: True)
        )
        with pytest.raises(ContractError, match="immutable tuple"):
            replace(kernel, **{member: invalid})


@pytest.mark.parametrize("right", (False, True))
def test_kernel_keeps_unproven_requirements_after_the_working_list_is_cleared(
    acceptor: ExistentialAcceptor[str], right: bool
) -> None:
    pending: list[Property[object]] = [FiniteControl]
    member = "right_requires" if right else "requires"
    kernel = BinaryKernel[MachineBody, bool](
        DefinitionKey("tests.conditions", "blocked"),
        lambda _: True,
        lambda _s, _a, _e: pytest.fail("Unproven prerequisites must gate execution."),
    )
    with pytest.raises(ContractError):
        replace(kernel, **{member: pending})
    registry = Kernels[MachineBody, Snapshot[MachineBody], bool](kernel.definition, STAGE)
    registry.register(replace(kernel, **{member: tuple(pending)}))
    pending.clear()
    request = Evaluation()
    snapshot = request.snapshot(acceptor)
    for _ in range(2):
        with pytest.raises(PreconditionError):
            registry.run(acceptor, snapshot, request, checkers=Checkers())
    assert not any(d.code == "selected-kernel" for d in request.diagnostics)


def test_checker_keeps_capability_conditions_after_the_working_list_is_cleared(
    acceptor: ExistentialAcceptor[str],
) -> None:
    pending = [Capability[object, object](DefinitionKey("tests.conditions", "absent"), lambda _: None)]
    checker = Checker(
        DefinitionKey("tests.conditions", "blocked-checker"),
        FiniteControl,
        STAGE,
        lambda _s, _e: pytest.fail("An inapplicable checker must not issue evidence."),
    )
    with pytest.raises(ContractError):
        replace(checker, capabilities=cast(tuple[Capability[object, object], ...], pending))
    checks = Checkers()
    checks.register(replace(checker, capabilities=tuple(pending)), trusted=True)
    pending.clear()
    request = Evaluation()
    assert isinstance(checks.evaluate(acceptor, FiniteControl, request), Unknown)
    assert checks.known(request.snapshot(acceptor), FiniteControl, request) is None


class UncheckedAssessment(Assessment):
    """An extension bypasses construction validation; the issuer must still check its input."""

    def __post_init__(self) -> None:
        pass


@pytest.mark.parametrize("certificate", (False, True))
@pytest.mark.parametrize("unchecked", (False, True))
@pytest.mark.parametrize("invalid", ([], [DefinitionKey("tests.conditions", "assumption")], (object(),)))
def test_invalid_assumptions_cannot_be_published_or_cached(
    acceptor: ExistentialAcceptor[str], certificate: bool, unchecked: bool, invalid: object
) -> None:
    assessment = UncheckedAssessment if unchecked else Assessment
    checks = Checkers()
    key = DefinitionKey("tests.conditions", "proof")

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        return assessment(Verdict.PROVEN, assumptions=cast(tuple[DefinitionKey, ...], invalid))

    request = Evaluation()
    snapshot = request.snapshot(acceptor)
    if certificate:

        def verify(source: Snapshot[object], _payload: tuple[()], evaluation: Evaluation) -> Assessment:
            return inspect(source, evaluation)

        checks.register_verifier(CertificateVerifier(key, FiniteControl, STAGE, verify), trusted=True)
        candidate = Certificate(snapshot.identity, FiniteControl, snapshot.body.observation, ())
        with pytest.raises(ContractError, match="assumptions"):
            checks.verify_certificate(key, snapshot, candidate, request)
    else:
        checks.register(Checker(key, FiniteControl, STAGE, inspect), trusted=True)
        with pytest.raises(ContractError, match="assumptions"):
            checks.evaluate(acceptor, FiniteControl, request)
    assert checks.known(snapshot, FiniteControl, request) is None


@pytest.mark.parametrize("certificate", (False, True))
def test_issued_assumptions_survive_working_list_changes_and_registry_reuse(
    acceptor: ExistentialAcceptor[str], certificate: bool
) -> None:
    assumption = DefinitionKey("tests.conditions", "explicit-assumption")
    pending = [assumption]
    assessment = Assessment(Verdict.PROVEN, assumptions=tuple(pending))
    checks = Checkers(cache_size=0)
    key = DefinitionKey("tests.conditions", "retained-proof")
    request = Evaluation()
    snapshot = request.snapshot(acceptor)
    if certificate:

        def verify(_source: Snapshot[object], _payload: tuple[()], _evaluation: Evaluation) -> Assessment:
            return assessment

        checks.register_verifier(CertificateVerifier(key, FiniteControl, STAGE, verify), trusted=True)
        result = checks.verify_certificate(
            key, snapshot, Certificate(snapshot.identity, FiniteControl, snapshot.body.observation, ()), request
        )
    else:
        checks.register(Checker(key, FiniteControl, STAGE, lambda _s, _e: assessment), trusted=True)
        result = checks.evaluate(acceptor, FiniteControl, request)
    assert isinstance(result, Proven)
    pending.clear()
    assert result.evidence.assumptions == (assumption,)
    result.evidence.verify(snapshot, FiniteControl)
    fresh, another = Checkers(cache_size=0), Evaluation()
    fresh.adopt(acceptor, result.evidence, another)
    adopted = fresh.evaluate(acceptor, FiniteControl, another)
    assert isinstance(adopted, Proven) and adopted.evidence is result.evidence
    assert adopted.evidence.assumptions == (assumption,)
