"""Recoverable candidate failures become fatal when request-local cleanup also fails."""

from collections.abc import Callable
from typing import Never

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import DiagnosticError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import LegalizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Certificate,
    CertificateVerifier,
    Checker,
    Checkers,
    FiniteControl,
    Proven,
    Unknown,
    UnknownCause,
    Verdict,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.target_contracts import SupportReport


def failing(primary: DiagnosticError, cleanup: bool) -> Callable[[Evaluation], Never]:
    class Owner:
        def close(self) -> None:
            if cleanup:
                raise RuntimeError("owner cleanup failed")

    def fail(evaluation: Evaluation) -> Never:
        evaluation.consume(operations=7, bytes=16)
        try:
            raise primary
        except BaseException as error:
            close_all((Owner(),), evaluation, failure=error)
            raise

    return fail


@pytest.mark.parametrize("kind", (MissingImplementation, ResourceLimit))
@pytest.mark.parametrize("cleanup", (False, True))
@pytest.mark.parametrize("boundary", ("inspect", "supports", "capability"))
def test_checker_cannot_hide_cleanup_in_unknown_or_fallback(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, boundary: str
) -> None:
    primary = kind("checker failed")
    fail = failing(primary, cleanup)
    checks = Checkers()
    request = Evaluation()
    checks.register(
        Checker(
            DefinitionKey("tests.cleanup", "first"),
            FiniteControl,
            STAGE,
            lambda _s, e: fail(e) if boundary == "inspect" else Assessment(Verdict.PROVEN),
            priority=1,
            supports=lambda _s: fail(request) if boundary == "supports" else True,
            capabilities=(Capability(DefinitionKey("tests.cleanup", "provider"), lambda _s: fail(request)),)
            if boundary == "capability"
            else (),
        ),
        trusted=True,
    )
    checks.register(
        Checker(
            DefinitionKey("tests.cleanup", "fallback"),
            FiniteControl,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    if cleanup:
        with pytest.raises(kind) as error:
            checks.evaluate(acceptor, FiniteControl, request)
        assert error.value is primary and primary.diagnostic.cleanup_failed
        assert checks.known(request.snapshot(acceptor), FiniteControl, request) is None
        assert not any(d.code == "inconclusive-checker" for d in request.diagnostics)
    else:
        result = checks.evaluate(acceptor, FiniteControl, request)
        assert isinstance(result, Unknown if kind is ResourceLimit else Proven)
        if isinstance(result, Unknown):
            assert result.cause is UnknownCause.RESOURCE_LIMIT
            assert checks.known(request.snapshot(acceptor), FiniteControl, request) is None
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
@pytest.mark.parametrize("runtime", (False, True))
@pytest.mark.parametrize("cleanup", (False, True))
@pytest.mark.parametrize("boundary", ("supports", "capability", "argument"))
def test_kernel_and_execution_do_not_fallback_after_cleanup_failure(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], runtime: bool, cleanup: bool, boundary: str
) -> None:
    primary = kind("applicability failed")
    fail = failing(primary, cleanup)
    request = Evaluation()
    kernels = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests.cleanup", "accepts"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    kernels.register(
        Kernel(
            DefinitionKey("tests.cleanup", "first"),
            lambda _: fail(request) if boundary == "supports" else True,
            lambda _s, _a, _e: True,
            supports_argument=(lambda _s, _a, e: fail(e)) if boundary == "argument" else None,
            capabilities=(Capability(DefinitionKey("tests.cleanup", "provider"), lambda _: fail(request)),)
            if boundary == "capability"
            else (),
            priority=1,
        )
    )
    kernels.register(Kernel(DefinitionKey("tests.cleanup", "fallback"), lambda _: True, lambda _s, _a, _e: True))
    execution = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    execution.register(DefinitionKey("tests.cleanup", "execute"), MachineIR, kernels)

    def run() -> bool:
        return execution.plan(acceptor.ir).run((), request) if runtime else kernels.run(acceptor, (), request)

    if cleanup:
        with pytest.raises(kind) as error:
            run()
        assert error.value is primary and primary.diagnostic.cleanup_failed
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    else:
        assert run()
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("cleanup", (False, True))
def test_estimation_cutoff_does_not_hide_cleanup_failure(acceptor: ExistentialAcceptor[str], cleanup: bool) -> None:
    primary = ResourceLimit("advisory estimate failed")
    fail = failing(primary, cleanup)
    kernels = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests.cleanup", "estimated"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    kernels.register(Kernel(DefinitionKey("tests.cleanup", "run"), lambda _: True, lambda _s, _a, _e: True))
    execution = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    execution.register(
        DefinitionKey("tests.cleanup", "estimate"),
        MachineIR,
        kernels,
        estimate=lambda _s, _t, _a, _w, e: fail(e),
    )
    request = Evaluation()
    if cleanup:
        with pytest.raises(ResourceLimit) as error:
            execution.plan(acceptor.ir).run((), request)
        assert error.value is primary
        assert not any(d.code == "estimation-cutoff" for d in request.diagnostics)
    else:
        assert execution.plan(acceptor.ir).run((), request)
        assert any(d.code == "estimation-cutoff" for d in request.diagnostics)


def test_certificate_cleanup_failure_issues_no_evidence(acceptor: ExistentialAcceptor[str]) -> None:
    primary = MissingImplementation("verification failed")
    fail = failing(primary, True)
    checks = Checkers()
    key = DefinitionKey("tests.cleanup", "verifier")

    def verify(_snapshot: Snapshot[object], _payload: int, request: Evaluation) -> Assessment:
        return fail(request)

    checks.register_verifier(CertificateVerifier(key, FiniteControl, STAGE, verify), trusted=True)
    request = Evaluation()
    snapshot = request.snapshot(acceptor)
    certificate = Certificate(snapshot.identity, FiniteControl, snapshot.body.observation, 1)
    with pytest.raises(MissingImplementation) as error:
        checks.verify_certificate(key, snapshot, certificate, request)
    assert error.value is primary
    assert checks.known(snapshot, FiniteControl, request) is None


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError, ResourceLimit))
def test_compiler_keeps_the_original_cleanup_failure(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError]
) -> None:
    primary = kind("support query failed")
    fail = failing(primary, True)

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests.cleanup", "backend"), (STAGE,), ENCODED_STAGE, SemanticMapping.preserve(LANGUAGE)
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return fail(evaluation)

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            raise AssertionError("Failed support query must not lower.")

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> bool:
            raise AssertionError("Failed support query must not emit.")

    with pytest.raises(kind) as error:
        Compiler().compile(acceptor.ir, target=Backend(), evaluation=Evaluation())
    assert error.value is primary and primary.diagnostic.cleanup_failed
