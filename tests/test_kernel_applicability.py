"""Candidate failures have the same meaning at every kernel applicability boundary."""

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import (
    ContractError,
    DiagnosticError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT


@pytest.mark.parametrize("boundary", ("supports", "capability", "argument"))
@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
@pytest.mark.parametrize("priority", (0, 10))
def test_unavailable_applicability_is_local_and_equal_priority_ambiguity_is_preserved(
    acceptor: ExistentialAcceptor[str], boundary: str, kind: type[DiagnosticError], priority: int
) -> None:
    request = Evaluation()
    executions: list[str] = []
    registry = Kernels[MachineBody, tuple[int, ...], bool](
        LANGUAGE, STAGE, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT
    )
    optional = DefinitionKey("tests.applicability", "optional")

    def unavailable() -> bool:
        request.consume(operations=7, bytes=16)
        raise kind("Optional provider is unavailable.")

    registry.register(
        Kernel(
            optional,
            lambda _: unavailable() if boundary == "supports" else True,
            lambda _s, _a, _e: pytest.fail("An inapplicable kernel must never execute."),
            priority=priority,
            capabilities=(Capability(DefinitionKey("tests.applicability", "provider"), lambda _: unavailable()),)
            if boundary == "capability"
            else (),
            supports_argument=(lambda _s, _a, _e: unavailable()) if boundary == "argument" else None,
        )
    )
    with pytest.raises(kind, match="Optional provider is unavailable"):
        registry.run(acceptor, (), request)
    assert request.usage.operations >= 7 and request.usage.bytes >= 16
    assert any(
        dict(d.details).get("kernel") == str(optional) and dict(d.details).get("phase") == "applicability"
        for d in request.diagnostics
    )

    def execute() -> bool:
        executions.append("available")
        return True

    for name in ("available", "tie"):
        registry.register(
            Kernel(DefinitionKey("tests.applicability", name), lambda _: True, lambda _s, _a, _e: execute())
        )
        if name == "available":
            assert registry.run(acceptor, (), request)
        else:
            with pytest.raises(ContractError, match="Ambiguous kernels"):
                registry.run(acceptor, (), request)
    assert executions == ["available"]
    assert request.usage.operations >= 21 and request.usage.bytes >= 48


@pytest.mark.parametrize("boundary", ("supports", "capability"))
def test_optional_provider_does_not_disable_standard_acceptance(
    acceptor: ExistentialAcceptor[str], boundary: str
) -> None:
    registry = acceptance_kernels()
    assert registry.run(acceptor, (), Evaluation())

    def unavailable() -> bool:
        raise MissingImplementation("Optional provider is unavailable.")

    registry.register(
        Kernel(
            DefinitionKey("tests.applicability", "optional-native"),
            lambda _: unavailable() if boundary == "supports" else True,
            lambda _s, _a, _e: pytest.fail("An inapplicable kernel must never execute."),
            priority=1000,
            capabilities=(Capability(DefinitionKey("tests.applicability", "provider"), lambda _: unavailable()),)
            if boundary == "capability"
            else (),
        )
    )
    assert registry.run(acceptor, (), Evaluation())


@pytest.mark.parametrize("boundary", ("supports", "capability", "argument", "execution"))
@pytest.mark.parametrize("kind", (ContractError, ResourceLimit))
def test_fatal_kernel_failures_do_not_fall_back(
    acceptor: ExistentialAcceptor[str], boundary: str, kind: type[DiagnosticError]
) -> None:
    request = Evaluation()
    registry = Kernels[MachineBody, tuple[int, ...], bool](
        LANGUAGE, STAGE, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT
    )
    primary = kind("Fatal kernel failure.")

    def fail() -> bool:
        request.consume(operations=7, bytes=16)
        raise primary

    registry.register(
        Kernel(
            DefinitionKey("tests.applicability", "fatal"),
            lambda _: fail() if boundary == "supports" else True,
            lambda _s, _a, _e: fail(),
            priority=10,
            capabilities=(Capability(DefinitionKey("tests.applicability", "provider"), lambda _: fail()),)
            if boundary == "capability"
            else (),
            supports_argument=(lambda _s, _a, _e: fail()) if boundary == "argument" else None,
        )
    )
    registry.register(
        Kernel(
            DefinitionKey("tests.applicability", "fallback"),
            lambda _: True,
            lambda _s, _a, _e: pytest.fail("Fatal failures must not select another kernel."),
        )
    )
    with pytest.raises(kind) as failed:
        registry.run(acceptor, (), request)
    assert failed.value is primary
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
def test_selected_execution_failure_does_not_retry_another_kernel(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError]
) -> None:
    registry = acceptance_kernels()
    calls: list[str] = []

    def execute() -> bool:
        calls.append("selected")
        raise kind("Selected execution failed.")

    registry.register(
        Kernel(
            DefinitionKey("tests.applicability", "selected"),
            lambda _: True,
            lambda _s, _a, _e: execute(),
            priority=1000,
        )
    )
    with pytest.raises(kind, match="Selected execution failed"):
        registry.run(acceptor, (), Evaluation())
    assert calls == ["selected"]
