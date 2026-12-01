"""An unavailable registration excludes that candidate, not its enclosing capability or search."""

from dataclasses import replace

import pytest
from tests.test_cleanup_selection import failing
from tests.test_planning_search import ENTER, FINISH, PREPARE, READY, Body, End, Middle, finish, middle, prepare
from tests.test_stream_contracts import fixture as lexical_source

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lexer import kernels as lexer_kernels
from naughtynodes.encoded.lowering.from_machine import CONTRACT, lower
from naughtynodes.encoded.operations import acceptance_kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import (
    ContractError,
    DiagnosticError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import LegalizationContract
from naughtynodes.machine.operations import acceptance_kernels as machine_acceptance_kernels
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import Assessment, Checker, Checkers, FiniteControl, Proven, Unknown, UnknownCause, Verdict
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.target_contracts import Support, SupportReport

FAILURES = (
    (MissingImplementation, False),
    (PreconditionError, False),
    (ContractError, False),
    (ResourceLimit, False),
    (MissingImplementation, True),
    (PreconditionError, True),
)


@pytest.mark.parametrize("kind,cleanup", FAILURES)
@pytest.mark.parametrize("kernel", (False, True))
def test_combined_capabilities_preserve_applicability_and_fatal_failures(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, kernel: bool
) -> None:
    request = Evaluation()
    primary = kind("Optional capability is unavailable.")
    fail = failing(primary, cleanup)
    calls: list[str] = []

    def available(_snapshot: Snapshot[MachineBody]) -> bool:
        calls.append("available")
        return True

    key = DefinitionKey("tests.composed-candidates", "provider")
    first = Capability[MachineBody, bool](key, lambda _: fail(request))
    second = Capability(key, available)
    combined = first.combine(second, first)
    snapshot = request.snapshot(acceptor)
    registry = Kernels[MachineBody, None, bool](key, STAGE)
    registry.register(Kernel(key, lambda _: True, lambda _s, _a, _e: True, capabilities=(combined,)))

    def run() -> bool:
        return registry.run(acceptor, None, request) if kernel else combined.require(snapshot)

    if cleanup or kind in (ContractError, ResourceLimit):
        with pytest.raises(kind) as error:
            run()
        assert error.value is primary and not calls
    else:
        assert run() is True and calls == ["available"]
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("reverse", (False, True))
def test_exhausted_capabilities_preserve_the_unmet_condition_and_original_diagnostic(
    acceptor: ExistentialAcceptor[str], reverse: bool
) -> None:
    request = Evaluation()
    key = DefinitionKey("tests.composed-candidates", "exhausted")
    unavailable, unproven = MissingImplementation("absent"), PreconditionError("not proven")
    first = Capability[object, bool](key, lambda _: failing(unavailable, False)(request))
    second = Capability[object, bool](key, lambda _: failing(unproven, False)(request))
    empty = Capability[object, bool](key, lambda _: None)
    combined = second.combine(empty, first) if reverse else first.combine(empty, second)
    snapshot = request.snapshot(acceptor)
    with pytest.raises(PreconditionError) as error:
        combined.resolve(snapshot)
    assert error.value is unproven
    with pytest.raises(MissingImplementation) as error:
        first.combine(empty).require(snapshot)
    assert error.value is unavailable
    assert empty.combine(Capability(key, lambda _: None)).resolve(snapshot) is None
    assert request.usage.operations >= 21 and request.usage.bytes >= 48


@pytest.mark.parametrize("kind,cleanup", FAILURES)
@pytest.mark.parametrize("phase", ("applicability", "construction"))
@pytest.mark.parametrize("api", ("lower", "satisfy", "compiler", "execution"))
def test_optional_lowering_does_not_disable_other_routes(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, phase: str, api: str
) -> None:
    request, planner, checks = Evaluation(), Planner(), Checkers()
    primary = kind("Optional lowering is unavailable.")
    fail = failing(primary, cleanup)
    definition = DefinitionKey("tests.composed-candidates", "optional-lowering")

    def unavailable(_source: MachineIR) -> EncodedIR:
        if phase == "construction":
            fail(request)
        pytest.fail("An inapplicable lowering must not be constructed.")

    planner.register(
        replace(CONTRACT, definition=definition),
        unavailable,
        supports=lambda _: fail(request) if phase == "applicability" else True,
        priority=10,
    )
    planner.register(CONTRACT, lower)

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests.composed-candidates", "backend"),
            CONTRACT.inputs,
            CONTRACT.output,
            CONTRACT.semantic_mapping,
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(Support.NEEDS_LOWERING)

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            pytest.fail("The backend requires a registered lowering.")

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> bool:
            return acceptance_kernels().run(target, (), evaluation)

    def run() -> bool:
        if api == "compiler":
            return Compiler(planner=planner, checkers=checks).compile(acceptor, target=Backend(), evaluation=request)
        if api == "execution":
            runtime = Execution[tuple[int, ...], bool](
                LANGUAGE, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
            )
            runtime.register(definition, EncodedIR, acceptance_kernels())
            return runtime.plan(acceptor).run((), request)
        target = (
            planner.lower(acceptor.ir, EncodedIR, evaluation=request)
            if api == "lower"
            else planner.satisfy(acceptor.ir, EncodedIR, (), checks, request)
        )
        return acceptance_kernels().run(target, (), request)

    if cleanup or kind in (ContractError, ResourceLimit):
        with pytest.raises(kind) as error:
            run()
        assert error.value is primary
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    else:
        assert run()
        assert any(
            d.code == "excluded-lowering" and d.message == str(definition) and dict(d.details).get("phase") == phase
            for d in request.diagnostics
        )
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
@pytest.mark.parametrize("phase", ("applicability", "construction"))
def test_optional_preparation_does_not_disable_a_valid_repair(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], phase: str
) -> None:
    from tests.test_planning_search import READY

    request, planner = Evaluation(), Planner()
    fail = failing(kind("Optional preparation is unavailable."), False)

    def unavailable(_source: Middle) -> Middle:
        if phase == "construction":
            fail(request)
        pytest.fail("An inapplicable preparation must not be constructed.")

    planner.register_preparation(
        replace(PREPARE, definition=DefinitionKey("tests.composed-candidates", "optional-repair")),
        unavailable,
        provides=(READY,),
        supports=lambda _: fail(request) if phase == "applicability" else True,
        priority=10,
    )
    planner.register_preparation(PREPARE, prepare, provides=(READY,))
    result = planner.satisfy(middle(acceptor.ir), Middle, (), Checkers(), request, capabilities=(READY,))
    assert request.snapshot(result).body.ready
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
def test_unresolved_postcondition_keeps_the_repair_available(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError]
) -> None:
    request, planner = Evaluation(), Planner()
    fail = failing(kind("The layout is not ready yet."), False)

    def resolve(snapshot: Snapshot[object]) -> bool:
        assert isinstance(snapshot.body, Body)
        return True if snapshot.body.ready else fail(request)

    ready = Capability(DefinitionKey("tests.composed-candidates", "ready"), resolve)
    planner.register_preparation(PREPARE, prepare, provides=(ready,))
    result = planner.satisfy(middle(acceptor.ir), Middle, (), Checkers(), request, capabilities=(ready,))
    assert request.snapshot(result).body.ready
    assert any(dict(d.details).get("phase") == "postconditions" for d in request.diagnostics)
    assert request.usage.operations >= 14 and request.usage.bytes >= 32


def test_postconditions_are_checked_at_verification_and_resource_failure_stops_lowering(
    acceptor: ExistentialAcceptor[str],
) -> None:
    request, planner, checks = Evaluation(), Planner(), Checkers()
    fail = failing(ResourceLimit("Postcondition analysis exhausted its budget."), False)
    source = middle(acceptor.ir)
    inspected: list[Snapshot[object]] = []
    targets: list[End] = []

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert isinstance(snapshot.body, Body) and snapshot.body.ready
        inspected.append(snapshot)
        return fail(evaluation)

    checks.register(
        Checker(
            DefinitionKey("tests.composed-candidates", "limited-analysis"),
            FiniteControl,
            source.stage,
            inspect,
        ),
        trusted=True,
    )

    def lower(source: Middle) -> End:
        result = finish(source)
        targets.append(result)
        return result

    planner.register_preparation(PREPARE, prepare, establishes=(FiniteControl,))
    planner.register(FINISH, lower, supports=lambda source: source.ready)
    with pytest.raises(ResourceLimit, match="Postcondition analysis"):
        planner.satisfy(source, End, (), checks, request)
    assert len(inspected) == len(targets) == 1
    assert not targets[0].reference.cached
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind,cleanup", FAILURES)
@pytest.mark.parametrize("lowered", (False, True))
def test_final_candidate_filter_retains_repairs_and_fatal_failures(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, lowered: bool
) -> None:
    request, planner = Evaluation(), Planner()
    primary = kind("The candidate still needs preparation.")
    fail = failing(primary, cleanup)
    planner.register(ENTER, middle)
    planner.register_preparation(PREPARE, prepare, provides=(READY,))
    source = acceptor.ir if lowered else middle(acceptor.ir)

    def accept(candidate: Middle) -> bool:
        return True if candidate.ready else fail(request)

    search = planner.search(source, Middle, request, accept=accept, capabilities=(READY,), checkers=Checkers())
    if cleanup or kind in (ContractError, ResourceLimit):
        with pytest.raises(kind) as error:
            list(search)
        assert error.value is primary
    else:
        candidates = [candidate for group in search for candidate in group]
        assert len(candidates) == 1
        candidates[0].verify(source, Checkers(), request)
        assert request.snapshot(candidates[0].target).body.ready
        assert any(d.code == "excluded-candidate" and d.message == str(primary) for d in request.diagnostics)
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind,cleanup", FAILURES)
@pytest.mark.parametrize("priority", (-100, 100))
def test_optional_execution_representation_does_not_disable_surface_queries(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, priority: int
) -> None:
    request = Evaluation()
    primary = kind("Optional representation is unavailable.")
    fail = failing(primary, cleanup)
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(
        DefinitionKey("tests.composed-candidates", "optional-representation"),
        MachineIR,
        machine_acceptance_kernels(),
        supports=lambda _: fail(request),
        priority=priority,
    )
    # No candidate has been discovered when this applicability check runs;
    # resource exhaustion must propagate rather than become an exclusion.
    runtime.register(DefinitionKey("tests.composed-candidates", "available"), MachineIR, machine_acceptance_kernels())
    source = replace(acceptor, runtime=runtime)
    if cleanup or kind in (ContractError, ResourceLimit):
        with pytest.raises(kind) as error:
            source.accepts((), evaluation=request)
        assert error.value is primary
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    else:
        assert source.accepts((), evaluation=request)
        assert any(d.code == "excluded-candidate" for d in request.diagnostics)
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind,cleanup", FAILURES)
@pytest.mark.parametrize("boundary", ("supports", "capability"))
@pytest.mark.parametrize("fallback", (False, True))
def test_checker_applicability_excludes_only_the_candidate(
    acceptor: ExistentialAcceptor[str], kind: type[DiagnosticError], cleanup: bool, boundary: str, fallback: bool
) -> None:
    request, checks = Evaluation(), Checkers(cache_size=0)
    primary = kind("Optional checker is unavailable.")
    fail = failing(primary, cleanup)
    calls: list[str] = []

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        calls.append("fallback")
        return Assessment(Verdict.PROVEN)

    checks.register(
        Checker(
            DefinitionKey("tests.composed-candidates", "optional-checker"),
            FiniteControl,
            STAGE,
            lambda _s, _e: pytest.fail("An inapplicable checker must not execute."),
            supports=lambda _: fail(request) if boundary == "supports" else True,
            capabilities=(Capability(DefinitionKey("tests.composed-candidates", "condition"), lambda _: fail(request)),)
            if boundary == "capability"
            else (),
            priority=10,
        ),
        trusted=True,
    )
    if fallback:
        checks.register(
            Checker(DefinitionKey("tests.composed-candidates", "fallback-checker"), FiniteControl, STAGE, inspect),
            trusted=True,
        )
    if cleanup or kind is ContractError:
        with pytest.raises(kind) as error:
            checks.evaluate(acceptor, FiniteControl, request)
        assert error.value is primary and not calls
    else:
        result = checks.evaluate(acceptor, FiniteControl, request)
        if fallback and kind is not ResourceLimit:
            assert isinstance(result, Proven) and calls == ["fallback"]
            result.evidence.verify(request.snapshot(acceptor), FiniteControl)
        else:
            assert isinstance(result, Unknown) and not calls
            assert result.cause is (
                UnknownCause.RESOURCE_LIMIT
                if kind is ResourceLimit
                else UnknownCause.UNSUPPORTED
                if kind is MissingImplementation
                else UnknownCause.INCONCLUSIVE
            )
            assert checks.known(request.snapshot(acceptor), FiniteControl, request) is None
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
@pytest.mark.parametrize("cleanup", (False, True))
def test_stream_representation_filter_uses_the_same_applicability_boundary(
    kind: type[DiagnosticError], cleanup: bool
) -> None:
    source, request = lexical_source(), Evaluation()
    primary = kind("Optional streaming representation is unavailable.")
    fail = failing(primary, cleanup)
    runtime = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, Planner(), inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(
        DefinitionKey("tests.composed-candidates", "optional-stream"),
        EncodedIR,
        lexer_kernels(),
        supports=lambda _: fail(request),
    )
    runtime.register(DefinitionKey("tests.composed-candidates", "stream"), EncodedIR, lexer_kernels())
    if cleanup:
        with pytest.raises(kind) as error:
            runtime.stream(source, request)
        assert error.value is primary
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    else:
        stream = runtime.stream(source, request)
        result = stream.feed((0,), final=True)
        assert isinstance(result, Tokenization) and result.tokens and stream.closed
        assert any(d.code == "excluded-candidate" for d in request.diagnostics)
    assert request.usage.operations >= 7 and request.usage.bytes >= 16
