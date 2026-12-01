"""Cleanup completes all owners and preserves primary failures, even after budget exhaustion."""

from dataclasses import dataclass

import pytest
from tests.test_word_configs import finite_identity

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.execution import Execution, Session
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, ResourceLimit, Undefined
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.foundation.semantics import (
    PENDING,
    AdaptedInput,
    Correspondence,
    InputCorrespondence,
    Observation,
    ObservedChunk,
    Pending,
    SemanticBinding,
    SemanticMapping,
    compose_bindings,
)
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION, subsequential_schema
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import PipelineStepper, WordSession, WordStepper


class Owner:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.closed = False
        self.closes = 0

    def close(self) -> None:
        self.closes += 1
        assert self.closes == 1, "An owner must not be closed twice by the framework."
        self.closed = True
        if self.error is not None:
            raise self.error


class Running(Owner):
    position = 0
    pending_size = 0
    failure: BaseException | None = None

    def feed(self, value: object, *, final: bool = False) -> object:
        if self.failure is not None:
            raise self.failure
        self.closed = final
        return value


class Input(Owner):
    pending_size = 0
    failure: BaseException | None = None

    def prepare(self, value: object, final: bool, evaluation: Evaluation) -> AdaptedInput:
        evaluation.consume(operations=1)
        if self.failure is not None:
            raise self.failure
        return AdaptedInput(value)

    def release(self, position: int, evaluation: Evaluation) -> int:
        return position


class Result(Owner):
    failure: BaseException | None = None

    def observe(
        self,
        value: object,
        provenance: Attribute,
        position: int,
        final: bool,
        evaluation: Evaluation,
    ) -> ObservedChunk:
        evaluation.consume(operations=1)
        if self.failure is not None:
            raise self.failure
        return ObservedChunk(value, position)


def binding(observation: Observation, input_: Input, result: Result | None = None) -> SemanticBinding:
    key, output = DefinitionKey("tests.cleanup", "input"), DefinitionKey("tests.cleanup", "result")
    return SemanticMapping(
        frozenset({WORD_FUNCTION}),
        input_map=key,
        result_observer=None if result is None else output,
    ).bind(
        observation,
        observation,
        inputs=InputCorrespondence(
            key,
            observation.input,
            observation.input,
            lambda v, _e: AdaptedInput(v),
            stream=lambda _e: input_,
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
        observer=None
        if result is None
        else Correspondence(
            output,
            observation.result,
            observation.result,
            lambda v, _p, _e: v,
            stream=lambda _e: result,
            result=INDEX_WORD_RESULT,
            accepts=INDEX_WORD_RESULT.definition,
        ),
    )


@pytest.mark.parametrize("chained", (False, True))
def test_partial_factory_failure_closes_all_opened_owners_without_hiding_resource_limit(chained: bool) -> None:
    source = finite_identity(FiniteSymbols[str](("a",)))
    observation = source.ir.observation
    assert observation is not None
    first = Input(ValueError("input cleanup failed"))
    kernel = Running(RuntimeError("kernel cleanup failed"))

    def fail(request: Evaluation) -> Input:
        request.consume(operations=1)
        request.consume(bytes=1000)
        return Input()

    second = DefinitionKey("tests.cleanup", "failing-factory")
    bindings = (
        binding(observation, first),
        SemanticMapping(frozenset({WORD_FUNCTION}), input_map=second).bind(
            observation,
            observation,
            inputs=InputCorrespondence(
                second,
                observation.input,
                observation.input,
                lambda v, _e: AdaptedInput(v),
                stream=fail,
                accepts=INDEX_WORD_INPUT,
                produces=INDEX_WORD_INPUT,
            ),
        ),
    )
    if chained:
        bindings = (
            compose_bindings(
                SemanticMapping(
                    frozenset({WORD_FUNCTION}), input_map=(DefinitionKey("tests.cleanup", "input"), second)
                ),
                observation,
                observation,
                bindings,
                Evaluation(),
            ),
        )
    request = Evaluation(ResourceBudget(max_bytes=128))
    with pytest.raises(ResourceLimit) as failed:
        Session(bindings, kernel, request, result=INDEX_WORD_RESULT)
    assert first.closes == kernel.closes == 1
    assert first.closed and kernel.closed
    assert 0 < request.usage.bytes <= 128
    details = dict(failed.value.diagnostic.details)
    assert "kernel cleanup failed" in details["cleanup_failures"]
    assert "input cleanup failed" in details["cleanup_failures"]


@pytest.mark.parametrize("where", ("input", "kernel", "observer"))
def test_execution_failure_preserves_its_diagnostic_and_closes_every_component(where: str) -> None:
    source = finite_identity(FiniteSymbols[str](("a",)))
    assert source.ir.observation is not None
    primary = ContractError("execution failed", diagnostic=Diagnostic("original", "execution failed", path=("op",)))
    input_, kernel, result = Input(ValueError("input close")), Running(RuntimeError("kernel close")), Result()
    {"input": input_, "kernel": kernel, "observer": result}[where].failure = primary
    request = Evaluation()
    stream = Session((binding(source.ir.observation, input_, result),), kernel, request, result=INDEX_WORD_RESULT)
    with pytest.raises(ContractError) as failed:
        stream.feed((0,))
    assert failed.value is primary and failed.value.diagnostic.code == "original"
    assert failed.value.diagnostic.path == ("op",)
    assert "cleanup_failures" in dict(failed.value.diagnostic.details)
    assert all(owner.closed and owner.closes == 1 for owner in (input_, kernel, result))
    usage = request.usage
    stream.close()
    stream.close()
    assert request.usage == usage and stream.closed


@pytest.mark.parametrize("failure", (False, True))
def test_kernel_wrapper_and_session_close_once_on_terminal_or_state_failure(failure: bool) -> None:
    source = finite_identity(FiniteSymbols[str](("a",)))
    kernel = Running(RuntimeError("close failed") if failure else None)
    registry = Kernels[MachineBody, object, object](DefinitionKey("tests.cleanup", "run"), STAGE)

    def check(_snapshot: object, _state: object, request: Evaluation) -> None:
        if failure:
            request.consume(operations=1)
            request.consume(bytes=1000)

    registry.register(
        Kernel(
            DefinitionKey("tests.cleanup", "kernel"),
            lambda _s: True,
            lambda _s, v, _e: v,
            stream=StreamKernel(lambda _s, _e: kernel, check_state=check),
        )
    )
    request = Evaluation()
    factory = registry.select_stream(source.ir, request)
    if failure:
        with pytest.raises(ResourceLimit):
            with request.allowance(ResourceBudget(max_bytes=128)):
                factory()
    else:
        stream = Session((), factory(), request, result=INDEX_WORD_RESULT)
        assert stream.feed((0,), final=True) == (0,)
        stream.close()
        assert stream.closed
    assert kernel.closed and kernel.closes == 1


def test_kernel_releases_owner_when_it_terminates_before_input_end() -> None:
    class EarlyTerminal(Running):
        def feed(self, value: object, *, final: bool = False) -> object:
            return super().feed(value, final=True)

    source = finite_identity(FiniteSymbols[str](("a",)))
    owner = EarlyTerminal()
    registry = Kernels[MachineBody, object, object](DefinitionKey("tests.cleanup", "early"), STAGE)
    registry.register(
        Kernel(
            DefinitionKey("tests.cleanup", "early-kernel"),
            lambda _s: True,
            lambda _s, v, _e: v,
            stream=StreamKernel(lambda _s, _e: owner),
        )
    )
    stream = registry.select_stream(source.ir, Evaluation())()
    assert stream.feed(()) == ()
    assert stream.closed and owner.closes == 1
    stream.close()
    assert owner.closes == 1


def test_uncommitted_final_word_keeps_contract_failure_when_close_fails() -> None:
    class Uncommitted(Running):
        def feed(self, value: object, *, final: bool = False) -> Pending:
            return PENDING

    domain = FiniteSymbols[str](("a",))
    owner = Uncommitted(ValueError("uncommitted close"))
    request = Evaluation()
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    kernels = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("tests.cleanup", "uncommitted"), STAGE, inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT
    )
    kernels.register(
        Kernel(kernels.operation, lambda _: True, lambda _s, _v, _e: (), stream=StreamKernel(lambda _s, _e: owner))
    )
    runtime.register(kernels.operation, MachineIR, kernels)
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain, runtime=runtime) as b:
        b.set_initial(b.state())
        source = b.finish()
    stream = source.stream(evaluation=request)
    with pytest.raises(ContractError, match="terminal|finished") as failed:
        stream.finish()
    assert "uncommitted close" in dict(failed.value.diagnostic.details)["cleanup_failures"]
    assert stream.closed and owner.closes == 1
    stream.close()
    assert owner.closes == 1


@dataclass(frozen=True)
class Provider:
    schema: MachineSchema
    input_encoding: ScalarEncoding
    output_encoding: ScalarEncoding
    factory: PureFunction[[Evaluation], WordStepper]
    defined: bool = False

    def open(self, evaluation: Evaluation) -> WordStepper:
        return self.factory(evaluation)


class Steps(Owner):
    failure: BaseException | None = None

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...]:
        if self.failure is not None:
            raise self.failure
        return (event,)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...]:
        return ()


class PartialSteps(Owner):
    def __init__(
        self, *, error: BaseException | None = None, reject_step: bool = False, reject_finish: bool = False
    ) -> None:
        super().__init__(error)
        self.reject_step = reject_step
        self.reject_finish = reject_finish

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        return None if self.reject_step else (event,)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        return None if self.reject_finish else ()


def test_single_cleanup_failure_preserves_exception_and_closes_remaining_owners() -> None:
    primary = Undefined("close failed", diagnostic=Diagnostic("extension-close", "close failed", path=("owner",)))
    first, second = Owner(primary), Owner()
    request = Evaluation(ResourceBudget(max_operations=0, max_bytes=0))
    with pytest.raises(Undefined) as failed:
        close_all((first, second), request)
    assert failed.value is primary and first.closes == second.closes == 1
    assert primary.diagnostic.cleanup_failed
    assert primary.diagnostic.code == "extension-close" and primary.diagnostic.path == ("owner",)
    assert "close failed" in dict(primary.diagnostic.details)["cleanup_failures"]
    assert request.usage.operations == request.usage.bytes == 0


@pytest.mark.parametrize("chunked", (False, True))
@pytest.mark.parametrize("defined", (False, True))
@pytest.mark.parametrize("prefix_rejects", (False, True))
@pytest.mark.parametrize("when", ("step-reject", "finish-reject", "finish-accept"))
def test_primary_cleanup_undefined_cannot_be_hidden_by_word_composition(
    chunked: bool, defined: bool, prefix_rejects: bool, when: str
) -> None:
    domain = FiniteSymbols[str](("a",))
    schema = subsequential_schema(domain.type, domain.type)
    primary = Undefined("close failed", diagnostic=Diagnostic("extension-close", "close failed", path=("owner",)))
    first = PartialSteps(reject_finish=prefix_rejects)
    second = PartialSteps(error=primary, reject_step=when == "step-reject", reject_finish=when == "finish-reject")
    third = Steps()
    factors = (
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: first), defined),
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: second), defined),
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: third), defined),
    )
    source = Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda e: PipelineStepper(factors, e)))
    request = Evaluation()
    stream = WordSession(source, request)
    with pytest.raises(Undefined) as failed:
        if chunked:
            assert stream.feed((0,)) is PENDING
            stream.feed((), final=True)
        else:
            stream.feed((0,), final=True)
    assert failed.value.diagnostic.cleanup_failed
    assert failed.value.diagnostic.code == "extension-close" and failed.value.diagnostic.path == ("owner",)
    assert stream.closed and first.closes == second.closes == third.closes == 1
    stream.close()
    assert first.closes == second.closes == third.closes == 1
    assert any(diagnostic.code == "cleanup-failure" for diagnostic in request.diagnostics)


def test_diagnostic_text_does_not_turn_semantic_undefined_into_cleanup_failure() -> None:
    domain = FiniteSymbols[str](("a",))
    schema = subsequential_schema(domain.type, domain.type)
    first, second = PartialSteps(reject_finish=True), Steps()
    second.failure = Undefined(
        "partial expression",
        diagnostic=Diagnostic("expression-domain", "undefined", (("cleanup_failures", "extension detail"),)),
    )
    factors = (
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: first)),
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: second)),
    )
    source = Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda e: PipelineStepper(factors, e)))
    stream = WordSession(source, Evaluation())
    assert stream.feed((0,), final=True) is None
    assert stream.closed and first.closes == second.closes == 1


def test_speculative_undefined_result_cannot_hide_cleanup_failure() -> None:
    domain = FiniteSymbols[str](("a",))
    schema = subsequential_schema(domain.type, domain.type)
    first, second = Steps(), Steps(ValueError("downstream close"))
    second.failure = Undefined("undefined expression", diagnostic=Diagnostic("expression-domain", "undefined"))
    factors = (
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: first)),
        Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda _e: second)),
    )
    source = Provider(schema, domain.encoding, domain.encoding, PureFunction(lambda e: PipelineStepper(factors, e)))
    request = Evaluation()
    stream = WordSession(source, request)
    with pytest.raises(Undefined) as failed:
        stream.feed((0,))
    assert "downstream close" in dict(failed.value.diagnostic.details)["cleanup_failures"]
    assert stream.closed and first.closes == second.closes == 1


@pytest.mark.parametrize("initialization", (False, True))
def test_word_pipeline_cleanup_keeps_primary_failure_and_releases_other_factors(initialization: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    schema = subsequential_schema(domain.type, domain.type)
    encoding = domain.encoding
    first, second = Steps(ValueError("first close")), Steps()
    primary = ResourceLimit("word failure")

    def open_second(_request: Evaluation) -> WordStepper:
        if initialization:
            raise primary
        return second

    factors = (
        Provider(schema, encoding, encoding, PureFunction(lambda _e: first)),
        Provider(schema, encoding, encoding, PureFunction(open_second)),
    )
    request = Evaluation()
    if initialization:
        with pytest.raises(ResourceLimit) as failed:
            PipelineStepper(factors, request)
        assert failed.value is primary and second.closes == 0
    else:
        first.failure = primary
        provider = Provider(schema, encoding, encoding, PureFunction(lambda e: PipelineStepper(factors, e)))
        session = WordSession(provider, request)
        with pytest.raises(ResourceLimit) as failed:
            session.feed((0,), final=True)
        assert failed.value.diagnostic.code == "ResourceLimit"
        assert session.closed and second.closes == 1
        session.close()
    assert first.closes == 1
    assert "first close" in dict(failed.value.diagnostic.details)["cleanup_failures"]
