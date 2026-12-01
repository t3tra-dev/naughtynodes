"""Semantic integers and internal indices must not be connected by a Python cast."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.encoded.lowering import reindex_transducer
from naughtynodes.encoded.operations import transduction_kernels as encoded_kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.semantics import (
    PENDING,
    Continuation,
    Observation,
    Pending,
    ResultContract,
    SemanticMapping,
    compare_observations,
)
from naughtynodes.machine.operations import transduction_kernels
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, TransducerRelation
from naughtynodes.machine.words import kernels as word_kernels
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import (
    INDEX_WORD_INPUT,
    INDEX_WORD_RESULT,
    SYMBOL_WORD_INPUT,
    SYMBOL_WORD_RESULT,
    WORD_FUNCTION,
    pipeline_schema,
    subsequential_schema,
)
from naughtynodes.transition import MachineSchema


def machine() -> FunctionalWordTransducer[int, int]:
    domain = FiniteSymbols[int]((1, 0))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as builder:
        start, final = builder.state(), builder.state()
        builder.set_initial(start)
        builder.set_final(final, output=builder.word((0,)))
        builder.transition(source=start, input=builder.symbol(1), output=builder.word((1,)), target=final)
        return builder.finish()


@dataclass(frozen=True)
class ObservedWords:
    """A terminal observation may use a different domain from transition emissions."""

    schema: MachineSchema
    result: tuple[int, ...] | None


@dataclass
class ObservedStream:
    result: tuple[int, ...] | None
    evaluation: Evaluation
    closed: bool = False
    position: int = 0
    pending_size: int = 0

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> tuple[int, ...] | None | Pending:
        self.evaluation.consume(operations=1 + len(value))
        self.position += len(value)
        self.closed = final
        return self.result if final else PENDING

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("output", ((0,), (), None))
def test_word_facade_decodes_the_observation_domain_in_batch_and_stream(output: tuple[int, ...] | None) -> None:
    inputs = FiniteSymbols[str](("a",))
    emitted = FiniteSymbols[str](("x",), context=inputs.context)
    observed = FiniteSymbols[str](("y",), context=inputs.context)
    observation = Observation(WORD_FUNCTION, inputs.type, word_type(observed.type))
    schema = replace(
        subsequential_schema(inputs.type, emitted.type),
        terminal=DefinitionKey("tests.representations", "observed-terminal"),
        observation=observation,
    )
    source = MachineIR.from_relation(ObservedWords(schema, output))

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], request: Evaluation) -> tuple[int, ...] | None:
        relation = snapshot.body.relation
        assert isinstance(relation, ObservedWords)
        request.consume(operations=1 + len(word))
        return relation.result

    def open_(snapshot: Snapshot[MachineBody], request: Evaluation) -> ObservedStream:
        relation = snapshot.body.relation
        assert isinstance(relation, ObservedWords)
        request.consume(bytes=32)
        return ObservedStream(relation.result, request)

    kernels = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("tests.representations", "observed-words"),
        STAGE,
        inputs=INDEX_WORD_INPUT,
        result=INDEX_WORD_RESULT,
    )
    kernels.register(
        Kernel(
            DefinitionKey("tests.representations", "observed-words-implementation"),
            lambda s: isinstance(s.body.relation, ObservedWords),
            run,
            stream=StreamKernel(open_),
        )
    )
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.representations", "observed-machine"), MachineIR, kernels)
    assert runtime.plan(source).run((), Evaluation()) == output
    with pytest.raises(ContractError, match="observation"):
        FunctionalWordTransducer(inputs, emitted, source, runtime=runtime)
    facade = FunctionalWordTransducer(inputs, observed, source, runtime=runtime)
    expected = None if output is None else tuple("y" for _ in output)
    result = facade.transduce(("a",))
    assert result == expected
    SYMBOL_WORD_RESULT.check(observation.result, result, Evaluation())
    stream = facade.stream()
    assert isinstance(stream.feed(("a",)), Pending)
    assert stream.finish() == expected and stream.closed
    # The step-level composition needs a separate adapter; the facade's
    # observable result does not redefine the transition output representation.
    with pytest.raises(ContractError, match="partial word observations"):
        pipeline_schema((schema,))


@pytest.mark.parametrize("change", ("parameters", "meaning", "absent"))
def test_word_facade_requires_the_complete_observation(change: str) -> None:
    source = machine()
    observation = source.ir.observation
    assert observation is not None
    changed = (
        replace(observation, parameters=(("policy", "custom"),))
        if change == "parameters"
        else replace(observation, meaning=DefinitionKey("tests.representations", "other-observation"))
        if change == "meaning"
        else None
    )
    ir = MachineIR.from_relation(ObservedWords(replace(source.ir.schema, observation=changed), (0,)))
    with pytest.raises(ContractError, match="observation"):
        FunctionalWordTransducer(source.input_domain, source.output_domain, ir)


@pytest.mark.parametrize("output", ((17,), (), None))
def test_semantic_runtime_is_bound_once_for_batch_and_stream(output: tuple[int, ...] | None) -> None:
    inputs = FiniteSymbols[int]((1, 0))
    outputs = FiniteSymbols[int]((17, 0), context=inputs.context)
    source = MachineIR.from_relation(ObservedWords(subsequential_schema(inputs.type, outputs.type), output))
    chunks: list[tuple[int, ...]] = []

    def run(_snapshot: Snapshot[MachineBody], word: tuple[int, ...], request: Evaluation) -> tuple[int, ...] | None:
        assert word == (1, 0)
        request.consume(operations=len(word))
        return output

    def chunk(
        _snapshot: Snapshot[MachineBody],
        _state: Continuation[tuple[int, ...], tuple[int, ...] | None],
        word: tuple[int, ...],
        _final: bool,
        request: Evaluation,
    ) -> None:
        request.consume(operations=len(word), bytes=8 * len(word))
        chunks.append(word)

    kernels = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("tests.representations", "semantic-batch-stream"),
        STAGE,
        inputs=SYMBOL_WORD_INPUT,
        result=SYMBOL_WORD_RESULT,
    )
    kernels.register(
        Kernel(
            kernels.operation,
            lambda _: True,
            run,
            stream=StreamKernel(lambda _s, e: ObservedStream(output, e), check_chunk=chunk),
        )
    )
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=SYMBOL_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    runtime.register(kernels.operation, MachineIR, kernels)
    model = FunctionalWordTransducer(inputs, outputs, source, runtime=runtime)
    request = Evaluation()
    assert model.transduce(iter((1, 0)), evaluation=request) == output
    stream = model.stream(evaluation=request)
    assert isinstance(stream.feed(iter((1,))), Pending)
    assert isinstance(stream.feed(iter((0,))), Pending)
    assert stream.finish() == output
    assert chunks == [(1,), (0,), ()]
    assert stream.closed and stream.position == 2


def symbol_kernel(
    source: FunctionalWordTransducer[int, int], calls: list[str], *, inputs: bool, outputs: bool
) -> Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]:
    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], request: Evaluation) -> tuple[int, ...] | None:
        calls.append("run")
        relation = snapshot.body.relation
        assert isinstance(relation, TransducerRelation)
        value = tuple(source.input_domain.encode(v, request) for v in word) if inputs else word
        with native_errors(request):
            result = relation.storage.run(value, limits(request))
        charge(request, result.usage)
        if result.output is None:
            return None
        return (
            tuple(source.output_domain.decode(v, request) for v in result.output) if outputs else tuple(result.output)
        )

    def open_(
        _snapshot: Snapshot[MachineBody], _request: Evaluation
    ) -> Continuation[tuple[int, ...], tuple[int, ...] | None]:
        calls.append("open")
        pytest.fail("An incompatible stream must be excluded before opening it.")

    registry = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("tests.representations", "symbols"),
        STAGE,
        inputs=SYMBOL_WORD_INPUT if inputs else INDEX_WORD_INPUT,
        result=SYMBOL_WORD_RESULT if outputs else INDEX_WORD_RESULT,
    )
    registry.register(
        Kernel(DefinitionKey("tests.representations", "symbols-impl"), lambda _: True, run, stream=StreamKernel(open_))
    )
    return registry


@pytest.mark.parametrize("inputs, outputs", ((True, False), (False, True), (True, True)))
def test_overlapping_integer_representations_are_excluded_before_batch_or_stream_execution(
    inputs: bool, outputs: bool
) -> None:
    source = machine()
    calls: list[str] = []
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    runtime.register(
        DefinitionKey("tests.representations", "incompatible"),
        MachineIR,
        symbol_kernel(source, calls, inputs=inputs, outputs=outputs),
        priority=20,
    )
    runtime.register(DefinitionKey("tests.representations", "native"), MachineIR, transduction_kernels(), priority=10)
    runtime.register(DefinitionKey("tests.representations", "steps"), MachineIR, word_kernels())
    facade = replace(source, runtime=runtime)
    request = Evaluation()
    assert facade.transduce((1,), evaluation=request) == source.transduce((1,)) == (1, 0)
    assert calls == []
    excluded = [d for d in request.diagnostics if d.code == "representation-mismatch"]
    assert excluded and {"actual", "expected", "implementation"} <= dict(excluded[0].details).keys()
    stream = facade.stream()
    assert isinstance(stream.feed((1,)), Pending)
    assert stream.finish() == (1, 0) and stream.closed
    assert calls == []


def test_facade_binds_its_own_representation_even_when_python_types_are_identical() -> None:
    source = machine()
    calls: list[str] = []
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    kernels = symbol_kernel(source, calls, inputs=False, outputs=True)
    runtime.register(DefinitionKey("tests.representations", "semantic-output"), MachineIR, kernels)
    assert kernels.run(source, (0,), Evaluation()) == (1, 0)
    assert runtime.plan(source.ir).run((0,), Evaluation()) == (1, 0)
    with pytest.raises(ContractError, match="caller"):
        replace(source, runtime=runtime)
    with pytest.raises(ContractError, match="caller"):
        replace(source, runtime=runtime).transduce((1,))


def test_explicit_correspondences_restore_semantic_integer_words() -> None:
    source = machine()
    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, planner, inputs=SYMBOL_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    # Same Python signature, incompatible value representation. The explicit route wins.
    runtime.register(DefinitionKey("tests.representations", "direct"), MachineIR, transduction_kernels(), priority=20)
    runtime.register(DefinitionKey("tests.representations", "adapted"), EncodedIR, encoded_kernels())
    for word in ((), (1,), (0,), (1, 1)):
        assert replace(source, runtime=runtime).transduce(word) == source.transduce(word)


def test_missing_input_declaration_and_disconnected_result_observer_are_rejected() -> None:
    source = machine()
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    unspecified = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("tests.representations", "unspecified"), STAGE, result=INDEX_WORD_RESULT
    )
    with pytest.raises(ContractError, match="input representation"):
        runtime.register(DefinitionKey("tests.representations", "missing"), MachineIR, unspecified)
    runtime.register(
        DefinitionKey("tests.representations", "wrong-result"),
        MachineIR,
        symbol_kernel(source, [], inputs=False, outputs=True),
    )
    with pytest.raises(MissingImplementation, match="query result"):
        runtime.plan(source.ir).run((0,), Evaluation())
    call = reindex_transducer.lower(source.ir).reference.plan
    assert call is not None and call.semantics is not None and call.semantics.observer is not None
    with pytest.raises(ContractError, match="value representations"):
        replace(call.semantics, observer=replace(call.semantics.observer, accepts=SYMBOL_WORD_RESULT.definition))


def test_result_factory_is_bound_once_for_selection_and_publication() -> None:
    source = machine()
    calls: list[str] = []

    def bind(_snapshot: Snapshot[MachineBody], _request: Evaluation) -> ResultContract:
        calls.append("bind")
        return INDEX_WORD_RESULT if len(calls) == 1 else SYMBOL_WORD_RESULT

    kernels = transduction_kernels()
    kernels.result = bind
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.representations", "bound"), MachineIR, kernels)
    assert replace(source, runtime=runtime).transduce((1,)) == (1, 0)
    assert calls == ["bind"]


def test_observation_comparison_requires_explicit_representation_correspondence() -> None:
    source = machine()
    observation = source.ir.observation
    assert observation is not None
    binding = SemanticMapping.preserve(WORD_FUNCTION).bind(observation, observation)
    with pytest.raises(ContractError, match="representation correspondence"):
        compare_observations(
            binding,
            ((0,),),
            lambda _: (0,),
            lambda _: (0,),
            source_result=INDEX_WORD_RESULT,
            target_result=SYMBOL_WORD_RESULT,
        )
