"""Separately encoded word factors, executed without a product configuration table."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import cast
from uuid import UUID, uuid4

from naughtynodes._native import TransducerTable, ValueOutputCursor, ValueOutputResult
from naughtynodes.algebra.output_monoids import symbols_of, word_type
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding
from naughtynodes.algorithms import BindingCheck, Kernel, Kernels, StreamKernel
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.encoded.scalar import bindings
from naughtynodes.encoded.transducer import RELABELLED_STORAGE, SUBSEQUENTIAL_STORAGE, RelabelledTable
from naughtynodes.encoded.value_output import STORAGE as VALUE_STORAGE
from naughtynodes.encoded.value_output import ValueLayout
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError
from naughtynodes.foundation.native import charge, from_integer, limits, native_errors, to_integer
from naughtynodes.foundation.semantics import Observation, Pending
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import (
    PipelineStepper,
    WordSession,
    WordSource,
    WordStepper,
    bind_kernels,
    input_universe,
    require_range,
    validate_source,
)

LAYOUT = DefinitionKey("naughtynodes.encoded", "word-pipeline")


class PipelineConfig:
    """Owned implementation continuations; factor config types remain local to their layouts."""


def pipeline_schema(input_domain: Type[object], output_domain: Type[object]) -> MachineSchema:
    output = word_type(output_domain)
    return MachineSchema(
        input_domain.context.intern_type(
            DefinitionKey("naughtynodes.encoded", "word-pipeline-config"),
            PipelineConfig,
            parameters=(input_domain, output_domain),
        ),
        input_domain,
        output,
        DefinitionKey("naughtynodes", "deterministic-choice"),
        DefinitionKey("naughtynodes.encoded", "word-pipeline-final"),
        output_monoid=output.definition,
        observation=Observation(WORD_FUNCTION, input_domain, output),
    )


@dataclass(frozen=True, slots=True)
class WordPipeline:
    factors: tuple[Snapshot[EncodedBody], ...] = field(repr=False)
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)


def _validate(binding: LayoutBinding, payload: WordPipeline) -> None:
    schema, output = binding
    if not payload.factors or type(payload.factors) is not tuple:
        raise ContractError("Encoded word pipelines require immutable factors.")
    for factor in payload.factors:
        if (
            not isinstance(cast(object, factor), Snapshot)
            or factor.stage != STAGE
            or factor.context is not schema.input.context
        ):
            raise ContractError("Encoded word factors require completed snapshots in the pipeline's context.")
        body = factor.body
        if body.observation != Observation(WORD_FUNCTION, body.schema.input, body.schema.output):
            raise ContractError("Encoded factors must observe partial word functions.")
    for left, right in zip(payload.factors, payload.factors[1:]):
        if symbols_of(left.body.schema.output) != right.body.schema.input:
            raise ContractError("Encoded word pipeline has disconnected intermediate domains.")
    if (
        schema
        != pipeline_schema(payload.factors[0].body.schema.input, symbols_of(payload.factors[-1].body.schema.output))
        or output != payload.factors[-1].body.output_symbols
    ):
        raise ContractError("Encoded word pipeline changed its config or observation domains.")


def _measure(payload: WordPipeline) -> tuple[Resident, ...]:
    return (Resident(payload.identity, bytes=64 + 8 * len(payload.factors)),)


STORAGE = StorageContract(
    LAYOUT, WordPipeline, _validate, _measure, children=lambda p: tuple(f.body.storage for f in p.factors)
)


def _encodings(body: EncodedBody) -> tuple[ScalarEncoding, ScalarEncoding]:
    payload = body.data
    if isinstance(payload, ValueLayout):
        domains = bindings(body.schema, payload.table.program, body.output_symbols)
        return domains[0], domains[payload.table.output_kind - 2]
    assert isinstance(payload, (TransducerTable, RelabelledTable))
    output = symbols_of(body.schema.output)
    input_size, output_size = (
        body.schema.input.context.domain_size(body.schema.input),
        output.context.domain_size(output),
    )
    assert input_size is not None and output_size is not None
    return ScalarEncoding(body.schema.input, 0, input_size - 1, interpretation=CANONICAL_SCALAR), ScalarEncoding(
        output, 0, output_size - 1, interpretation=CANONICAL_SCALAR
    )


@dataclass(frozen=True, slots=True)
class _Source:
    body: EncodedBody
    input_encoding: ScalarEncoding
    output_encoding: ScalarEncoding

    @property
    def defined(self) -> bool:
        return isinstance(self.body.data, (TransducerTable, RelabelledTable))

    @property
    def schema(self) -> MachineSchema:
        return self.body.schema

    @property
    def input_universe(self) -> ScalarEncoding:
        return self.input_encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        payload = self.body.data
        if isinstance(payload, RelabelledTable):
            assert isinstance(payload.inner.data, TransducerTable)
            evaluation.consume(operations=1, bytes=96)
            return _RelabelledStepper(_FiniteStepper(payload.inner.data), payload.inputs, payload.outputs)
        if isinstance(payload, ValueLayout):
            with native_errors(evaluation, self.body.source_map):
                cursor = ValueOutputCursor(payload.table, limits(evaluation))
            charge(evaluation, cursor.initial_usage)
            return _ValueStepper(self.body, cursor)
        assert isinstance(payload, TransducerTable)
        evaluation.consume(bytes=64)
        return _FiniteStepper(payload)


class _ValueStepper:
    def __init__(self, body: EncodedBody, cursor: ValueOutputCursor) -> None:
        self.body, self.cursor = body, cursor

    @staticmethod
    def _result(result: ValueOutputResult, evaluation: Evaluation) -> tuple[int, ...] | None:
        charge(evaluation, result.usage)
        if result.output is None:
            return None
        output: list[int] = []
        for value in result.output:
            evaluation.consume(operations=1 + len(value.limbs), bytes=8 + 4 * len(value.limbs))
            output.append(from_integer(value))
        return tuple(output)

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        evaluation.consume(bytes=24 + 4 * max(1, (event.bit_length() + 31) // 32))
        value = to_integer(event, evaluation)
        with native_errors(evaluation, self.body.source_map):
            result = self.cursor.step(value, limits(evaluation))
        return self._result(result, evaluation)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        with native_errors(evaluation, self.body.source_map):
            result = self.cursor.finish(limits(evaluation))
        return self._result(result, evaluation)

    def close(self) -> None:
        self.cursor.close()


class _FiniteStepper:
    def __init__(self, table: TransducerTable) -> None:
        self.table, self.state = table, table.initial

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        with native_errors(evaluation):
            result = self.table.step(self.state, event, limits(evaluation))
        charge(evaluation, result.usage)
        self.state = result.state
        if result.output is None:
            return None
        evaluation.consume(bytes=8 * len(result.output))
        return tuple(result.output)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        with native_errors(evaluation):
            result = self.table.terminal(self.state, limits(evaluation))
        charge(evaluation, result.usage)
        if result.output is None:
            return None
        evaluation.consume(bytes=8 * len(result.output))
        return tuple(result.output)

    def close(self) -> None:
        pass


class _RelabelledStepper:
    def __init__(self, inner: WordStepper, inputs: tuple[int, ...], outputs: tuple[int, ...]) -> None:
        self.inner, self.inputs, self.outputs = inner, inputs, outputs

    def _observe(self, word: tuple[int, ...] | None, evaluation: Evaluation) -> tuple[int, ...] | None:
        if word is None:
            return None
        output: list[int] = []
        for index in word:
            evaluation.consume(operations=1, bytes=8)
            output.append(self.outputs[index])
        return tuple(output)

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        evaluation.consume(operations=1)
        if type(event) is not int or not 0 <= event < len(self.inputs):
            raise ContractError("Input symbol is outside the step adapter's domain.")
        return self._observe(self.inner.step(self.inputs[event], evaluation), evaluation)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        return self._observe(self.inner.finish(evaluation), evaluation)

    def close(self) -> None:
        self.inner.close()


def builtin_source(body: EncodedBody) -> WordSource | None:
    if body.storage.contract in (SUBSEQUENTIAL_STORAGE, VALUE_STORAGE, RELABELLED_STORAGE):
        return _Source(body, *_encodings(body))
    return None


WORD_STEPS = Capability[object, WordSource](
    DefinitionKey("naughtynodes.encoded", "word-steps"),
    lambda s: builtin_source(s.body) if isinstance(s.body, EncodedBody) else None,
)


@dataclass(frozen=True, slots=True)
class _PipelineSource:
    body: EncodedBody
    factors: tuple[WordSource, ...]

    @property
    def schema(self) -> MachineSchema:
        return self.body.schema

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.factors[0].input_encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.factors[-1].output_encoding

    @property
    def input_universe(self) -> ScalarEncoding | None:
        return input_universe(self.factors[0])

    def open(self, evaluation: Evaluation) -> WordStepper:
        return PipelineStepper(self.factors, evaluation)


def prepare_source(
    snapshot: Snapshot[EncodedBody],
    capability: Capability[object, WordSource],
    evaluation: Evaluation,
    accept: Callable[[WordSource, Evaluation], None],
) -> WordSource:
    """Select compatible factor providers without recursion or opening any continuation."""
    return next(source_candidates(snapshot, capability, evaluation, accept))


def source_candidates(
    snapshot: Snapshot[EncodedBody],
    capability: Capability[object, WordSource],
    evaluation: Evaluation,
    accept: Callable[[WordSource, Evaluation], None],
) -> Iterator[WordSource]:
    """Retain ordered provider alternatives until the consumer has connected the whole path."""
    capability = WORD_STEPS.combine(capability)
    reasons: list[str] = []
    unproven = False
    available = False

    def exclude(error: MissingImplementation | PreconditionError) -> None:
        nonlocal unproven
        error.raise_if_cleanup_failed()
        evaluation.consume(bytes=8)
        reasons.append(str(error))
        unproven |= isinstance(error, PreconditionError)
        evaluation.record(error.diagnostic)

    def exhausted() -> None:
        if not available:
            failure = PreconditionError if unproven else MissingImplementation
            raise failure("No compatible Encoded word providers: " + "; ".join(reasons))

    def checked(provider: WordSource, request: Evaluation) -> WordSource:
        validate_source(provider, snapshot.body.schema)
        accept(provider, request)
        return provider

    if snapshot.body.storage.contract is not STORAGE:
        for registration in capability.registrations:
            try:
                provider = registration.prepare(snapshot, evaluation, checked)
            except (MissingImplementation, PreconditionError) as error:
                exclude(error)
                continue
            available = True
            yield provider
        exhausted()
        return
    pending = [snapshot]
    factors: list[Snapshot[EncodedBody]] = []
    while pending:
        evaluation.consume(operations=1, bytes=16)
        part = pending.pop()
        part.body.storage.observe(evaluation)
        if part.body.storage.contract is STORAGE:
            assert isinstance(part.body.data, WordPipeline)
            evaluation.consume(bytes=8 * len(part.body.data.factors))
            pending.extend(reversed(part.body.data.factors))
        else:
            factors.append(part)

    # Ordered depth-first trials retain only one provider per occurrence. A later
    # incompatibility can revisit an earlier choice; it never executes a factor.
    evaluation.consume(bytes=64 + 16 * len(factors))
    offsets = [0] * len(factors)
    selected: list[WordSource] = []
    registrations = capability.registrations
    failed: set[tuple[int, ScalarEncoding | None, ScalarEncoding | None, ScalarEncoding | None]] = set()
    index = 0
    while index >= 0:
        # Applicability depends only on the boundary representations. Different
        # prefixes reaching the same boundary share a failed suffix, not state.
        evaluation.consume(operations=1)
        boundary = (
            index,
            selected[0].input_encoding if selected else None,
            selected[-1].output_encoding if selected else None,
            input_universe(selected[0]) if selected else None,
        )
        if boundary in failed or offsets[index] == len(registrations):
            if boundary not in failed:
                evaluation.consume(bytes=40)
                failed.add(boundary)
            offsets[index] = 0
            index -= 1
            if selected:
                selected.pop()
            continue
        registration = registrations[offsets[index]]
        offsets[index] += 1
        factor = factors[index]

        def compatible(provider: WordSource, request: Evaluation) -> WordSource:
            validate_source(provider, factor.body.schema)
            request.consume(operations=1)
            if selected:
                require_range(selected[-1].output_encoding, provider.input_encoding, request)
            return provider

        try:
            provider = registration.prepare(factor, evaluation, compatible)
            if index + 1 == len(factors):
                evaluation.consume(bytes=32 + 8 * len(factors))
                result = _PipelineSource(snapshot.body, (*selected, provider))
                validate_source(result, snapshot.body.schema)
                accept(result, evaluation)
                available = True
                yield result
                continue
        except (MissingImplementation, PreconditionError) as error:
            exclude(error)
            continue
        evaluation.consume(bytes=8)
        selected.append(provider)
        index += 1
    exhausted()


def prepare(
    registry: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None],
    snapshot: Snapshot[EncodedBody],
    evaluation: Evaluation,
    accept: BindingCheck[EncodedBody, tuple[int, ...], tuple[int, ...] | None],
    *,
    capability: Capability[object, WordSource] = WORD_STEPS,
) -> Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None]:
    bound: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None] | None = None

    def check(provider: WordSource, request: Evaluation) -> None:
        nonlocal bound
        candidates = registry
        native = builtin_source(snapshot.body)
        if native is not None and (
            native.input_encoding != provider.input_encoding or native.output_encoding != provider.output_encoding
        ):
            # Direct table kernels keep their own physical ranges and numbering.
            request.consume(bytes=64)
            candidates = Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None](
                registry.operation, registry.stage
            )
            for entry in registry.implementations:
                if entry.definition == LAYOUT:
                    candidates.register(entry)
        candidate = bind_kernels(candidates, LAYOUT, provider, request)
        accept(candidate)
        bound = candidate

    prepare_source(snapshot, capability, evaluation, check)
    assert bound is not None
    return bound


def register(
    registry: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None],
) -> None:
    def open_(_snapshot: Snapshot[EncodedBody], _evaluation: Evaluation) -> WordSession:
        raise ContractError("Encoded word kernels must bind a provider before execution.")

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        result = open_(snapshot, evaluation).feed(word, final=True)
        assert not isinstance(result, Pending)
        return result

    registry.register(
        Kernel(
            LAYOUT,
            lambda _: True,
            run,
            priority=-10,
            stream=StreamKernel(open_),
        )
    )
