"""Semantic results are validated before publication, independently of Python annotations."""

from array import array
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid, word_type
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.execution import Execution, Session
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.semantics import (
    Continuation,
    Correspondence,
    Observation,
    ObservedChunk,
    ResultContract,
    SemanticMapping,
    equal_values,
)
from naughtynodes.machine.operations import ACCEPTS
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.machine.weighted_output import execution_kernels
from naughtynodes.models import ExistentialAcceptor, RegisterTransducer, WeightedTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.weights import WEIGHTED_RESULT, WEIGHTED_WORDS, WeightedOutputs
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, SYMBOL_WORD_RESULT
from naughtynodes.validation import compare_execution


@dataclass(frozen=True)
class OpaqueBuffer(array[int]):
    def __new__(cls) -> "OpaqueBuffer":
        return cast("OpaqueBuffer", super().__new__(cls, "I", [0]))


@dataclass(frozen=True, slots=True)
class ResultRecord:
    value: object
    metadata: object = field(default=None, compare=False)


def test_opaque_result_comparison_requires_an_explicit_procedure() -> None:
    context = Context()
    meaning = DefinitionKey("tests.results", "buffer")
    domain = context.intern_type(meaning, OpaqueBuffer)
    inputs = context.intern_type(DefinitionKey("tests.results", "input"), cast(type[tuple[object, ...]], tuple))
    observation = Observation(meaning, inputs, domain)
    binding = SemanticMapping.preserve(meaning).bind(observation, observation)

    def validate(_domain: Type[object], value: object, _evaluation: Evaluation) -> None:
        if not isinstance(value, OpaqueBuffer):
            raise ContractError("Expected a buffer result.")

    contract = ResultContract(meaning, validate)
    left, right = OpaqueBuffer(), OpaqueBuffer()
    right.append(1)
    with pytest.raises(MissingImplementation, match="explicit budgeted equality"):
        compare_execution(binding, ((),), lambda _w, _e: left, lambda _w, _e: right, source_result=contract)

    def equal(_domain: Type[object], a: object, b: object, evaluation: Evaluation) -> bool:
        assert isinstance(a, OpaqueBuffer) and isinstance(b, OpaqueBuffer)
        evaluation.consume(operations=len(a) + len(b), bytes=8 * (len(a) + len(b)))
        return tuple(a) == tuple(b)

    explicit = replace(contract, equal=equal)
    result = compare_execution(binding, ((),), lambda _w, _e: left, lambda _w, _e: right, source_result=explicit)
    assert result.mismatch is not None
    assert explicit.compare(domain, left, left, Evaluation())
    with pytest.raises(ResourceLimit):
        explicit.compare(domain, left, right, Evaluation(ResourceBudget(max_bytes=0)))


_WRAPPERS: tuple[Callable[[object], object], ...] = (lambda value: value, lambda value: (value,), ResultRecord)


@pytest.mark.parametrize("wrap", _WRAPPERS)
def test_default_comparison_rejects_hidden_storage_at_every_depth(wrap: Callable[[object], object]) -> None:
    left, right = OpaqueBuffer(), OpaqueBuffer()
    right.append(1)
    evaluation = Evaluation()
    with pytest.raises(MissingImplementation, match="explicit budgeted equality"):
        equal_values(wrap(left), wrap(right), evaluation)
    assert evaluation.usage.operations > 0 and evaluation.usage.bytes > 0


def test_default_comparison_checks_both_records_and_nonsemantic_metadata() -> None:
    @dataclass(frozen=True)
    class Record:
        value: int

    valid, hidden = Record(0), Record(0)
    object.__setattr__(hidden, "rows", [0])
    for left, right in ((valid, hidden), (hidden, valid)):
        with pytest.raises(MissingImplementation):
            equal_values(left, right, Evaluation())
    with pytest.raises(MissingImplementation):
        equal_values(ResultRecord(0, []), ResultRecord(0, []), Evaluation())
    assert equal_values(ResultRecord(0, (1,)), ResultRecord(0, (2,)), Evaluation())
    assert not equal_values(ResultRecord(0), ResultRecord(False), Evaluation())


def test_default_comparison_budgets_structural_validation_and_shares_deep_dags() -> None:
    left: object = ResultRecord(1)
    right: object = ResultRecord(1)
    for _ in range(400):
        left, right = (left, left), (right, right)
    request = Evaluation(ResourceBudget(max_operations=20_000))
    assert equal_values(left, right, request)
    assert 0 < request.usage.operations < 20_000
    limited = Evaluation(ResourceBudget(max_bytes=100))
    with pytest.raises(ResourceLimit):
        equal_values(left, right, limited)
    assert 0 < limited.usage.bytes <= 100


def test_result_domain_is_checked_even_when_the_value_has_the_right_python_class() -> None:
    inputs = FiniteSymbols(("a",))
    outputs = FiniteSymbols(("x",), context=inputs.context)
    other = FiniteSymbols(("y",), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("x",)))
        source = b.finish()
    registry = execution_kernels()
    registry.register(
        Kernel(
            DefinitionKey("tests.results", "foreign-domain"),
            lambda _: True,
            lambda _s, _a, _e: WeightedOutputs(other.type, (((0,), 1),)),
            priority=100,
        )
    )
    runtime = Execution[tuple[int, ...], WeightedOutputs](
        WEIGHTED_WORDS, Planner(), inputs=INDEX_WORD_INPUT, result=WEIGHTED_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.results", "weighted-query"), MachineIR, registry)
    executions: tuple[Callable[[Evaluation], WeightedOutputs], ...] = (
        lambda e: registry.run(source.ir, (), e),
        lambda e: runtime.plan(source.ir).run((), e),
    )
    for run in executions:
        with pytest.raises(ContractError, match="different observation or output domain") as error:
            run(Evaluation())
        assert dict(error.value.diagnostic.details)["result_contract"] == str(WEIGHTED_RESULT.definition)
    assert source.transduce(()) == {FreeMonoid(source.output_domain).word(("x",)): 1}


def test_semantic_execution_requires_a_result_contract_and_does_not_coerce_bool(
    acceptor: ExistentialAcceptor[str],
) -> None:
    registry = Kernels[MachineBody, tuple[int, ...], bool](ACCEPTS, STAGE)
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    with pytest.raises(ContractError, match="result representation contract"):
        runtime.register(DefinitionKey("tests.results", "unchecked"), MachineIR, registry)
    registry = Kernels[MachineBody, tuple[int, ...], bool](
        ACCEPTS, STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    registry.register(
        Kernel(DefinitionKey("tests.results", "integer-bool"), lambda _: True, lambda _s, _a, _e: cast(bool, 1))
    )
    with pytest.raises(ContractError, match="Boolean"):
        registry.run(acceptor.ir, (), Evaluation())


def test_result_correspondences_validate_their_representation_and_charge_each_checked_symbol() -> None:
    domain = FiniteSymbols(("a", "b"))
    kind = word_type(domain.type)
    forward = Correspondence(
        DefinitionKey("tests.results", "encode"),
        kind,
        kind,
        lambda v, _p, _e: v,
        result=INDEX_WORD_RESULT,
        accepts=SYMBOL_WORD_RESULT.definition,
    )
    reverse = Correspondence(
        DefinitionKey("tests.results", "decode"),
        kind,
        kind,
        lambda v, _p, _e: v,
        result=SYMBOL_WORD_RESULT,
        accepts=INDEX_WORD_RESULT.definition,
    )
    for value in (None, (), (0, 1)):
        assert forward.apply(value, None, Evaluation()) == value
    assert reverse.apply(("a", "b"), None, Evaluation()) == ("a", "b")
    for value in (("a",), (True,), (2,), [0]):
        with pytest.raises(ContractError):
            forward.apply(value, None, Evaluation())
    with pytest.raises(ContractError):
        reverse.apply((0,), None, Evaluation())
    request = Evaluation(ResourceBudget(max_operations=100))
    with pytest.raises(ResourceLimit):
        forward.apply((0,) * 101, None, request)
    assert request.usage.operations == 100


@dataclass
class InvalidBooleanStream:
    closed: bool = False
    position: int = 0
    pending_size: int = 0

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> bool:
        self.position += len(value)
        return cast(bool, "incorrect")

    def close(self) -> None:
        self.closed = True


@dataclass
class InvalidObserver:
    pending_size: int = 0
    closed: bool = False

    def observe(
        self, value: object, provenance: Attribute, position: int, final: bool, evaluation: Evaluation, /
    ) -> ObservedChunk:
        return ObservedChunk("incorrect", position)

    def close(self) -> None:
        self.closed = True


def test_stream_and_stateful_observer_validate_before_publishing_and_close_on_failure(
    acceptor: ExistentialAcceptor[str],
) -> None:
    inner = InvalidBooleanStream()
    registry = Kernels[MachineBody, tuple[int, ...], bool](
        ACCEPTS, STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    registry.register(
        Kernel(
            DefinitionKey("tests.results", "invalid-stream"),
            lambda _: True,
            lambda _s, _a, _e: True,
            stream=StreamKernel(lambda _s, _e: inner),
        )
    )
    stream = registry.select_stream(acceptor.ir, Evaluation())()
    with pytest.raises(ContractError, match="Boolean"):
        stream.feed((0,))
    assert stream.closed and inner.closed and stream.position == 0
    observation = acceptor.ir.observation
    assert observation is not None
    key = DefinitionKey("tests.results", "observer")
    observer = InvalidObserver()
    correspondence = Correspondence(
        key,
        observation.result,
        observation.result,
        lambda _v, _p, _e: "incorrect",
        result=BOOLEAN_RESULT,
        stream=lambda _e: observer,
        accepts=BOOLEAN_RESULT.definition,
    )
    binding = SemanticMapping(frozenset({LANGUAGE}), result_map=key, result_observer=key).bind(
        observation, observation, results=correspondence, observer=correspondence
    )
    inner = InvalidBooleanStream()
    session = Session((binding,), cast(Continuation[object, object], inner), Evaluation(), result=BOOLEAN_RESULT)
    with pytest.raises(ContractError, match="Boolean"):
        session.feed((0,))
    assert session.closed and inner.closed and observer.closed


@dataclass(frozen=True, slots=True)
class ExternalValues:
    type: Type[int]

    @property
    def context(self) -> Context:
        return self.type.context

    @property
    def encoding(self) -> ScalarEncoding:
        return ScalarEncoding(self.type, -9, 9, interpretation=CANONICAL_SCALAR)

    def encode(self, symbol: int, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1, bytes=8)
        if not self.encoding.contains(symbol):
            raise ContractError("Value is outside the external scalar domain.")
        return symbol

    def decode(self, value: int, evaluation: Evaluation) -> int:
        return self.encode(value, evaluation)


def test_result_validation_binds_external_scalar_encodings_from_the_executed_snapshot() -> None:
    from naughtynodes.encoded.lowering.from_register_output import lower
    from naughtynodes.encoded.operations import transduction_kernels
    from naughtynodes.encoded.value_output import kernels as value_kernels
    from naughtynodes.machine.words import kernels as word_kernels

    inputs = FiniteSymbols[str](("a",))
    outputs = ExternalValues(inputs.context.intern_type(DefinitionKey("tests.domain", "small-values"), int))
    with RegisterTransducer.builder(input_domain=inputs, output_domain=outputs, fields=("x",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.value(outputs, 3)))
        b.transition(
            source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")}, output=b.emit(b.value(outputs, -2))
        )
        source = b.finish(accept=b.boolean(True))
    assert source.transduce(("a",)) == source.reference_transduce(("a",)) == (-2, 3)
    assert word_kernels().run(source.ir, (0,), Evaluation()) == (-2, 3)
    encoded = lower(source.ir)
    for registry in (transduction_kernels(), value_kernels()):
        assert registry.run(encoded, (0,), Evaluation()) == (-2, 3)
        registry.register(
            Kernel(DefinitionKey("tests.results", "bad-scalar"), lambda _: True, lambda _s, _a, _e: (10,), priority=100)
        )
        with pytest.raises(ContractError, match="outside its declared domain"):
            registry.run(encoded, (0,), Evaluation())
    with RegisterTransducer.builder(input_domain=outputs, fields=("x",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"x": b.field("x")},
            output=b.emit(b.input_value(at_end=0)),
        )
        identity = b.finish(accept=b.boolean(True))
    composed = source.compose(identity)
    assert composed.transduce(("a",)) == (-2, 3)
    stream = composed.stream()
    stream.feed(("a",))
    assert stream.finish() == (-2, 3)
