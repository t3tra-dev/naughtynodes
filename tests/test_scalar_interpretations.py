"""Overlapping integer codes do not establish compatibility between scalar codecs."""

from dataclasses import dataclass, replace
from typing import cast

import pytest
from tests.test_word_configs import word_runtime

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.automata import compose
from naughtynodes.encoded.lowering.from_machine import lower as encode_machine
from naughtynodes.encoded.lowering.from_register_output import lower as encode_registers
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, validate_snapshot
from naughtynodes.execution import Execution
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    Correspondence,
    InputCorrespondence,
    Pending,
    SemanticMapping,
)
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.words import kernels as word_kernels
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import (
    INDEX_WORD_INPUT,
    INDEX_WORD_RESULT,
    WORD_FUNCTION,
    scalar_word_result,
    subsequential_schema,
)
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSource, WordStepper


@dataclass(frozen=True, slots=True)
class Symbols:
    type: Type[str]
    swap: bool

    @property
    def context(self) -> Context:
        return self.type.context

    @property
    def encoding(self) -> ScalarEncoding:
        return ScalarEncoding(self.type, 0, 1, interpretation=DefinitionKey("tests.codec", "yx" if self.swap else "xy"))

    def encode(self, symbol: str, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1, bytes=8)
        if symbol not in ("x", "y"):
            raise ContractError("Symbol is outside this codec's domain.")
        return ("x", "y").index(symbol) ^ int(self.swap)

    def decode(self, value: int, evaluation: Evaluation) -> str:
        evaluation.consume(operations=1, bytes=8)
        if not self.encoding.contains(value):
            raise ContractError("Value is outside this codec's range.")
        return ("x", "y")[value ^ int(self.swap)]


@dataclass(frozen=True, slots=True)
class Echo:
    inputs: Symbols
    outputs: Symbols
    final: tuple[str, ...] | None = ()

    @property
    def schema(self) -> MachineSchema:
        return subsequential_schema(self.inputs.type, self.outputs.type)

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.inputs.encoding

    @property
    def input_universe(self) -> ScalarEncoding:
        return self.inputs.encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.outputs.encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        evaluation.consume(operations=1, bytes=24)
        return EchoStepper(self)


class EchoStepper:
    def __init__(self, owner: Echo) -> None:
        self.owner = owner

    def close(self) -> None:
        pass

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...]:
        value = self.owner.inputs.decode(event, evaluation)
        return (self.owner.outputs.encode(value, evaluation),)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        return (
            None
            if self.owner.final is None
            else tuple(self.owner.outputs.encode(v, evaluation) for v in self.owner.final)
        )


def provider(snapshot: Snapshot[object]) -> WordSource | None:
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Echo):
        return snapshot.body.relation
    return None


CONFIGS = Capability(DefinitionKey("tests.codec", "word-configs"), provider)


def symbols() -> tuple[Symbols, Symbols]:
    domain = Context().intern_type(DefinitionKey("tests.codec", "letters"), str)
    return Symbols(domain, False), Symbols(domain, True)


def facade(
    relation: Echo, *, runtime: Execution[tuple[int, ...], tuple[int, ...] | None] | None = None
) -> FunctionalWordTransducer[str, str]:
    return FunctionalWordTransducer(
        relation.inputs, relation.outputs, MachineIR.from_relation(relation), runtime=runtime or word_runtime(CONFIGS)
    )


@pytest.mark.parametrize("side", ("input", "output"))
def test_same_range_different_interpretation_is_excluded_before_open(
    side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = symbols()
    source = facade(Echo(a, b))
    bad = replace(source, input_domain=b) if side == "input" else replace(source, output_domain=a)

    def forbidden(_self: Echo, _evaluation: Evaluation) -> WordStepper:
        pytest.fail("Incompatible codecs must be excluded before opening a provider.")

    monkeypatch.setattr(Echo, "open", forbidden)
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="representation"):
        bad.transduce(("x",), evaluation=request)
    assert any(d.code == "representation-mismatch" for d in request.diagnostics)
    stream = bad.stream()
    with pytest.raises(MissingImplementation, match="representation"):
        stream.feed(("x",))
    assert stream.closed


@pytest.mark.parametrize("final", (None, (), ("y",)))
def test_bound_queries_share_registry_and_preserve_partial_word_observations(final: tuple[str, ...] | None) -> None:
    a, b = symbols()
    runtime = word_runtime(CONFIGS)
    first = facade(Echo(a, b, final), runtime=runtime)
    second = facade(Echo(b, a, final), runtime=runtime)
    for source in (first, second):
        for word in ((), ("x",), ("y", "x")):
            expected = None if final is None else word + final
            assert source.transduce(word) == expected
            stream = source.stream()
            for symbol in word:
                assert isinstance(stream.feed((symbol,)), Pending)
            assert stream.finish() == expected and stream.closed
    # Binding one query must not mutate defaults or other queries in the registry.
    assert runtime.inputs == INDEX_WORD_INPUT and runtime.result == INDEX_WORD_RESULT.definition


def test_composition_rejects_implicit_reinterpretation_and_accepts_an_explicit_adapter() -> None:
    a, b = symbols()
    runtime = word_runtime(CONFIGS)
    first = facade(Echo(a, b, ("y",)), runtime=runtime)
    second = facade(Echo(a, a), runtime=runtime)
    intermediate = first.transduce(("x",))
    assert intermediate is not None
    assert intermediate == ("x", "y") and second.transduce(intermediate) == ("x", "y")
    with pytest.raises(MissingImplementation, match="value representations or ranges"):
        compose(first, second).transduce(("x",))
    bridge = facade(Echo(b, a), runtime=runtime)
    adapted = compose(compose(first, bridge), second)
    assert adapted.transduce(("x",)) == ("x", "y")
    stream = adapted.stream()
    assert isinstance(stream.feed(("x",)), Pending)
    assert stream.finish() == ("x", "y")


def test_range_restrictions_do_not_define_interpretation() -> None:
    a, b = symbols()
    narrowed = replace(a.encoding, minimum=1)
    assert a.encoding != narrowed and not narrowed.contains(0)
    assert a.encoding.same_interpretation(narrowed)
    assert a.encoding.format(INDEX_WORD_INPUT) == narrowed.format(INDEX_WORD_INPUT)
    assert not a.encoding.same_interpretation(b.encoding)
    assert a.encoding.format(INDEX_WORD_INPUT) != b.encoding.format(INDEX_WORD_INPUT)


def test_facade_cannot_reinterpret_a_native_canonical_numbering() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("x"), output=b.word(("x",)), target=q)
        source = b.finish()
    with pytest.raises(MissingImplementation, match="representation"):
        replace(source, output_domain=Symbols(domain.type, True)).transduce(("x",))


def test_explicit_registry_formats_are_accepted_by_matching_facade() -> None:
    a, b = symbols()
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION,
        Planner(),
        inputs=a.encoding.format(INDEX_WORD_INPUT),
        result=b.encoding.format(INDEX_WORD_RESULT.definition),
    )
    runtime.register(DefinitionKey("tests.codec", "steps"), MachineIR, word_kernels(CONFIGS))
    source = replace(facade(Echo(a, b)), runtime=runtime)
    assert source.transduce(("x", "y")) == ("x", "y")
    stream = source.stream()
    assert isinstance(stream.feed(("y",)), Pending)
    assert stream.finish() == ("y",)


def test_codec_correspondences_connect_the_entire_lowering_route() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    swapped = Symbols(domain.type, True)
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("y",)))
        b.transition(source=q, input=b.symbol("x"), output=b.word(("x",)), target=q)
        original = b.finish()

    def convert(value: object, evaluation: Evaluation) -> tuple[int, ...] | None:
        if value is None:
            return None
        if not isinstance(value, tuple):
            raise ContractError("Expected a scalar word.")
        result: list[int] = []
        for item in cast(tuple[object, ...], value):
            evaluation.consume(operations=1, bytes=8)
            if type(item) is not int or item not in (0, 1):
                raise ContractError("Invalid scalar code.")
            result.append(1 - item)
        return tuple(result)

    input_key, result_key, observer_key = (
        DefinitionKey("tests.codec", name) for name in ("inputs", "results", "observer")
    )
    contract = LoweringContract(
        DefinitionKey("tests.codec", "lower"),
        (MACHINE,),
        ENCODED,
        SemanticMapping(
            frozenset({WORD_FUNCTION}), input_map=input_key, result_map=result_key, result_observer=observer_key
        ),
    )

    def lower(source: MachineIR) -> EncodedIR:
        encoded = encode_machine(source)
        observation = source.observation
        assert observation is not None

        def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
            return evaluation.snapshot(encoded)

        call = Call(
            source.context,
            contract,
            (source.reference,),
            execute,
            lambda s: validate_snapshot(s, source.context, source.schema, encoded.layout),
            observation=observation,
            preparations=(encoded.reference,),
            input_mapping=InputCorrespondence(
                input_key,
                observation.input,
                observation.input,
                lambda value, e: AdaptedInput(convert(value, e)),
                accepts=swapped.encoding.format(INDEX_WORD_INPUT),
                produces=INDEX_WORD_INPUT,
            ),
            result_mapping=Correspondence(
                result_key,
                observation.result,
                observation.result,
                lambda value, _p, e: convert(value, e),
                accepts=swapped.encoding.format(INDEX_WORD_RESULT.definition),
                result=INDEX_WORD_RESULT,
            ),
            result_observer=Correspondence(
                observer_key,
                observation.result,
                observation.result,
                lambda value, _p, e: convert(value, e),
                accepts=INDEX_WORD_RESULT.definition,
                result=scalar_word_result(swapped.encoding, Evaluation()),
            ),
        )
        return EncodedIR(Ref.deferred(call), source.schema, encoded.layout)

    planner = Planner()
    planner.register(contract, lower)
    runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, planner, inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.codec", "encoded"), EncodedIR, transduction_kernels())
    adapted = replace(original, input_domain=swapped, output_domain=swapped, runtime=runtime)
    for word in ((), ("x",), ("x", "x"), ("y",)):
        assert adapted.transduce(word) == original.transduce(word)


def test_native_scalar_adapter_cannot_drop_an_external_interpretation() -> None:
    _, output = symbols()
    inputs = FiniteSymbols[str](("a",), context=output.context)
    with RegisterTransducer.builder(input_domain=inputs, output_domain=output, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.value(output, "y")))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"n": b.field("n")},
            output=b.emit(b.value(output, "x")),
        )
        source = b.finish(accept=b.boolean(True))
    assert source.transduce(("a",)) == source.reference_transduce(("a",)) == ("x", "y")
    with pytest.raises(MissingImplementation, match="canonical"):
        Evaluation().snapshot(encode_registers(source.ir))
