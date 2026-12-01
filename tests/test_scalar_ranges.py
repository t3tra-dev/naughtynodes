"""Intrinsic domains, provider preconditions and output guarantees are distinct contracts."""

from dataclasses import dataclass, replace
from typing import cast

import pytest
from tests.test_scalar_interpretations import symbols
from tests.test_word_provider_binding import runtime

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding, intrinsic_encoding
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.encoded.word_pipeline import STORAGE as PIPELINE_STORAGE
from naughtynodes.encoded.word_pipeline import WordPipeline, pipeline_schema
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import AdaptedInput, InputCorrespondence, Pending, SemanticMapping
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.machine.config import ConfigField
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.machine.words import ComposedWords, compose, kernels
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION, subsequential_schema
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSource, WordStepper


@dataclass(frozen=True, slots=True)
class Words:
    inputs: ScalarEncoding
    outputs: ScalarEncoding
    accepted: ScalarEncoding | None = None
    guaranteed: ScalarEncoding | None = None
    emission: tuple[int, ...] | None = None  # None is the identity step.
    suffix: tuple[int, ...] | None = ()
    declare_universe: bool = True

    @property
    def schema(self) -> MachineSchema:
        return subsequential_schema(self.inputs.domain, self.outputs.domain)

    @property
    def input_universe(self) -> ScalarEncoding | None:
        return self.inputs if self.declare_universe else None

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.accepted or self.inputs

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.guaranteed or self.outputs

    def open(self, evaluation: Evaluation) -> WordStepper:
        evaluation.consume(states=1, bytes=32)
        return Steps(self)


class Steps:
    def __init__(self, owner: Words) -> None:
        self.owner = owner

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...]:
        evaluation.consume(operations=1, bytes=8)
        return (event,) if self.owner.emission is None else self.owner.emission

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        evaluation.consume(operations=1)
        return self.owner.suffix

    def close(self) -> None:
        pass


def alternatives(*providers: WordSource) -> Capability[object, WordSource]:
    registrations = tuple(
        Capability[object, WordSource](
            DefinitionKey("tests.ranges", f"provider-{i}"), lambda _snapshot, provider=p: provider
        )
        for i, p in enumerate(providers)
    )
    return registrations[0].combine(*registrations[1:])


@pytest.mark.parametrize("minimum,maximum", ((None, 1), (-1, 1), (0, None), (0, 99)))
def test_canonical_representation_cannot_expand_its_intrinsic_domain(minimum: int | None, maximum: int | None) -> None:
    domain = IntegerSymbols(minimum=0, maximum=1)
    with pytest.raises(ContractError, match="semantic domain"):
        ScalarEncoding(domain.type, minimum, maximum, interpretation=CANONICAL_SCALAR)
    finite = FiniteSymbols(("a", "b"))
    with pytest.raises(ContractError, match="semantic domain"):
        ScalarEncoding(finite.type, minimum, maximum, interpretation=CANONICAL_SCALAR)


@pytest.mark.parametrize("auxiliary", (False, True))
def test_scalar_programs_bind_the_complete_domain_and_reject_invalid_configs(auxiliary: bool) -> None:
    values = IntegerSymbols(minimum=0, maximum=1)
    inputs = FiniteSymbols[int]((0, 1), context=values.context) if auxiliary else values
    held = ConfigField("held", values.type)
    with RegisterTransducer.builder(input_domain=inputs, output_domain=values, fields=(held,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.field(held)))
        source = b.finish(accept=b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterOutputRelation)
    restricted = replace(values.encoding, maximum=0)
    with pytest.raises(ContractError, match="complete semantic domain"):
        replace(relation.program, **({"bindings": (restricted,)} if auxiliary else {"encoding": restricted}))
    with pytest.raises(ContractError, match="Invalid register config"):
        replace(relation.program, initial=RegisterConfig(0, (99,)))
    assert source.transduce(()) == (0,)


def test_inclusion_handles_empty_and_unbounded_domains_without_equating_interpretations() -> None:
    full = IntegerSymbols().encoding
    small = replace(full, minimum=-2, maximum=2)
    request = Evaluation()
    assert full.covers(small, request) and not small.covers(full, request)
    assert not full.covers(replace(full, interpretation=DefinitionKey("tests.ranges", "other")), request)
    empty = FiniteSymbols[str](()).encoding
    assert empty.covers(empty, request)
    assert intrinsic_encoding(full.domain) == full
    huge = replace(full, minimum=1 << 100_000)
    with request.allowance(ResourceBudget(max_operations=10)), pytest.raises(ResourceLimit):
        full.covers(huge, request)


@pytest.mark.parametrize("opaque", (False, True))
@pytest.mark.parametrize("word", ((), ("y",), ("x", "y")))
def test_batch_selection_checks_the_actual_input_before_opening(
    opaque: bool, word: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    codec = symbols()[0] if opaque else FiniteSymbols[str](("x", "y"))
    full = Words(codec.encoding, codec.encoding)
    small = replace(full, accepted=replace(codec.encoding, minimum=1))
    opened: list[Words] = []
    original = Words.open

    def open_(provider: Words, evaluation: Evaluation) -> WordStepper:
        opened.append(provider)
        return original(provider, evaluation)

    monkeypatch.setattr(Words, "open", open_)
    host = runtime(alternatives(small, full))
    source = FunctionalWordTransducer(codec, codec, MachineIR.from_relation(full), runtime=host)
    request = Evaluation()
    assert source.transduce(word, evaluation=request) == word
    assert opened == [full if "x" in word else small]
    if "x" in word:
        assert any(d.code == "excluded-capability" for d in request.diagnostics)
    opened.clear()
    indices = tuple(codec.encode(value, Evaluation()) for value in word)
    assert kernels(alternatives(small, full)).run(source.ir, indices, Evaluation()) == indices
    assert opened == [full if "x" in word else small]


@pytest.mark.parametrize("opaque", (False, True))
def test_stream_selection_covers_future_chunks_and_keeps_absolute_validation(
    opaque: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    codec = symbols()[0] if opaque else FiniteSymbols[str](("x", "y"))
    full = Words(codec.encoding, codec.encoding)
    small = replace(full, accepted=replace(codec.encoding, minimum=1))
    opened: list[Words] = []
    original = Words.open

    def open_(provider: Words, evaluation: Evaluation) -> WordStepper:
        opened.append(provider)
        return original(provider, evaluation)

    monkeypatch.setattr(Words, "open", open_)
    source = MachineIR.from_relation(full)
    stream = kernels(alternatives(small, full)).select_stream(source, Evaluation())()
    assert opened == [full]
    assert isinstance(stream.feed((1,)), Pending)
    assert stream.feed((0,), final=True) == (1, 0)
    opened.clear()
    with pytest.raises(MissingImplementation, match="ranges"):
        kernels(alternatives(small)).select_stream(source, Evaluation())
    assert not opened
    stream = runtime(alternatives(small, full)).stream(
        source,
        Evaluation(),
        inputs=codec.encoding.format(INDEX_WORD_INPUT),
        result=codec.encoding.format(INDEX_WORD_RESULT.definition),
    )
    assert isinstance(stream.feed((1,)), Pending)
    with pytest.raises(ContractError) as failed:
        stream.feed((99,))
    assert stream.closed and dict(failed.value.diagnostic.details)["position"] == "1"


def test_opaque_streams_need_a_complete_input_declaration() -> None:
    codec = symbols()[0]
    provider = Words(codec.encoding, codec.encoding, declare_universe=False)
    source = MachineIR.from_relation(provider)
    dispatch = kernels(alternatives(provider))
    assert dispatch.run(source, (0,), Evaluation()) == (0,)
    with pytest.raises(MissingImplementation, match="complete input universe"):
        dispatch.select_stream(source, Evaluation())


def test_invalid_inputs_and_exhausted_preparation_do_not_fall_back_or_open(monkeypatch: pytest.MonkeyPatch) -> None:
    codec = FiniteSymbols(("x", "y"))
    full = Words(codec.encoding, codec.encoding)
    small = replace(full, accepted=replace(codec.encoding, minimum=1))
    source = MachineIR.from_relation(full)

    def forbidden(_provider: Words, _evaluation: Evaluation) -> WordStepper:
        pytest.fail("Failed preparation must never open a provider.")

    monkeypatch.setattr(Words, "open", forbidden)
    dispatch = kernels(alternatives(small, full))
    request = Evaluation()
    with pytest.raises(ContractError) as failed:
        dispatch.run(source, (1, 99), request)
    assert dict(failed.value.diagnostic.details)["position"] == "1"
    assert not any(d.code == "excluded-capability" for d in request.diagnostics)
    for budget in (ResourceBudget(max_operations=40), ResourceBudget(max_bytes=0)):
        limited = Evaluation()
        limited.snapshot(source)
        before = limited.usage
        with limited.allowance(budget), pytest.raises(ResourceLimit):
            dispatch.select(source, (1,) * 1000, limited)
        assert limited.usage.operations > before.operations


@pytest.mark.parametrize("emitted", (0, 1))
@pytest.mark.parametrize("suffix", (None, (), (1,)))
def test_composition_uses_directional_ranges_for_steps_and_terminal_outputs(
    emitted: int, suffix: tuple[int, ...] | None
) -> None:
    codec = FiniteSymbols(("x", "y"))
    first = Words(
        codec.encoding,
        codec.encoding,
        guaranteed=replace(codec.encoding, minimum=emitted, maximum=emitted),
        emission=(emitted,),
        suffix=None if suffix is None else (emitted,) * len(suffix),
    )
    full = Words(codec.encoding, codec.encoding)
    small = replace(full, accepted=replace(codec.encoding, minimum=1))
    left, right = MachineIR.from_relation(first), MachineIR.from_relation(full)

    def limited(snapshot: Snapshot[object]) -> WordSource | None:
        return first if snapshot is Evaluation().snapshot(left) else small

    capability = Capability(DefinitionKey("tests.ranges", "limited"), limited).combine(alternatives(full))
    combined = compose(left, right, capability)
    request = Evaluation()
    result = request.snapshot(combined).body.relation
    assert isinstance(result, ComposedWords)
    assert result.factors[1].provider is (small if emitted else full)
    expected = None if suffix is None else (emitted,) * (2 + len(suffix))
    assert kernels().run(combined, (0, 1), request) == expected
    stream = kernels().select_stream(combined, Evaluation())()
    assert isinstance(stream.feed((0,)), Pending)
    assert stream.feed((1,), final=True) == expected


def validate_layout(binding: LayoutBinding, payload: Words) -> None:
    if binding != (payload.schema, payload.outputs.domain):
        raise ContractError("Range test layout requires its own word observation.")


STORAGE = StorageContract(
    DefinitionKey("tests.ranges", "words"), Words, validate_layout, lambda owner: (Resident(owner, bytes=32),)
)


def encoded(provider: Words) -> EncodedIR:
    return EncodedIR.from_body(EncodedBody(STORAGE.publish((provider.schema, provider.outputs.domain), provider)))


@pytest.mark.parametrize("opaque", (False, True))
def test_encoded_pipeline_selects_ranges_and_preserves_endpoint_preconditions(opaque: bool) -> None:
    codec = symbols()[0] if opaque else FiniteSymbols[str](("x", "y"))
    first = Words(codec.encoding, codec.encoding, guaranteed=replace(codec.encoding, maximum=0), emission=(0,))
    second = Words(codec.encoding, codec.encoding)
    small = replace(second, accepted=replace(codec.encoding, minimum=1))

    def limited(snapshot: Snapshot[object]) -> WordSource | None:
        assert isinstance(snapshot.body, EncodedBody)
        return first if snapshot.body.data is first else small

    def full(snapshot: Snapshot[object]) -> WordSource | None:
        assert isinstance(snapshot.body, EncodedBody)
        return snapshot.body.data if isinstance(snapshot.body.data, Words) else None

    caps = Capability(DefinitionKey("tests.ranges", "limited"), limited).combine(
        Capability(DefinitionKey("tests.ranges", "full"), full)
    )
    evaluation = Evaluation()
    source = EncodedIR.from_body(
        EncodedBody(
            PIPELINE_STORAGE.publish(
                (pipeline_schema(codec.type, codec.type), codec.type),
                WordPipeline(tuple(evaluation.snapshot(encoded(p)) for p in (first, second))),
            )
        )
    )
    host = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION,
        Planner(),
        inputs=codec.encoding.format(INDEX_WORD_INPUT),
        result=codec.encoding.format(INDEX_WORD_RESULT.definition),
    )
    host.register(DefinitionKey("tests.ranges", "encoded"), EncodedIR, transduction_kernels(caps))
    assert host.plan(source).run((1, 0), evaluation) == (0, 0)
    stream = host.stream(source, Evaluation())
    assert isinstance(stream.feed((1,)), Pending)
    assert stream.feed((0,), final=True) == (0, 0)
    leaf = encoded(second)
    assert host.plan(leaf).run((0, 1), Evaluation()) == (0, 1)
    assert host.stream(leaf, Evaluation()).feed((0, 1), final=True) == (0, 1)


def test_provider_trials_share_adapted_input_and_check_its_target_range(monkeypatch: pytest.MonkeyPatch) -> None:
    codec = FiniteSymbols[str](("x", "y"))
    full = Words(codec.encoding, codec.encoding, emission=(0,))
    small = replace(full, accepted=replace(codec.encoding, minimum=1))
    source = MachineIR.from_relation(full)
    target = encoded(full)
    mapping = DefinitionKey("tests.ranges", "input-swap")
    contract = LoweringContract(
        DefinitionKey("tests.ranges", "encode"),
        (MACHINE,),
        ENCODED,
        SemanticMapping(frozenset({WORD_FUNCTION}), input_map=mapping),
    )
    conversions: list[tuple[int, ...]] = []
    opened: list[Words] = []
    original = Words.open

    def convert(value: object, evaluation: Evaluation) -> AdaptedInput:
        word = cast(tuple[int, ...], value)
        conversions.append(word)
        evaluation.consume(operations=len(word), bytes=8 * len(word))
        return AdaptedInput(tuple(1 - v for v in word))

    def lower(source: MachineIR) -> EncodedIR:
        call = Call(
            source.context,
            contract,
            (source.reference,),
            lambda e: e.snapshot(target),
            lambda _: None,
            observation=source.observation,
            input_mapping=InputCorrespondence(
                mapping, codec.type, codec.type, convert, accepts=INDEX_WORD_INPUT, produces=INDEX_WORD_INPUT
            ),
        )
        return EncodedIR(Ref.deferred(call), source.schema, target.layout)

    def open_(provider: Words, evaluation: Evaluation) -> WordStepper:
        opened.append(provider)
        return original(provider, evaluation)

    monkeypatch.setattr(Words, "open", open_)
    planner = Planner()
    planner.register(contract, lower)
    host = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, planner, inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    host.register(DefinitionKey("tests.ranges", "encoded"), EncodedIR, transduction_kernels(alternatives(small, full)))
    query = host.plan(source)
    request = Evaluation()
    assert query.run((0, 0), request) == query.run((1, 1), request) == (0, 0)
    assert conversions == [(0, 0), (1, 1)]
    assert opened == [small, full]
