"""Result grouping owns its pending prefix independently of input conversion and kernel progress."""

from dataclasses import replace
from itertools import product
from typing import cast

import pytest
from nn_demo.lexical import Expansion

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution, Session
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.semantics import (
    PENDING,
    AdaptedInput,
    Continuation,
    Correspondence,
    InputCorrespondence,
    ObservedChunk,
    SemanticBinding,
    SemanticMapping,
    compose_bindings,
)
from naughtynodes.lexical import STAGE as LEXICAL
from naughtynodes.lexical import LexicalIR
from naughtynodes.models import Lexer
from naughtynodes.planning import Planner
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT


class Trace:
    def __init__(self) -> None:
        self.base = 0
        self.values: list[int] = []

    @property
    def pending_size(self) -> int:
        return len(self.values)

    def prepare(self, value: object, final: bool, evaluation: Evaluation) -> AdaptedInput:
        word = cast(tuple[int, ...], value)
        evaluation.consume(operations=len(word), bytes=8 * len(word))
        self.values.extend(word)
        return AdaptedInput(word, (self.base, tuple(self.values)))

    def release(self, position: int, evaluation: Evaluation) -> int:
        evaluation.consume(operations=position - self.base)
        del self.values[: position - self.base]
        self.base = position
        return position

    def close(self) -> None:
        self.values.clear()


class Join:
    def __init__(self) -> None:
        self.left: Token | None = None
        self.closed = False

    def observe(
        self, value: object, provenance: Attribute, position: int, final: bool, evaluation: Evaluation
    ) -> ObservedChunk:
        assert isinstance(value, Tokenization) and isinstance(provenance, tuple)
        base = provenance[0]
        assert type(base) is int
        if self.left is not None:
            assert base <= self.left.begin  # The input trace cannot be released ahead of this observer.
        tokens: list[Token] = []
        for token in value.tokens:
            evaluation.consume(operations=1, bytes=24)
            if self.left is None:
                if token.kind != "A":
                    return ObservedChunk(Tokenization(tuple(tokens), token.begin), token.begin, True)
                self.left = token
            else:
                if token.kind != "B":
                    return ObservedChunk(Tokenization(tuple(tokens), self.left.begin), self.left.begin, True)
                tokens.append(Token("AB", self.left.begin, token.end))
                self.left = None
        if self.left is not None:
            failure = self.left.begin if final else None
            return ObservedChunk(Tokenization(tuple(tokens), failure), self.left.begin, final)
        return ObservedChunk(Tokenization(tuple(tokens), value.failure), position, final)

    def close(self) -> None:
        self.left = None
        self.closed = True


def runtime(
    *, batch_only: bool = False, composite: bool = False
) -> tuple[Lexer[str], Execution[tuple[int, ...], Tokenization], list[Join]]:
    symbols = FiniteSymbols[str](("a", "b"))
    with Lexer.builder(input_domain=symbols) as b:
        b.rule("AB", (("a", "b"),))
        source = b.finish()
    with Lexer.builder(input_domain=symbols) as b:
        b.rule("A", (("a",),))
        b.rule("B", (("b",),))
        target = lower(b.finish().ir)
    origin, destination = source.ir.observation, target.observation
    assert origin is not None and destination is not None
    opened: list[Join] = []

    def open_(evaluation: Evaluation) -> Join:
        evaluation.consume(bytes=16)
        result = Join()
        opened.append(result)
        return result

    def split(_value: object, trace: Attribute, evaluation: Evaluation) -> Tokenization:
        assert isinstance(trace, tuple) and isinstance(trace[1], tuple)
        evaluation.consume(operations=len(trace[1]), bytes=24 * len(trace[1]))
        return Tokenization(tuple(Token("A" if s == 0 else "B", i, i + 1) for i, s in enumerate(trace[1])))

    def join(value: object, trace: Attribute, evaluation: Evaluation) -> object:
        assert isinstance(trace, tuple) and isinstance(trace[1], tuple)
        return Join().observe(value, trace, len(trace[1]), True, evaluation).value

    inputs, results, observer_key = (DefinitionKey("tests.results", n) for n in ("trace", "split", "join"))
    mapping = SemanticMapping(
        frozenset({TOKENIZATION}), input_map=inputs, result_map=results, result_observer=observer_key
    )
    observer = Correspondence(
        observer_key,
        destination.result,
        origin.result,
        join,
        stream=open_,
        result=TOKENIZATION_RESULT,
        accepts=TOKENIZATION_RESULT.definition,
    )
    if batch_only:
        observer = replace(observer, stream=None)
    contract = LoweringContract(DefinitionKey("tests.results", "lower"), (LEXICAL,), ENCODED, mapping)
    binding = mapping.bind(
        origin,
        destination,
        inputs=InputCorrespondence(
            inputs,
            origin.input,
            destination.input,
            lambda v, e: Trace().prepare(v, True, e),
            stream=lambda _e: Trace(),
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
        results=Correspondence(
            results,
            origin.result,
            destination.result,
            split,
            result=TOKENIZATION_RESULT,
            accepts=TOKENIZATION_RESULT.definition,
        ),
        observer=observer,
    )
    if composite:
        identity = SemanticMapping.preserve(TOKENIZATION).bind(destination, destination)
        binding = compose_bindings(mapping, origin, destination, (binding, identity), Evaluation())

    def adapt(ir: LexicalIR) -> EncodedIR:
        return EncodedIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    lambda e: e.snapshot(target),
                    lambda _: None,
                    observation=destination,
                    binding=binding,
                )
            ),
            target.schema,
            target.layout,
        )

    planner = Planner()
    planner.register(contract, adapt)
    execution = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, planner, inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    execution.register(DefinitionKey("tests.results", "tokens"), EncodedIR, kernels())
    return source, execution, opened


@pytest.mark.parametrize("composite", (False, True))
def test_grouping_retains_history_until_commit_and_observes_eof(composite: bool) -> None:
    source, execution, opened = runtime(composite=composite)
    for size in range(5):
        for word in product((0, 1), repeat=size):
            expected = source.reference_tokenize(tuple(source.input_domain.symbols[i] for i in word))
            assert execution.plan(source.ir).run(word, Evaluation()) == expected
            for split in range(size + 1):
                stream = execution.stream(source.ir, Evaluation())
                parts: list[Tokenization] = []
                for chunk, final in ((word[:split], False), ((), False), (word[split:], True)):
                    if not stream.closed:
                        result = stream.feed(chunk, final=final)
                        assert isinstance(result, Tokenization)
                        parts.append(result)
                assert tuple(t for part in parts for t in part.tokens) == expected.tokens
                assert next((p.failure for p in parts if p.failure is not None), None) == expected.failure
                assert stream.closed and stream.pending_size == 0 and opened[-1].closed
    stream = execution.stream(source.ir, Evaluation())
    assert stream.feed((0,)) == Tokenization(())
    assert stream.position == 0 and stream.pending_size == 1
    assert stream.feed((1,)) == Tokenization((Token("AB", 0, 2),))
    assert stream.position == 2 and stream.pending_size == 0
    assert stream.feed((), final=True) == Tokenization(())


def test_batch_only_observers_are_excluded_and_failures_close_observer_state() -> None:
    source, execution, _ = runtime(batch_only=True)
    assert execution.plan(source.ir).run((0, 1), Evaluation()).tokens == (Token("AB", 0, 2),)
    with pytest.raises(MissingImplementation):
        execution.stream(source.ir, Evaluation())
    source, execution, opened = runtime()
    request = Evaluation(ResourceBudget(max_bytes=10000))
    stream = execution.stream(source.ir, request)
    stream.feed((0,))
    request.consume(bytes=10000 - request.usage.bytes)
    with pytest.raises(ResourceLimit):
        stream.feed((1,))
    assert stream.closed and opened[-1].closed
    with pytest.raises(ContractError, match="closed"):
        stream.feed(())


def test_grouping_and_length_changing_input_keep_each_edges_commit_coordinate() -> None:
    middle, execution, _ = runtime()
    inputs = FiniteSymbols[str](("p", "q", "r"), context=middle.input_domain.context)
    with Lexer.builder(input_domain=inputs) as b:
        b.rule("AB", (("p",), ("q", "r")))
        original = b.finish()
    origin, destination = original.ir.observation, middle.ir.observation
    assert origin is not None and destination is not None
    binding = Expansion(inputs, middle.input_domain, (("a", "b"), ("a",), ("b",))).bind(origin, destination)
    for word in (("q", "r", "p"), ("q",), ("p", "p"), ("q", "q", "r")):
        request = Evaluation()
        inner = execution.stream(middle.ir, request)
        stream = Session((binding,), cast(Continuation[object, object], inner), request, result=TOKENIZATION_RESULT)
        parts: list[Tokenization] = []
        chunks: list[tuple[tuple[str, ...], bool]] = [((symbol,), False) for symbol in word]
        chunks.append(((), True))
        for value, final in chunks:
            if stream.closed:
                break
            result = stream.feed(value, final=final)
            assert isinstance(result, Tokenization)
            parts.append(result)
        expected = original.reference_tokenize(word)
        assert tuple(t for part in parts for t in part.tokens) == expected.tokens
        assert next((p.failure for p in parts if p.failure is not None), None) == expected.failure
        assert stream.closed and stream.pending_size == 0


@pytest.mark.parametrize("composite", (False, True))
@pytest.mark.parametrize("layers", (1, 2))
def test_outer_result_buffer_counts_input_after_an_inner_adapter_releases_its_trace(
    composite: bool, layers: int
) -> None:
    class Hold:
        def __init__(self) -> None:
            self.tokens: list[Token] = []

        def observe(self, value: object, _trace: Attribute, position: int, final: bool, e: Evaluation) -> ObservedChunk:
            assert isinstance(value, Tokenization)
            e.consume(bytes=24 * len(value.tokens), operations=len(value.tokens))
            self.tokens.extend(value.tokens)
            return ObservedChunk(
                Tokenization(tuple(self.tokens)) if final else Tokenization(()), position if final else 0
            )

        def close(self) -> None:
            self.tokens.clear()

    symbols = FiniteSymbols[str](("a", "b"))
    with Lexer.builder(input_domain=symbols) as b:
        b.rule("A", (("a",),))
        b.rule("B", (("b",),))
        source = b.finish()
    observation = source.ir.observation
    assert observation is not None
    key = DefinitionKey("tests.results", "hold")
    outer = SemanticMapping(frozenset({TOKENIZATION}), result_observer=key).bind(
        observation,
        observation,
        observer=Correspondence(
            key,
            observation.result,
            observation.result,
            lambda v, _t, _e: v,
            stream=lambda _e: Hold(),
            result=TOKENIZATION_RESULT,
            accepts=TOKENIZATION_RESULT.definition,
        ),
    )
    key = DefinitionKey("tests.results", "trace")
    inner = SemanticMapping(frozenset({TOKENIZATION}), input_map=key).bind(
        observation,
        observation,
        inputs=InputCorrespondence(
            key,
            observation.input,
            observation.input,
            lambda v, e: Trace().prepare(v, True, e),
            stream=lambda _e: Trace(),
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
    )
    request = Evaluation()
    kernel = kernels().select_stream(lower(source.ir), request)()
    bindings = (*(outer for _ in range(layers)), inner)
    if composite:
        observer = DefinitionKey("tests.results", "hold")
        mapping = SemanticMapping(
            frozenset({TOKENIZATION}),
            input_map=inner.mapping.input_map,
            result_observer=observer if layers == 1 else (observer, observer),
        )
        bindings = (compose_bindings(mapping, observation, observation, bindings, request),)
    stream = Session(bindings, cast(Continuation[object, object], kernel), request, result=TOKENIZATION_RESULT)
    assert stream.feed((0,)) == Tokenization(())
    assert stream.position == 0 and stream.pending_size == 1
    assert stream.feed((1,)) == Tokenization(())
    assert stream.position == 0 and stream.pending_size == 2
    assert stream.feed((), final=True) == Tokenization((Token("A", 0, 1), Token("B", 1, 2)))
    assert stream.position == 2 and stream.closed and stream.pending_size == 0


@pytest.mark.parametrize("position,final,pending", ((-1, False, False), (2, False, False), (0, True, True)))
def test_invalid_result_progress_or_missing_terminal_observation_discards_the_session(
    position: int, final: bool, pending: bool
) -> None:
    class Invalid:
        closed = False

        def observe(self, _v: object, _p: Attribute, _n: int, _f: bool, e: Evaluation) -> ObservedChunk:
            e.consume(operations=1)
            return ObservedChunk(PENDING if pending else Tokenization(()), position)

        def close(self) -> None:
            self.closed = True

    with Lexer.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        b.rule("A", (("a",),))
        source = b.finish()
    observation = source.ir.observation
    assert observation is not None
    trace, observer = Trace(), Invalid()
    inputs, outputs = DefinitionKey("tests.results", "trace"), DefinitionKey("tests.results", "invalid")
    binding = SemanticMapping(frozenset({TOKENIZATION}), input_map=inputs, result_observer=outputs).bind(
        observation,
        observation,
        inputs=InputCorrespondence(
            inputs,
            observation.input,
            observation.input,
            lambda v, e: Trace().prepare(v, True, e),
            stream=lambda _e: trace,
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
        observer=Correspondence(
            outputs,
            observation.result,
            observation.result,
            lambda v, _p, _e: v,
            stream=lambda _e: observer,
            result=TOKENIZATION_RESULT,
            accepts=TOKENIZATION_RESULT.definition,
        ),
    )
    request = Evaluation()
    kernel = kernels().select_stream(lower(source.ir), request)()
    stream = Session((binding,), cast(Continuation[object, object], kernel), request, result=TOKENIZATION_RESULT)
    with pytest.raises(ContractError):
        stream.feed((0,), final=final)
    assert stream.closed and observer.closed and trace.base == 0 and stream.pending_size == 0
    assert request.usage.operations > 0


@pytest.mark.parametrize("chained", (False, True))
def test_input_factories_share_request_and_close_partial_initialization(chained: bool) -> None:
    with Lexer.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        b.rule("A", (("a",),))
        source = b.finish()
    observation = source.ir.observation
    assert observation is not None
    request = Evaluation(ResourceBudget(max_bytes=200))
    opened: list[Trace] = []
    calls: list[Evaluation] = []

    def binding(name: str, size: int) -> SemanticBinding:
        key = DefinitionKey("tests.input-factory", name)

        def open_(evaluation: Evaluation) -> Trace:
            calls.append(evaluation)
            evaluation.consume(operations=1, bytes=16)
            evaluation.consume(operations=1, bytes=size)
            result = Trace()
            result.values.append(0)
            opened.append(result)
            return result

        return SemanticMapping(frozenset({TOKENIZATION}), input_map=key).bind(
            observation,
            observation,
            inputs=InputCorrespondence(
                key,
                observation.input,
                observation.input,
                lambda v, _e: AdaptedInput(v),
                stream=open_,
                accepts=INDEX_WORD_INPUT,
                produces=INDEX_WORD_INPUT,
            ),
        )

    bindings = (binding("first", 16), binding("second", 1000))
    if chained:
        mapping = SemanticMapping(
            frozenset({TOKENIZATION}),
            input_map=tuple(DefinitionKey("tests.input-factory", name) for name in ("first", "second")),
        )
        bindings = (compose_bindings(mapping, observation, observation, bindings, Evaluation()),)
    # Keep kernel preparation outside this test's factory budget.
    kernel = kernels().select_stream(lower(source.ir), Evaluation())()
    with pytest.raises(ResourceLimit):
        Session(bindings, cast(Continuation[object, object], kernel), request, result=TOKENIZATION_RESULT)
    assert kernel.closed and len(opened) == 1 and opened[0].values == []
    assert calls == [request, request]
    assert 48 <= request.usage.bytes <= 200 and request.usage.operations >= 3


def test_input_factory_cannot_allocate_with_a_zero_byte_budget() -> None:
    domain = FiniteSymbols[str](("a",))
    with Lexer.builder(input_domain=domain) as b:
        b.rule("A", (("a",),))
        source = b.finish()
    target = lower(source.ir)
    assert source.ir.observation is not None and target.observation is not None
    expansion = Expansion(domain, domain, (("a",),)).bind(source.ir.observation, target.observation)
    assert expansion.inputs is not None and expansion.inputs.stream is not None
    with pytest.raises(ResourceLimit):
        expansion.inputs.stream(Evaluation(ResourceBudget(max_bytes=0)))
    request = Evaluation()
    stream = expansion.inputs.stream(request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
    stream.prepare(("a",), True, request)
    assert stream.pending_size == 1
    stream.close()
    assert stream.pending_size == 0
