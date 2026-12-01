"""Demand composition and atomic streaming of partial word functions."""

from dataclasses import dataclass, replace
from itertools import product

import pytest
from tests.test_config_value_contracts import tagged
from tests.test_register_transducer import delayed

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import Pending, SemanticMapping
from naughtynodes.machine.repr import STAGE, SUBSEQUENTIAL, MachineBody, MachineIR
from naughtynodes.machine.words import WORD_STEPS
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION, subsequential_schema
from naughtynodes.standard import configure, transduction
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSource, WordStepper


def word_runtime(capability: Capability[object, WordSource]) -> Execution[tuple[int, ...], tuple[int, ...] | None]:
    planner, checks = configure(meaning=WORD_FUNCTION)
    planner.providers.register(STAGE, WORD_STEPS, capability)
    return transduction(planner=planner, checkers=checks)


def finite_identity(domain: FiniteSymbols[str]) -> FunctionalWordTransducer[str, str]:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for symbol in domain.symbols:
            b.transition(source=q, target=q, input=b.symbol(symbol), output=b.word((symbol,)))
        return b.finish()


@dataclass(frozen=True, slots=True)
class RetainedWords:
    inner: MachineIR

    @property
    def schema(self) -> MachineSchema:
        return self.inner.schema


@dataclass(frozen=True, slots=True)
class WrappedWords(MachineIR):
    pass


@pytest.mark.parametrize("config", (False, True))
def test_word_composition_prepares_external_factors_using_the_facade_runtime(config: bool) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    native = finite_identity(domain)
    inner = delayed(domain, "a") if config else native
    runtime = transduction()
    contract = OptimizationContract(
        DefinitionKey("tests.words", "unwrap"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping.preserve(WORD_FUNCTION),
    )
    visited: list[MachineIR] = []

    def unwrap(source: MachineIR) -> MachineIR:
        def run(evaluation: Evaluation) -> Snapshot[MachineBody]:
            relation = evaluation.snapshot(source).body.relation
            assert isinstance(relation, RetainedWords)
            visited.append(source)
            return evaluation.snapshot(relation.inner)

        return MachineIR(
            Ref.deferred(Call(source.context, contract, (source.reference,), run, lambda _: None)), source.schema
        )

    runtime.planner.register_preparation(
        contract,
        unwrap,
        provides=(WORD_STEPS,) if config else (SUBSEQUENTIAL, WORD_STEPS),
        supports=lambda source: isinstance(source, WrappedWords),
    )
    external = FunctionalWordTransducer(
        domain, domain, WrappedWords.from_relation(RetainedWords(inner.ir)), runtime=runtime
    )
    for left, right in ((external, native), (native, external), (external, external)):
        visited.clear()
        composed = automata.compose(left, right)
        assert not visited and not composed.ir.reference.cached
        request = Evaluation()
        assert composed.transduce(("b", "a"), evaluation=request) == ("b", "a")
        assert visited and any(d.code == "verified-preparation" for d in request.diagnostics)
        stream = composed.stream()
        stream.feed(("b",))
        stream.feed(("a",))
        assert stream.finish() == ("b", "a")
    prepared_config = replace(delayed(domain, "a"), runtime=runtime)
    assert prepared_config.compose(external).transduce(("a", "b")) == ("a", "b")


def test_unbounded_config_composition_is_lazy_and_flushes_terminals_through_each_factor() -> None:
    source = delayed(IntegerSymbols(), 0)
    composed = automata.compose(source, source)
    assert not composed.ir.reference.cached
    for length in range(4):
        for word in product((-2, 0, 3), repeat=length):
            request = Evaluation(ResourceBudget(max_states=30))
            assert composed.transduce(word, evaluation=request) == word
            assert request.usage.states <= 30
    assert source.compose(source).transduce((2**200, -(2**100))) == (2**200, -(2**100))
    # Terminal output of an upstream factor is ordinary input to the next factor.
    tags = tagged()
    outputs = tags.output_domain
    assert isinstance(outputs, FiniteSymbols)
    pipeline = automata.compose(tags, delayed(outputs, "same"))
    for word in ((), (1,), (1, 1, 2)):
        assert pipeline.transduce(word) == tags.reference_transduce(word)


def test_finite_native_and_config_factors_compose_in_both_orders_and_stream() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    native, config = finite_identity(domain), delayed(domain, "a")
    for source in (
        automata.compose(native, config),
        automata.compose(config, native),
        automata.compose(native, native),
    ):
        assert source.transduce(("b", "a")) == ("b", "a")
        stream = source.stream()
        assert isinstance(stream.feed(("b",)), Pending)
        assert isinstance(stream.feed(("a",)), Pending)
        assert stream.position == 0 and stream.pending_size == 2
        assert stream.finish() == ("b", "a")
        assert stream.closed and stream.position == 2 and stream.pending_size == 0


def test_deep_config_composition_uses_iterative_factor_execution() -> None:
    domain = IntegerSymbols()
    identity = delayed(domain, 0)
    result = identity.compose(identity)
    for _ in range(410):
        result = automata.compose(result, identity)
    assert not result.ir.reference.cached
    assert result.transduce((5, 6)) == (5, 6)


def rejector() -> RegisterTransducer[str, str]:
    domain = FiniteSymbols[str](("a", "b"))
    with RegisterTransducer.builder(input_domain=domain, fields=("count",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.symbol("a"),
            updates={"count": b.add(b.field("count"), b.integer(1))},
            output=b.emit(b.symbol_value("a")),
        )
        return b.finish(accept=b.less(b.field("count"), b.integer(3)))


def test_pending_rejection_and_empty_output_are_distinct_at_all_chunk_boundaries() -> None:
    source = rejector()
    for length in range(5):
        for word in product(("a", "b"), repeat=length):
            expected = source.reference_transduce(word)
            for split in range(length + 1):
                stream = source.stream()
                for chunk in (word[:split], (), word[split:]):
                    if not stream.closed:
                        result = stream.feed(chunk)
                        assert result is None or isinstance(result, Pending)
                actual = None if stream.closed else stream.finish()
                assert actual == expected
                assert stream.closed and stream.pending_size == 0
    stream = source.stream()
    assert isinstance(stream.feed(("a",)), Pending)
    assert stream.feed(("b",)) is None
    with pytest.raises(ContractError, match="closed"):
        stream.finish()
    assert source.stream().finish() == ()


def test_independent_sessions_and_failure_release_uncommitted_output() -> None:
    source = delayed(IntegerSymbols(), 0)
    first, second = source.stream(), source.stream()
    assert isinstance(first.feed((1, 2)), Pending)
    assert isinstance(second.feed((8,)), Pending)
    assert first.finish() == (1, 2)
    assert second.finish() == (8,)
    failed = source.stream(evaluation=Evaluation(ResourceBudget(max_bytes=1200)))
    with pytest.raises(ResourceLimit):
        failed.feed((1,) * 100)
    assert failed.closed and failed.pending_size == 0
    first = source.stream()
    assert isinstance(first.feed((1,)), Pending)
    first.close()
    assert first.pending_size == 0
    with pytest.raises(ContractError):
        first.feed((2,))


@dataclass(frozen=True, slots=True)
class RepeatWords:
    """An external immutable owner that has no config enumerator or built-in relation."""

    domain: IntegerSymbols
    repetitions: int

    @property
    def schema(self) -> MachineSchema:
        return subsequential_schema(self.domain.type, self.domain.type)

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        evaluation.consume(states=1, bytes=64)
        return RepeatSession(self.repetitions)


class RepeatSession:
    def __init__(self, repetitions: int) -> None:
        self.repetitions = repetitions
        self.closed = False

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...]:
        assert not self.closed
        evaluation.consume(operations=self.repetitions, bytes=8 * self.repetitions)
        return (event,) * self.repetitions

    def finish(self, evaluation: Evaluation) -> tuple[int, ...]:
        evaluation.consume(operations=1)
        return ()

    def close(self) -> None:
        self.closed = True


def repeat_provider(snapshot: Snapshot[object]) -> WordSource | None:
    return (
        snapshot.body.relation
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, RepeatWords)
        else None
    )


def test_external_word_capability_is_kept_by_surface_composition_and_stream() -> None:
    domain = IntegerSymbols()
    capability = Capability(DefinitionKey("tests.words", "repeat"), repeat_provider)
    ir = MachineIR.from_relation(RepeatWords(domain, 2))
    external = FunctionalWordTransducer(domain, domain, ir, runtime=word_runtime(capability))
    assert external.transduce((3,)) == (3, 3)
    combined = automata.compose(external, delayed(domain, 0))
    composed = automata.compose(combined, external)
    assert composed.transduce((1, 2)) == (1, 1, 1, 1, 2, 2, 2, 2)
    stream = composed.stream()
    assert isinstance(stream.feed((1,)), Pending)
    assert stream.feed((2,), final=True) == (1, 1, 1, 1, 2, 2, 2, 2)


def test_deep_external_composition_has_flat_dispatch_and_independent_occurrences() -> None:
    domain = IntegerSymbols()
    capability = Capability(DefinitionKey("tests.words", "repeat"), repeat_provider)
    external = FunctionalWordTransducer(
        domain, domain, MachineIR.from_relation(RepeatWords(domain, 1)), runtime=word_runtime(capability)
    )
    result = external
    for _ in range(410):
        result = automata.compose(result, external)
    assert not result.ir.reference.cached
    evaluation = Evaluation(ResourceBudget(max_operations=1_000_000, max_bytes=30_000_000))
    assert result.transduce((5, 6), evaluation=evaluation) == (5, 6)
    # Registration sharing must not merge the configs of repeated factor occurrences.
    assert evaluation.usage.states >= 411
    stream = result.stream()
    assert isinstance(stream.feed((7,)), Pending)
    assert stream.finish() == (7,)


def test_pending_skips_observers_and_keeps_correspondence_history_until_commit() -> None:
    from typing import cast

    from naughtynodes.execution import Session
    from naughtynodes.foundation.ir import Attribute
    from naughtynodes.foundation.semantics import (
        AdaptedInput,
        Continuation,
        Correspondence,
        InputCorrespondence,
        SemanticMapping,
    )
    from naughtynodes.machine.register_output import RegisterOutputRelation
    from naughtynodes.machine.words import RegisterWords
    from naughtynodes.semantics.words import WORD_FUNCTION
    from naughtynodes.word_execution import WordSession

    source = delayed(IntegerSymbols(), 0)
    evaluation = Evaluation()
    relation = evaluation.snapshot(source).body.relation
    assert isinstance(relation, RegisterOutputRelation)
    observation = source.ir.observation
    assert observation is not None

    class Trace:
        def __init__(self) -> None:
            self.total = 0
            self.committed = 0
            self.closed = False

        @property
        def pending_size(self) -> int:
            return self.total - self.committed

        def prepare(self, value: object, final: bool, evaluation: Evaluation) -> AdaptedInput:
            word = cast(tuple[int, ...], value)
            evaluation.consume(operations=len(word), bytes=8 * len(word))
            self.total += len(word)
            return AdaptedInput(word, self.total)

        def release(self, position: int, evaluation: Evaluation) -> int:
            evaluation.consume(operations=1)
            assert position in (0, self.total)
            self.committed = position
            return position

        def close(self) -> None:
            self.closed = True

    trace = Trace()

    def observe(value: object, provenance: Attribute, request: Evaluation) -> object:
        request.consume(operations=1)
        # Invoking this on an intermediate chunk would have neither a result nor the complete history.
        assert value == (1, 2, 3) and provenance == 3
        return value

    mapping = SemanticMapping(
        frozenset((WORD_FUNCTION,)),
        input_map=DefinitionKey("tests.words", "trace"),
        result_observer=DefinitionKey("tests.words", "observe"),
    )
    inputs = InputCorrespondence(
        mapping.input_map,
        observation.input,
        observation.input,
        lambda value, _e: AdaptedInput(value, len(cast(tuple[int, ...], value))),
        stream=lambda _e: trace,
        accepts=INDEX_WORD_INPUT,
        produces=INDEX_WORD_INPUT,
    )
    observer = Correspondence(
        DefinitionKey("tests.words", "observe"),
        observation.result,
        observation.result,
        observe,
        prefix_safe=True,
        result=INDEX_WORD_RESULT,
        accepts=INDEX_WORD_RESULT.definition,
    )
    binding = mapping.bind(observation, observation, inputs=inputs, observer=observer)
    kernel = WordSession(RegisterWords(relation), evaluation)
    session = Session((binding,), cast(Continuation[object, object], kernel), evaluation, result=INDEX_WORD_RESULT)
    assert isinstance(session.feed((1,)), Pending)
    assert isinstance(session.feed((2, 3)), Pending)
    assert trace.committed == 0 and session.pending_size == 3
    assert session.feed((), final=True) == (1, 2, 3)
    assert trace.committed == 3 and trace.closed and session.closed
