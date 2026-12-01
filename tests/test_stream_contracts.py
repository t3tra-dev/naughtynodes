"""Sequence contracts are checked independently of batch argument applicability."""

import pytest
from tests.test_cleanup_selection import failing

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.encoded.lexer import Stream
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import (
    ContractError,
    DiagnosticError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.semantics import Continuation
from naughtynodes.models import Lexer
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT


def fixture() -> EncodedIR:
    with Lexer.builder(input_domain=FiniteSymbols[str](("a", "b"))) as builder:
        builder.rule("A", (("a",),))
        builder.rule("B", (("b",),))
        return lower(builder.finish().ir)


def only_zero(_snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
    for event in word:
        evaluation.consume(operations=1)
        if event != 0:
            return False
    return True


@pytest.mark.parametrize("kind", (MissingImplementation, PreconditionError))
@pytest.mark.parametrize("cleanup", (False, True))
def test_stream_start_applicability_defers_only_recoverable_failures(
    kind: type[DiagnosticError], cleanup: bool
) -> None:
    source = fixture()
    registry = Kernels[EncodedBody, tuple[int, ...], Tokenization](
        TOKENIZATION, STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )
    primary = kind("Stream start is unavailable.")
    fail = failing(primary, cleanup)
    registry.register(
        Kernel(
            DefinitionKey("tests.stream", "optional"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            priority=10,
            stream=StreamKernel(
                lambda _s, _e: pytest.fail("An unavailable stream must not open."),
                supports=lambda _s, e: fail(e),
            ),
        )
    )
    registry.register(
        Kernel(
            DefinitionKey("tests.stream", "available"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            stream=StreamKernel(lambda s, e: Stream(s, e)),
        )
    )
    request = Evaluation()
    if cleanup:
        with pytest.raises(kind) as failed:
            registry.select_stream(source, request)
        assert failed.value is primary and primary.diagnostic.cleanup_failed
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    else:
        stream = registry.select_stream(source, request)()
        result = stream.feed((0,), final=True)
        assert isinstance(result, Tokenization) and result.tokens
        assert stream.closed
    assert request.usage.operations >= 7 and request.usage.bytes >= 16


def test_restricted_batch_needs_explicit_sequence_contract() -> None:
    with pytest.raises(ContractError, match="streaming input contract"):
        Kernel[EncodedBody, tuple[int, ...], Tokenization](
            DefinitionKey("tests", "restricted"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            supports_argument=only_zero,
            stream=StreamKernel(lambda s, e: Stream(s, e)),
        )


def test_stream_checks_whole_query_chunks_and_closes_before_invalid_feed() -> None:
    source = fixture()
    registry = Kernels[EncodedBody, tuple[int, ...], Tokenization](
        TOKENIZATION, STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )
    opened: list[Stream] = []

    def open_(snapshot: Snapshot[EncodedBody], evaluation: Evaluation) -> Stream:
        stream = Stream(snapshot, evaluation)
        opened.append(stream)
        return stream

    def chunk(
        _s: Snapshot[EncodedBody],
        state: Continuation[tuple[int, ...], Tokenization],
        word: tuple[int, ...],
        _final: bool,
        evaluation: Evaluation,
    ) -> None:
        for event in word:
            evaluation.consume(operations=1)
            if event != 0:
                raise ContractError("Only a is allowed.")
        if state.position + state.pending_size + len(word) > 3:
            raise ContractError("The whole query may contain at most three symbols.")

    registry.register(
        Kernel(
            DefinitionKey("tests", "restricted"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            supports_argument=only_zero,
            stream=StreamKernel(open_, check_chunk=chunk),
        )
    )
    evaluation = Evaluation()
    stream = registry.select_stream(source, evaluation)()
    stream.feed((0, 0))
    before = evaluation.usage.operations
    with pytest.raises(ContractError, match="Only a") as failure:
        stream.feed((0, 1))
    assert failure.value.diagnostic.code == "ContractError"
    assert dict(failure.value.diagnostic.details)["phase"] == "chunk"
    assert stream.closed and opened[-1].closed
    assert evaluation.usage.operations >= before + 3
    stream = registry.select_stream(source, Evaluation())()
    stream.feed((0, 0))
    with pytest.raises(ContractError, match="whole query"):
        stream.feed((0, 0))
    assert stream.closed


def test_start_and_state_contracts_and_budget_failure() -> None:
    source = fixture()
    opened: list[Stream] = []

    def open_(snapshot: Snapshot[EncodedBody], evaluation: Evaluation) -> Stream:
        result = Stream(snapshot, evaluation)
        opened.append(result)
        return result

    def state(
        _s: Snapshot[EncodedBody], stream: Continuation[tuple[int, ...], Tokenization], evaluation: Evaluation
    ) -> None:
        evaluation.consume(operations=2)
        if stream.position > 0:
            raise ContractError("Invalid continuation invariant.")

    registry = Kernels[EncodedBody, tuple[int, ...], Tokenization](
        TOKENIZATION, STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )
    registry.register(
        Kernel(
            DefinitionKey("tests", "excluded"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            priority=10,
            stream=StreamKernel(lambda _s, _e: pytest.fail("Excluded opener ran"), supports=lambda _s, _e: False),
        )
    )
    registry.register(
        Kernel(
            DefinitionKey("tests", "invariant"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            stream=StreamKernel(open_, check_state=state),
        )
    )
    stream = registry.select_stream(source, Evaluation())()
    with pytest.raises(ContractError, match="invariant"):
        stream.feed((0,), final=True)
    assert stream.closed and opened[-1].closed
    # A fresh request's small remaining budget fails during the state check and closes its state.
    request = Evaluation(ResourceBudget(max_operations=20))
    stream = registry.select_stream(source, request)()
    request.consume(operations=20 - request.usage.operations)
    with pytest.raises(ResourceLimit):
        stream.feed(())
    assert stream.closed


def test_priority_applies_before_argument_or_stream_applicability_and_checks_ties() -> None:
    source = fixture()
    Evaluation().snapshot(source)  # Isolate kernel selection from layout construction.
    registry = Kernels[EncodedBody, tuple[int, ...], Tokenization](
        TOKENIZATION, STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )

    def scan(_s: Snapshot[EncodedBody], word: tuple[int, ...], e: Evaluation) -> bool:
        for _ in word:
            e.consume(operations=1)
        return False

    def start(_s: Snapshot[EncodedBody], e: Evaluation) -> bool:
        e.consume(operations=1000)
        return False

    registry.register(
        Kernel(
            DefinitionKey("tests", "slow-rejected"),
            lambda _: True,
            lambda _s, _a, _e: pytest.fail("Rejected kernel ran"),
            priority=-10,
            supports_argument=scan,
            stream=StreamKernel(lambda s, e: Stream(s, e), supports=start, check_chunk=lambda _s, _c, _a, _f, _e: None),
        )
    )
    registry.register(
        Kernel(
            DefinitionKey("tests", "fast"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            priority=10,
            stream=StreamKernel(lambda s, e: Stream(s, e)),
        )
    )
    request = Evaluation(ResourceBudget(max_operations=20))
    assert registry.run(source, (0,) * 1000, request) == Tokenization(())
    assert request.usage.operations < 20
    assert registry.select_stream(source, Evaluation(ResourceBudget(max_operations=20)))().feed((), final=True)
    registry.register(
        Kernel(DefinitionKey("tests", "tie"), lambda _: True, lambda _s, _a, _e: Tokenization(()), priority=10)
    )
    with pytest.raises(ContractError, match="Ambiguous"):
        registry.select(source, (), Evaluation())
