"""Request-local execution of partial word functions, independent of an IR stage."""

from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import islice
from typing import Protocol, cast

from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.algebra.symbol_spaces import ScalarEncoding, intrinsic_encoding
from naughtynodes.algorithms import Kernels, StreamKernel
from naughtynodes.foundation import Evaluation, Snapshot
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    DiagnosticError,
    MissingImplementation,
    Undefined,
)
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import PENDING, Continuation, Observation, Pending
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.words import WORD_FUNCTION, scalar_word_input, scalar_word_result
from naughtynodes.transition import MachineSchema


class WordStepper(Protocol):
    """Request-local config, independent of any exhaustive enumeration capability."""

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None: ...
    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None: ...
    def close(self) -> None: ...


class WordSource(Protocol):
    """Accepted input range and guaranteed output range, with one scalar interpretation each.

    For opaque input interpretations, optional ``input_universe`` declares the
    entire semantic input range. Streaming requires coverage of that range;
    known canonical domains provide it intrinsically.
    """

    @property
    def schema(self) -> MachineSchema: ...
    @property
    def input_encoding(self) -> ScalarEncoding: ...
    @property
    def output_encoding(self) -> ScalarEncoding: ...
    def open(self, evaluation: Evaluation) -> WordStepper: ...


def input_universe(source: WordSource) -> ScalarEncoding | None:
    declared = getattr(source, "input_universe", None)
    intrinsic = intrinsic_encoding(source.schema.input)
    if intrinsic is not None and not intrinsic.same_interpretation(source.input_encoding):
        intrinsic = None
    if declared is not None:
        if not isinstance(declared, ScalarEncoding) or not declared.same_interpretation(source.input_encoding):
            raise ContractError("Word input universe must use the provider's input interpretation.")
        if intrinsic is not None and declared != intrinsic:
            raise ContractError("Word input universe disagrees with its semantic domain.")
    return intrinsic if declared is None else declared


def require_range(produced: ScalarEncoding, accepted: ScalarEncoding, evaluation: Evaluation) -> None:
    if not accepted.covers(produced, evaluation):
        message = "Word value representations or ranges do not satisfy the consumer's input condition."
        raise MissingImplementation(message, diagnostic=Diagnostic("word-range-mismatch", message))


def validate_source(source: WordSource, schema: MachineSchema) -> None:
    """A provider's declaration must describe the source's complete word observation."""
    if (
        source.schema != schema
        or schema.input != source.input_encoding.domain
        or schema.output != word_type(source.output_encoding.domain)
        or schema.observation != Observation(WORD_FUNCTION, schema.input, schema.output)
    ):
        raise ContractError("Word provider must bind its input/output encodings to the complete source schema.")
    input_universe(source)


def bind_kernels[B](
    registry: Kernels[B, tuple[int, ...], tuple[int, ...] | None],
    definition: DefinitionKey,
    source: WordSource,
    evaluation: Evaluation,
) -> Kernels[B, tuple[int, ...], tuple[int, ...] | None]:
    """Pin one provider in its input/result contracts and both execution entry points."""
    evaluation.consume(operations=len(registry.implementations), bytes=64 + 40 * len(registry.implementations))
    bound = Kernels[B, tuple[int, ...], tuple[int, ...] | None](
        registry.operation,
        registry.stage,
        inputs=scalar_word_input(source.input_encoding, evaluation),
        result=scalar_word_result(source.output_encoding, evaluation),
    )

    def open_(_snapshot: object, request: Evaluation) -> WordSession:
        return WordSession(source, request)

    def run(_snapshot: object, word: tuple[int, ...], request: Evaluation) -> tuple[int, ...] | None:
        result = open_(_snapshot, request).feed(word, final=True)
        assert not isinstance(result, Pending)
        return result

    def supports(_snapshot: object) -> bool:
        return True

    for entry in registry.implementations:
        if entry.definition != definition:
            bound.register(entry)
            continue

        def accepts(
            snapshot: Snapshot[B],
            word: tuple[int, ...],
            request: Evaluation,
            original: Callable[[Snapshot[B], tuple[int, ...], Evaluation], bool] | None = entry.supports_argument,
        ) -> bool:
            universe = input_universe(source)
            if universe is not None:
                validate_input(word, universe, request)
            elif type(word) is not tuple:
                raise ContractError("Word input must be an immutable tuple.")
            applicable = True
            for value in word:
                request.consume(operations=max(1, (value.bit_length() + 31) // 32) if type(value) is int else 1)
                applicable &= source.input_encoding.contains(value)
            if not applicable:
                message = "Word input exceeds this provider's accepted range."
                raise MissingImplementation(message, diagnostic=Diagnostic("word-input-range", message))
            return original is None or original(snapshot, word, request)

        stream = entry.stream
        if stream is not None:

            def stream_supports(
                snapshot: Snapshot[B],
                request: Evaluation,
                original: StreamKernel[B, tuple[int, ...], tuple[int, ...] | None] = stream,
            ) -> bool:
                universe = input_universe(source)
                if universe is None:
                    raise MissingImplementation("Word streaming needs a declared complete input universe.")
                require_range(universe, source.input_encoding, request)
                return original.supports(snapshot, request)

            def check_chunk(
                snapshot: Snapshot[B],
                state: Continuation[tuple[int, ...], tuple[int, ...] | None],
                word: tuple[int, ...],
                final: bool,
                request: Evaluation,
                original: StreamKernel[B, tuple[int, ...], tuple[int, ...] | None] = stream,
            ) -> None:
                # WordSession validates all received values with absolute positions.
                if original.check_chunk is not None:
                    original.check_chunk(snapshot, state, word, final, request)

            stream = replace(stream, open=open_, supports=stream_supports, check_chunk=check_chunk)
        bound.register(
            replace(
                entry,
                supports=supports,
                run=run,
                capabilities=(),
                supports_argument=accepts,
                stream=stream,
            )
        )
    return bound


def is_defined(source: WordSource) -> bool:
    """Optional provider guarantee: every valid word accepts or rejects, never becomes undefined.

    This is independent of acceptance totality and of resource availability. An
    undeclared guarantee is conservative; it cannot justify skipping a prefix.
    """
    return getattr(source, "defined", False) is True


def validate_input(word: tuple[int, ...], encoding: ScalarEncoding, evaluation: Evaluation, *, offset: int = 0) -> None:
    """Validate every received event independently of early semantic rejection."""
    if type(word) is not tuple:
        message = "Word input must be an immutable tuple."
        raise ContractError(message, diagnostic=Diagnostic("input-domain", message, (("position", str(offset)),)))
    for position, event in enumerate(cast(tuple[object, ...], word), offset):
        try:
            evaluation.consume(operations=max(1, (event.bit_length() + 31) // 32) if isinstance(event, int) else 1)
            if not encoding.contains(event):
                message = "Word input is outside its declared domain."
                raise ContractError(message, diagnostic=Diagnostic("input-domain", message))
        except DiagnosticError as error:
            error.diagnostic = error.diagnostic.with_context(position=str(position))
            raise


class _CheckedStepper:
    def __init__(self, owner: WordSource, evaluation: Evaluation) -> None:
        require_immutable(owner, evaluation)
        validate_source(owner, owner.schema)
        self.owner = owner
        self.evaluation = evaluation
        self.inner = owner.open(evaluation)
        self.closed = False

    def _run(self, action: Callable[[], tuple[int, ...] | None], evaluation: Evaluation) -> tuple[int, ...] | None:
        if self.closed:
            raise ContractError("Word stepper is closed.")
        try:
            result = action()
            if result is not None:
                if type(result) is not tuple:
                    raise ContractError("Word steps must return immutable output words.")
                for value in result:
                    evaluation.consume(operations=1)
                    if not self.owner.output_encoding.contains(value):
                        message = "Word step emitted outside its declared output domain."
                        raise ContractError(message, diagnostic=Diagnostic("output-domain", message))
        except BaseException as error:
            if isinstance(error, Undefined) and not error.diagnostic.cleanup_failed and is_defined(self.owner):
                message = f"A word provider declared defined became undefined: {error}"
                failure = ContractError(message, diagnostic=error.diagnostic)
                close_all((self,), evaluation, failure=failure)
                raise failure from error
            close_all((self,), evaluation, failure=error)
            raise
        if result is None:
            self.close()
        return result

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        if not self.owner.input_encoding.contains(event):
            message = "Word step input is outside its declared domain."
            error = ContractError(message, diagnostic=Diagnostic("input-domain", message))
            close_all((self,), evaluation, failure=error)
            raise error
        return self._run(lambda: self.inner.step(event, evaluation), evaluation)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        result = self._run(lambda: self.inner.finish(evaluation), evaluation)
        self.close()
        return result

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            close_all((self.inner,), self.evaluation)


class PipelineStepper:
    def __init__(self, factors: Iterable[WordSource], evaluation: Evaluation) -> None:
        self.parts: list[_CheckedStepper] = []
        self.evaluation = evaluation
        self._closed = False
        self._stop: int | None = None
        self._failure: DiagnosticError | None = None
        self._position = 0
        self._defined_prefix = [True]
        try:
            for factor in factors:
                evaluation.consume(operations=1, bytes=32)
                if self.parts and not factor.input_encoding.covers(self.parts[-1].owner.output_encoding, evaluation):
                    raise ContractError("Word factors have incompatible intermediate value representations or ranges.")
                self.parts.append(_CheckedStepper(factor, evaluation))
                self._defined_prefix.append(self._defined_prefix[-1] and is_defined(factor))
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        parts, self.parts = self.parts, []
        close_all(parts, self.evaluation)

    def _invoke(self, index: int, event: int | None, evaluation: Evaluation) -> tuple[int, ...] | None:
        evaluation.consume(operations=1)
        part = self.parts[index]
        try:
            result = part.finish(evaluation) if event is None else part.step(event, evaluation)
        except DiagnosticError as error:
            details = dict(error.diagnostic.details)
            details["factor"] = str(index)
            if index and "position" in details:
                details.setdefault("factor_position", details.pop("position"))
            details.setdefault("position", str(self._position))
            diagnostic = replace(error.diagnostic, message=str(error), details=tuple(details.items()))
            failure = type(error)(str(error), diagnostic=diagnostic)
            if not isinstance(error, Undefined) or error.diagnostic.cleanup_failed:
                raise failure from error
            self._stop, self._failure = index, failure
            close_all(islice(self.parts, index, None), evaluation)
            return None
        if result is None:
            self._stop, self._failure = index, None
            close_all(islice(self.parts, index, None), evaluation)
        return result

    def _propagate(self, start: int, word: tuple[int, ...], output: list[int], evaluation: Evaluation) -> None:
        # Resume a producer's remaining word only after its current event has
        # reached every downstream factor. Frames retain words without copying.
        evaluation.consume(bytes=32)
        pending = [(start, word, 0)]
        while pending:
            index, events, cursor = pending.pop()
            if self._stop is not None and index >= self._stop:
                continue
            if index == len(self.parts):
                evaluation.consume(operations=len(events), bytes=8 * len(events))
                output.extend(events)
                continue
            if cursor == len(events):
                continue
            if cursor + 1 < len(events):
                evaluation.consume(bytes=32)
                pending.append((index, events, cursor + 1))
            result = self._invoke(index, events[cursor], evaluation)
            if result is None:
                continue
            if result:
                evaluation.consume(bytes=32)
                pending.append((index + 1, result, 0))

    def _advance(self, word: tuple[int, ...], final: bool, evaluation: Evaluation) -> tuple[int, ...] | None:
        if self._closed:
            raise ContractError("Word pipeline is closed.")
        try:
            evaluation.consume(bytes=32)
            output: list[int] = []
            self._propagate(0, word, output, evaluation)
            if final:
                for index in range(len(self.parts)):
                    if self._stop is not None and index >= self._stop:
                        break
                    result = self._invoke(index, None, evaluation)
                    if result is not None:
                        self._propagate(index + 1, result, output, evaluation)
            # A provisional downstream outcome becomes observable only after
            # every preceding word function has accepted. Rejection can finish
            # early when no preceding function can become undefined.
            if self._stop is not None and (
                final or self._stop == 0 or (self._failure is None and self._defined_prefix[self._stop])
            ):
                failure = self._failure
                self.close()
                if failure is not None:
                    raise failure
                return None
            if final:
                self.close()
            self._position += len(word)
            evaluation.consume(bytes=8 * len(output))
            return tuple(output)
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        return self._advance((event,), False, evaluation)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        return self._advance((), True, evaluation)


class WordSession:
    """Atomic partial-word observation: pending output is committed only at successful EOF."""

    def __init__(self, source: WordSource, evaluation: Evaluation) -> None:
        self.evaluation = evaluation
        self.stepper = _CheckedStepper(source, evaluation)
        self._closed = False
        self._position = 0
        self._read = 0
        self._output: list[int] = []

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def position(self) -> int:
        return self._position

    @property
    def pending_size(self) -> int:
        return 0 if self.closed else self._read

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._output.clear()
        close_all((self.stepper,), self.evaluation)

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> tuple[int, ...] | None | Pending:
        if self.closed:
            raise ContractError("Word continuation is closed.")
        request = self.evaluation
        try:
            validate_input(value, self.stepper.owner.input_encoding, request, offset=self._read)
            for event in value:
                request.consume(operations=1)
                output = self.stepper.step(event, request)
                self._read += 1
                if output is None:
                    self.close()
                    return None
                request.consume(bytes=8 * len(output), operations=len(output))
                self._output.extend(output)
            if not final:
                return PENDING
            suffix = self.stepper.finish(request)
            if suffix is None:
                self.close()
                return None
            request.consume(bytes=8 * (len(self._output) + len(suffix)), operations=len(suffix))
            result = (*self._output, *suffix)
            self._position = self._read
            self.close()
            return result
        except DiagnosticError as error:
            close_all((self,), request, failure=error)
            details = dict(error.diagnostic.details)
            details.setdefault("position", str(self._read))
            diagnostic = replace(error.diagnostic, message=str(error), details=tuple(details.items()))
            request.record(diagnostic)
            raise type(error)(str(error), diagnostic=diagnostic) from error
        except BaseException as error:
            close_all((self,), request, failure=error)
            raise
