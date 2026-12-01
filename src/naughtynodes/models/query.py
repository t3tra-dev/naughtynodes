"""Surface value adapters; selection policy belongs to the registered execution."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Protocol, cast

from naughtynodes.algebra.symbol_spaces import InputDomain, ScalarDomain
from naughtynodes.execution import Execution, Query
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import ContractError, DiagnosticError
from naughtynodes.foundation.evaluation import Subject
from naughtynodes.foundation.semantics import Continuation, Pending
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, SYMBOL_WORD_INPUT, SYMBOL_WORD_RESULT

type InputRuntime[S: Hashable, R] = Execution[tuple[int, ...], R] | Execution[tuple[S, ...], R]
type WordRuntime[I: Hashable, O: Hashable] = (
    Execution[tuple[int, ...], tuple[int, ...] | None] | Execution[tuple[I, ...], tuple[O, ...] | None]
)


def shared_runtime[T](left: T | None, right: T | None) -> T | None:
    if left is not None and right is not None and left is not right:
        raise ContractError("Composition needs one explicitly shared execution registry.")
    return left if left is not None else right


def collect[S: Hashable](word: Iterable[S], evaluation: Evaluation) -> tuple[S, ...]:
    """Consume a semantic input once, charging the working buffer and published word."""
    values: list[S] = []
    for symbol in word:
        evaluation.consume(operations=1, bytes=8)
        values.append(symbol)
    evaluation.consume(bytes=8 * len(values))
    return tuple(values)


def encode[S: Hashable](
    word: Iterable[S], domain: InputDomain[S], evaluation: Evaluation, *, offset: int = 0
) -> tuple[int, ...]:
    values: list[int] = []
    for position, symbol in enumerate(word, offset):
        try:
            evaluation.consume(bytes=8)
            values.append(domain.encode(symbol, evaluation))
        except DiagnosticError as error:
            diagnostic = error.diagnostic.with_context(position=str(position))
            evaluation.record(diagnostic)
            raise type(error)(str(error), diagnostic=diagnostic) from error
    evaluation.consume(bytes=8 * len(values))
    return tuple(values)


def decode[S: Hashable](
    word: tuple[int, ...] | None, domain: ScalarDomain[S], evaluation: Evaluation
) -> tuple[S, ...] | None:
    if word is None:
        return None
    result: list[S] = []
    for symbol in word:
        evaluation.consume(bytes=8)
        result.append(domain.decode(symbol, evaluation))
    evaluation.consume(bytes=8 * len(result))
    return tuple(result)


class WordStream[S: Hashable, R](Continuation[Iterable[S], R], Protocol):
    def finish(self) -> R: ...


@dataclass(frozen=True, slots=True)
class WordQuery[S: Hashable, R](Query[Iterable[S], R]):
    open: Callable[[Evaluation], WordStream[S, R]]

    def stream(self, evaluation: Evaluation) -> WordStream[S, R]:
        return self.open(evaluation)


def identity[R](value: R, _evaluation: Evaluation) -> R:
    return value


def _bind[S: Hashable, A: Hashable, R, O](
    source: Subject[object],
    runtime: Execution[tuple[A, ...], R],
    inputs: DefinitionKey,
    result: DefinitionKey,
    convert: Callable[[Iterable[S], Evaluation, int], tuple[A, ...]],
    observe: Callable[[R, Evaluation], O],
) -> WordQuery[S, O]:
    query = runtime.plan(source, inputs=inputs, result=result)

    def execute(word: Iterable[S], evaluation: Evaluation) -> O:
        return observe(query.execute(convert(word, evaluation, 0), evaluation), evaluation)

    def open_(evaluation: Evaluation) -> WordStream[S, O]:
        return _BoundaryStream(
            convert,
            observe,
            lambda: runtime.stream(source, evaluation, inputs=inputs, result=result),
            evaluation,
        )

    return WordQuery(query.definition, execute, open_)


def value_query[S: Hashable, R, O](
    source: Subject[object],
    domain: InputDomain[S],
    runtime: InputRuntime[S, R],
    result: DefinitionKey,
    observe: Callable[[R, Evaluation], O],
) -> WordQuery[S, O]:
    """Bind a word input and observation-specific result conversion once for batch and stream queries."""
    if runtime.inputs == SYMBOL_WORD_INPUT:
        runtime.require_representation(SYMBOL_WORD_INPUT, result)
        return _bind(
            source,
            cast(Execution[tuple[S, ...], R], runtime),
            SYMBOL_WORD_INPUT,
            result,
            lambda word, evaluation, _offset: collect(word, evaluation),
            observe,
        )
    inputs = domain.encoding.format(INDEX_WORD_INPUT)
    if runtime.inputs not in (INDEX_WORD_INPUT, inputs) or runtime.result != result:
        raise ContractError("Execution and caller require different input or result representations.")
    return _bind(
        source,
        cast(Execution[tuple[int, ...], R], runtime),
        inputs,
        result,
        lambda word, evaluation, offset: encode(word, domain, evaluation, offset=offset),
        observe,
    )


def acceptance_query[S: Hashable](
    source: Subject[object], domain: InputDomain[S], runtime: InputRuntime[S, bool]
) -> WordQuery[S, bool]:
    return value_query(source, domain, runtime, BOOLEAN_RESULT.definition, identity)


def transduction_query[I: Hashable, O: Hashable](
    source: Subject[object],
    inputs: InputDomain[I],
    outputs: ScalarDomain[O],
    runtime: WordRuntime[I, O],
) -> WordQuery[I, tuple[O, ...] | None]:
    if runtime.inputs == SYMBOL_WORD_INPUT or runtime.result == SYMBOL_WORD_RESULT.definition:
        runtime.require_representation(SYMBOL_WORD_INPUT, SYMBOL_WORD_RESULT.definition)
        return _bind(
            source,
            cast(Execution[tuple[I, ...], tuple[O, ...] | None], runtime),
            SYMBOL_WORD_INPUT,
            SYMBOL_WORD_RESULT.definition,
            lambda word, evaluation, _offset: collect(word, evaluation),
            identity,
        )
    input_format = inputs.encoding.format(INDEX_WORD_INPUT)
    result_format = outputs.encoding.format(INDEX_WORD_RESULT.definition)
    if runtime.inputs not in (INDEX_WORD_INPUT, input_format) or runtime.result not in (
        INDEX_WORD_RESULT.definition,
        result_format,
    ):
        raise ContractError("Execution and caller require different input or result representations.")
    return _bind(
        source,
        cast(Execution[tuple[int, ...], tuple[int, ...] | None], runtime),
        input_format,
        result_format,
        lambda word, evaluation, offset: encode(word, inputs, evaluation, offset=offset),
        lambda word, evaluation: decode(word, outputs, evaluation),
    )


class _BoundaryStream[S: Hashable, A: Hashable, R, O]:
    """Request-local conversion and lifecycle; positions are in the bound caller's input coordinates."""

    def __init__(
        self,
        convert: Callable[[Iterable[S], Evaluation, int], tuple[A, ...]],
        observe: Callable[[R, Evaluation], O],
        open_: Callable[[], Continuation[tuple[A, ...], R]],
        evaluation: Evaluation,
    ) -> None:
        self.evaluation = evaluation
        self._convert, self._observe, self._open = convert, observe, open_
        self._session: Continuation[tuple[A, ...], R] | None = None
        self._closed = False
        self._received = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def position(self) -> int:
        return 0 if self._session is None else self._session.position

    @property
    def pending_size(self) -> int:
        return 0 if self.closed or self._session is None else self._session.pending_size

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_all((self._session,), self.evaluation)

    def feed(self, value: Iterable[S], *, final: bool = False) -> O | Pending:
        if self.closed:
            raise ContractError("Query stream is closed.")
        try:
            converted = self._convert(value, self.evaluation, self._received)
            self._received += len(converted)
            if self._session is None:
                self._session = self._open()
            result = self._session.feed(converted, final=final)
            if final and isinstance(result, Pending):
                raise ContractError("A finished query must publish its terminal result.")
            if final or self._session.closed:
                self.close()
            return result if isinstance(result, Pending) else self._observe(result, self.evaluation)
        except BaseException as error:
            close_all((self,), self.evaluation, failure=error)
            raise

    def finish(self) -> O:
        result = self.feed((), final=True)
        assert not isinstance(result, Pending)
        return result
