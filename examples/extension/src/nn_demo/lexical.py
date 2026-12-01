"""Length-changing symbol adapters carry exact source boundaries into token observations."""

from collections import deque
from collections.abc import Hashable
from dataclasses import dataclass
from typing import cast

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    Correspondence,
    InputCorrespondence,
    Observation,
    SemanticBinding,
    SemanticMapping,
)
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT, SYMBOL_WORD_INPUT

EXPAND, SPANS, RESTORE = (DefinitionKey("nn_demo.lexical", name) for name in ("expand", "spans", "restore"))
MAPPING = SemanticMapping(frozenset({TOKENIZATION}), input_map=EXPAND, result_map=SPANS, result_observer=RESTORE)


@dataclass(frozen=True, slots=True)
class Expansion[I: Hashable, O: Hashable]:
    inputs: FiniteSymbols[I]
    outputs: FiniteSymbols[O]
    words: tuple[tuple[O, ...], ...]

    def __post_init__(self) -> None:
        if self.inputs.context is not self.outputs.context or len(self.words) != len(self.inputs.symbols):
            raise ContractError("Symbol expansion needs matching contexts and one word per source symbol.")
        if type(self.words) is not tuple or any(type(word) is not tuple or not word for word in self.words):
            raise ContractError("This exact-boundary adapter requires nonempty immutable symbol expansions.")
        for word in self.words:
            for symbol in word:
                self.outputs.index(symbol)

    def prepare(self, value: object, evaluation: Evaluation) -> AdaptedInput:
        stream = ExpansionStream(self, evaluation)
        try:
            return stream.prepare(value, True, evaluation)
        finally:
            stream.close()

    @staticmethod
    def restore_position(position: int, provenance: Attribute, evaluation: Evaluation) -> int | None:
        if not isinstance(provenance, tuple) or len(provenance) != 2:
            raise ContractError("Position restoration requires input boundary provenance.")
        base, offsets = provenance
        if type(base) is not int or not isinstance(offsets, tuple):
            raise ContractError("Invalid position provenance.")
        for index, offset in enumerate(offsets, start=base):
            evaluation.consume(operations=1)
            if position == offset:
                return index
        return None

    @staticmethod
    def spans(value: object, provenance: Attribute, evaluation: Evaluation, *, reverse: bool) -> Tokenization:
        if not isinstance(value, Tokenization) or not isinstance(provenance, tuple):
            raise ContractError("Token correspondence needs token observations and input boundary provenance.")
        if len(provenance) != 2:
            raise ContractError("Token correspondence needs a base position and immutable boundaries.")
        base, offsets = provenance
        if type(base) is not int or not isinstance(offsets, tuple) or base < 0:
            raise ContractError("Invalid source position.")
        positions: dict[int, int] = {}
        previous = -1
        for source, offset in enumerate(offsets, start=base):
            evaluation.consume(operations=1, bytes=16)
            if type(offset) is not int or offset <= previous or (source == 0 and offset != 0):
                raise ContractError("Invalid input boundary provenance.")
            positions[offset if reverse else source] = source if reverse else offset
            previous = offset
        if not positions:
            raise ContractError("Input boundary provenance must include the initial position.")

        def position(index: int) -> int:
            evaluation.consume(operations=1)
            if type(index) is not int or index not in positions:
                raise ContractError("The observed position has no exact source boundary.")
            return positions[index]

        tokens: list[Token] = []
        for token in value.tokens:
            evaluation.consume(operations=1, bytes=24)
            if token.end < token.begin:
                raise ContractError("Invalid token range.")
            tokens.append(Token(token.kind, position(token.begin), position(token.end)))
        failure = None if value.failure is None else position(value.failure)
        return Tokenization(tuple(tokens), failure)

    def bind(self, source: Observation, target: Observation) -> SemanticBinding:
        if source.input != self.inputs.type or target.input != self.outputs.type:
            raise ContractError("Expansion observations must use the declared symbol domains.")
        return MAPPING.bind(
            source,
            target,
            inputs=InputCorrespondence(
                EXPAND,
                source.input,
                target.input,
                self.prepare,
                stream=lambda e: ExpansionStream(self, e),
                restore_position=self.restore_position,
                accepts=SYMBOL_WORD_INPUT,
                produces=INDEX_WORD_INPUT,
            ),
            results=Correspondence(
                SPANS,
                source.result,
                target.result,
                lambda value, trace, e: self.spans(
                    value,
                    trace,
                    e,
                    reverse=False,
                ),
                result=TOKENIZATION_RESULT,
                accepts=TOKENIZATION_RESULT.definition,
            ),
            observer=Correspondence(
                RESTORE,
                target.result,
                source.result,
                lambda value, trace, e: self.spans(
                    value,
                    trace,
                    e,
                    reverse=True,
                ),
                prefix_safe=True,
                result=TOKENIZATION_RESULT,
                accepts=TOKENIZATION_RESULT.definition,
            ),
        )


class ExpansionStream[I: Hashable, O: Hashable]:
    def __init__(self, expansion: Expansion[I, O], evaluation: Evaluation) -> None:
        evaluation.consume(operations=1, bytes=64)
        self.expansion = expansion
        self.offsets: deque[int] = deque((0,))
        self.base = 0
        self.end = 0
        self.closed = False

    @property
    def pending_size(self) -> int:
        return max(0, len(self.offsets) - 1)

    def prepare(self, value: object, final: bool, evaluation: Evaluation) -> AdaptedInput:
        if self.closed or not isinstance(value, tuple):
            raise ContractError("Symbol expansion needs an open stream and an input word.")
        result: list[int] = []
        for symbol in cast(tuple[I, ...], value):
            evaluation.consume(operations=1, bytes=8)
            for output in self.expansion.words[self.expansion.inputs.index(symbol)]:
                evaluation.consume(operations=1, bytes=8)
                result.append(self.expansion.outputs.index(output))
                self.end += 1
            self.offsets.append(self.end)
        evaluation.consume(operations=len(self.offsets), bytes=8 * len(self.offsets))
        return AdaptedInput(tuple(result), (self.base, tuple(self.offsets)))

    def release(self, position: int, evaluation: Evaluation) -> int:
        if self.closed or type(position) is not int or not self.offsets or position < self.offsets[0]:
            raise ContractError("Invalid committed boundary for symbol expansion.")
        while self.offsets and self.offsets[0] < position:
            evaluation.consume(operations=1)
            self.offsets.popleft()
            self.base += 1
        if not self.offsets or self.offsets[0] != position:
            raise ContractError("The observed position has no exact source boundary.")
        return self.base

    def close(self) -> None:
        self.closed = True
        self.offsets.clear()
