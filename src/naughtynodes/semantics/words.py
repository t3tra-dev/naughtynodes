"""Words observation and configuration contracts, independent of IR stages."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import cast

from naughtynodes.algebra.output_monoids import Word, symbols_of, word_type
from naughtynodes.algebra.symbol_spaces import ScalarEncoding, intrinsic_encoding
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation, ResultContract, equal_values
from naughtynodes.semantics.config import config_type, selection_key
from naughtynodes.transition import MachineSchema, Selection

WORD_FUNCTION = DefinitionKey("naughtynodes.observation", "partial-word-function")
INDEX_WORD_INPUT = DefinitionKey("naughtynodes.inputs", "index-word")
SYMBOL_WORD_INPUT = DefinitionKey("naughtynodes.inputs", "symbol-word")
PIPELINE_CONFIG = DefinitionKey("naughtynodes", "word-pipeline-config")
PIPELINE_FINAL = DefinitionKey("naughtynodes", "word-pipeline-final")


def index_word(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    """Validate encoded finite symbols or intrinsic integer values; never infer from python_type."""
    alphabet = symbols_of(domain)
    if type(value) is not tuple:
        raise ContractError("A word result must be an immutable tuple.")
    encoding = intrinsic_encoding(alphabet)
    if encoding is None:
        raise MissingImplementation("Word results require an explicit scalar representation validator.")
    for symbol in cast(tuple[object, ...], value):
        evaluation.consume(operations=1)
        if not encoding.contains(symbol):
            raise ContractError("Word result contains an output symbol outside its declared domain.")


def _partial_index_word(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    symbols_of(domain)
    if value is not None:
        index_word(domain, value, evaluation)


def _symbol_word(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    alphabet = symbols_of(domain)
    if value is None:
        return
    if type(value) is not tuple:
        raise ContractError("A semantic word result must be an immutable tuple.")
    symbols = alphabet.context.domain_values(alphabet)
    if symbols is None:
        index_word(domain, cast(tuple[object, ...], value), evaluation)
        return
    for symbol in cast(tuple[object, ...], value):
        evaluation.consume(operations=1)
        if alphabet.context.domain_index(alphabet, symbol) is None:
            raise ContractError("Word result contains a symbol outside its semantic domain.")


def _equal_symbol_words(domain: Type[object], left: object, right: object, evaluation: Evaluation) -> bool:
    if left is None or right is None:
        evaluation.consume(operations=1)
        return left is right
    alphabet = symbols_of(domain)
    if alphabet.context.domain_values(alphabet) is None:
        return equal_values(left, right, evaluation)
    lhs, rhs = cast(tuple[object, ...], left), cast(tuple[object, ...], right)
    evaluation.consume(operations=1)
    if len(lhs) != len(rhs):
        return False
    for a, b in zip(lhs, rhs, strict=True):
        evaluation.consume(operations=1)
        if alphabet.context.domain_index(alphabet, a) != alphabet.context.domain_index(alphabet, b):
            return False
    return True


INDEX_WORD_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "partial-index-word"), _partial_index_word)
SYMBOL_WORD_RESULT = ResultContract(
    DefinitionKey("naughtynodes.results", "partial-symbol-word"), _symbol_word, equal=_equal_symbol_words
)
TOTAL_WORD_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "index-word"), index_word)


def scalar_word_result(encoding: ScalarEncoding, evaluation: Evaluation) -> ResultContract:
    """Bind an externally defined scalar representation, without inferring it from its semantic type."""
    evaluation.consume(operations=1, bytes=64)

    def validate(domain: Type[object], value: object, request: Evaluation) -> None:
        if symbols_of(domain) != encoding.domain:
            raise ContractError("Word result representation is bound to a different output domain.")
        if value is None:
            return
        if type(value) is not tuple:
            raise ContractError("A word result must be an immutable tuple.")
        for symbol in cast(tuple[object, ...], value):
            request.consume(operations=1)
            if not encoding.contains(symbol):
                raise ContractError("Word result contains an output symbol outside its declared domain.")

    return ResultContract(encoding.format(INDEX_WORD_RESULT.definition), validate)


def scalar_word_input(encoding: ScalarEncoding, evaluation: Evaluation) -> DefinitionKey:
    evaluation.consume(operations=1)
    return encoding.format(INDEX_WORD_INPUT)


class PipelineConfig:
    """The complete tuple of factor configs, without a finite-cardinality promise."""


def pipeline_schema(factors: tuple[MachineSchema, ...]) -> MachineSchema:
    if not factors or any(s.observation != Observation(WORD_FUNCTION, s.input, s.output) for s in factors):
        raise ContractError("Word composition requires partial word observations.")
    for left, right in zip(factors, factors[1:]):
        if symbols_of(left.output) != right.input:
            raise ContractError("Word pipeline has disconnected intermediate domains.")
    first, last = factors[0], factors[-1]
    return MachineSchema(
        first.input.context.intern_type(
            PIPELINE_CONFIG,
            PipelineConfig,
            parameters=tuple(s.config for s in factors),
        ),
        first.input,
        last.output,
        DefinitionKey("naughtynodes", "deterministic-choice"),
        PIPELINE_FINAL,
        output_monoid=last.output_monoid,
        observation=Observation(WORD_FUNCTION, first.input, last.output),
    )


def subsequential_schema(input_domain: Type[object], output_domain: Type[object]) -> MachineSchema:
    return MachineSchema(
        input_domain.context.intern_type(DefinitionKey("naughtynodes", "control-location"), int),
        input_domain,
        word_type(output_domain),
        DefinitionKey("naughtynodes", "deterministic-choice"),
        DefinitionKey("naughtynodes", "subsequential-final-output"),
        output_monoid=word_type(output_domain).definition,
        observation=Observation(WORD_FUNCTION, input_domain, word_type(output_domain)),
    )


def register_output_schema(
    domain: Type[object], fields: tuple[Type[object], ...], selection: Selection, output: Type[object] | None = None
) -> MachineSchema:
    """Config transitions with a partial word observation and no Boolean acceptor payload."""
    output = domain if output is None else output
    return MachineSchema(
        config_type(domain, len(fields), fields),
        domain,
        word_type(output),
        selection_key(selection),
        DefinitionKey("naughtynodes", "register-final-output"),
        output_monoid=word_type(output).definition,
        observation=Observation(WORD_FUNCTION, domain, word_type(output)),
    )


@dataclass(frozen=True, slots=True)
class Emission[S: Hashable]:
    word: Word[S]

    def __post_init__(self) -> None:
        if self.word.encoding != intrinsic_encoding(self.word.domain):
            raise ContractError("Table emissions require the canonical symbol interpretation.")
