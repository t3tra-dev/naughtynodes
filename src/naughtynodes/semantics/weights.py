"""Weights observation and configuration contracts, independent of IR stages."""

from __future__ import annotations

from dataclasses import dataclass

from naughtynodes.algebra.output_monoids import Word, symbols_of, word_type
from naughtynodes.algebra.semiring import NATURAL
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation, ResultContract
from naughtynodes.semantics.words import index_word
from naughtynodes.transition import MachineSchema

WEIGHTED_RELATION = DefinitionKey("naughtynodes.observation", "weighted-relation")


WEIGHTED_WORDS = DefinitionKey("naughtynodes.observation", "natural-weighted-words")


@dataclass(frozen=True, slots=True)
class WeightedOutputs:
    domain: Type[object]
    entries: tuple[tuple[tuple[int, ...], int], ...]

    def __post_init__(self) -> None:
        if type(self.entries) is not tuple:
            raise ContractError("Weighted observations must be immutable.")
        previous: tuple[int, ...] | None = None
        for entry in self.entries:
            if type(entry) is not tuple or len(entry) != 2:
                raise ContractError("Invalid weighted output entry.")
            word, weight = entry
            Word(self.domain, word)
            if type(weight) is not int or weight <= 0 or (previous is not None and previous >= word):
                raise ContractError("Weighted outputs need distinct ordered words with positive natural weights.")
            previous = word


def _weighted_result(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if (
        domain.definition != WEIGHTED_WORDS
        or len(domain.parameters) != 1
        or not isinstance(value, WeightedOutputs)
        or value.domain != domain.parameters[0]
    ):
        raise ContractError("Weighted result belongs to a different observation or output domain.")
    previous: tuple[int, ...] | None = None
    for word, weight in value.entries:
        evaluation.consume(operations=1 + max(1, (weight.bit_length() + 31) // 32))
        index_word(word_type(value.domain), word, evaluation)
        if type(weight) is not int or weight <= 0 or (previous is not None and previous >= word):
            raise ContractError("Weighted results require positive weights and distinct ordered output words.")
        previous = word


def _natural_result(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != DefinitionKey("naughtynodes", "natural-weight") or type(value) is not int or value < 0:
        raise ContractError("Natural weight results require a nonnegative integer in their declared domain.")


WEIGHTED_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "natural-weighted-words"), _weighted_result)
NATURAL_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "natural-weight"), _natural_result)


def weighted_observation(domain: Type[object], output: Type[object]) -> Observation:
    result = domain.context.intern_type(WEIGHTED_WORDS, WeightedOutputs, parameters=(output,))
    return Observation(WEIGHTED_WORDS, domain, result, (("semiring", str(NATURAL.definition)),))


def weighted_output_schema(
    domain: Type[object], output: Type[object], *, config: Type[object] | None = None
) -> MachineSchema:
    if domain.context is not output.context:
        raise ContextMismatch("Input and output domains must share a context.")
    context = domain.context
    return MachineSchema(
        config if config is not None else context.intern_type(DefinitionKey("naughtynodes", "control-location"), int),
        domain,
        word_type(output),
        DefinitionKey("naughtynodes", "nondeterministic-choice"),
        DefinitionKey("naughtynodes", "sum-weight-by-final-word"),
        output_monoid=word_type(output).definition,
        aggregation=NATURAL.definition,
        observation=weighted_observation(domain, output),
    )


class WeightedProductConfig:
    """Tuple of factor configs; integer traversal handles name complete configurations."""


def weighted_composition_schema(factors: tuple[MachineSchema, ...]) -> MachineSchema:
    if not factors:
        raise ContractError("Weighted composition needs factor schemas.")
    for schema in factors:
        output = symbols_of(schema.output)
        if schema != weighted_output_schema(schema.input, output, config=schema.config):
            raise ContractError("Weighted factors must preserve natural path sums and word outputs.")
    if any(symbols_of(a.output) != b.input for a, b in zip(factors, factors[1:])):
        raise ContractError("Weighted composition has disconnected intermediate domains.")
    config = factors[0].input.context.intern_type(
        DefinitionKey("naughtynodes", "weighted-product-config"),
        WeightedProductConfig,
        parameters=tuple(s.config for s in factors),
    )
    return weighted_output_schema(factors[0].input, symbols_of(factors[-1].output), config=config)


def natural_weight_schema(domain: Type[object]) -> MachineSchema:
    """Sum path products and final weights in the exact natural-number semiring."""
    context = domain.context
    weight = context.intern_type(DefinitionKey("naughtynodes", "natural-weight"), int)
    return MachineSchema(
        context.intern_type(DefinitionKey("naughtynodes", "control-location"), int),
        domain,
        weight,
        DefinitionKey("naughtynodes", "nondeterministic-choice"),
        DefinitionKey("naughtynodes", "sum-final-weights"),
        aggregation=NATURAL.definition,
        observation=Observation(WEIGHTED_RELATION, domain, weight, (("semiring", str(NATURAL.definition)),)),
    )
