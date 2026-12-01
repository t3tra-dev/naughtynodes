"""Rational-language atoms, owned exclusively by the algebraic stage."""

from dataclasses import dataclass
from functools import cache

from naughtynodes.algebraic.repr import STAGE, Expression, expression_type
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Attributes, OpSchema
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.semantics.acceptance import acceptor_schema

EMPTY = DefinitionKey("naughtynodes.algebraic", "empty")
EPSILON = DefinitionKey("naughtynodes.algebraic", "epsilon")
SYMBOL = DefinitionKey("naughtynodes.algebraic", "symbol")
UNION = DefinitionKey("naughtynodes.algebraic", "union")
CONCAT = DefinitionKey("naughtynodes.algebraic", "concat")
STAR = DefinitionKey("naughtynodes.algebraic", "star")


@dataclass(frozen=True, slots=True)
class _SymbolIndex:
    size: int

    def __call__(self, attributes: Attributes, evaluation: Evaluation) -> None:
        index = attributes[0][1]
        evaluation.consume(operations=1 + ((index.bit_length() + 31) // 32 if isinstance(index, int) else 0))
        if not isinstance(index, int) or not 0 <= index < self.size:
            raise ContractError("Symbol index is outside the expression's input domain.")


@cache
def _symbol_index(size: int) -> _SymbolIndex:
    # Share the executable constraint without retaining contexts or domain values.
    return _SymbolIndex(size)


@dataclass(frozen=True, slots=True)
class LanguageOps:
    empty: OpSchema[Expression]
    epsilon: OpSchema[Expression]
    symbol: OpSchema[Expression]
    union: OpSchema[Expression]
    concat: OpSchema[Expression]
    star: OpSchema[Expression]

    @property
    def schemas(self) -> tuple[OpSchema[Expression], ...]:
        return self.empty, self.epsilon, self.symbol, self.union, self.concat, self.star


def language_ops(input_domain: Type[object]) -> LanguageOps:
    size = input_domain.context.domain_size(input_domain)
    if size is None:
        raise ContractError("Finite language operations require a finite symbol domain.")
    result = expression_type(acceptor_schema(input_domain))
    return LanguageOps(
        OpSchema(EMPTY, (), result, stage=STAGE),
        OpSchema(EPSILON, (), result, stage=STAGE),
        OpSchema(SYMBOL, (), result, stage=STAGE, attributes=(("index", int),), constraint=_symbol_index(size)),
        OpSchema(UNION, (result, result), result, stage=STAGE),
        OpSchema(CONCAT, (result, result), result, stage=STAGE),
        OpSchema(STAR, (result,), result, stage=STAGE),
    )
