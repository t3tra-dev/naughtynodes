"""External operation rules normalize to known language atoms before machine lowering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from naughtynodes.algebraic.operations import CONCAT, EMPTY, EPSILON, STAR, SYMBOL, UNION, LanguageOps, language_ops
from naughtynodes.algebraic.repr import STAGE, AlgebraicBody, Expression
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Attributes, OpSchema, RegionRewriter, Value, legalize_region
from naughtynodes.foundation.registry import DefinitionKey


class LanguageExpansion:
    """Emit declared Algebraic atoms; legalization also visits generated extensions."""

    def __init__(
        self,
        builder: RegionRewriter,
        ops: LanguageOps,
        schemas: dict[DefinitionKey, OpSchema[Expression]],
        evaluation: Evaluation,
    ) -> None:
        self._builder = builder
        self.ops = ops
        self._schemas = schemas
        self._evaluation = evaluation

    def emit(
        self,
        schema: OpSchema[Expression],
        *operands: Value[Expression],
        attributes: Attributes = (),
    ) -> Value[Expression]:
        if self._schemas.get(schema.definition) != schema:
            raise ContractError("A language lowering rule must emit declared algebraic atoms.")
        self._evaluation.consume(operations=1)
        return self._builder.op(schema, *operands, attributes=attributes)


@dataclass(frozen=True, slots=True)
class LanguageRule:
    schema: OpSchema[Expression]
    expand: Callable[[LanguageExpansion, tuple[Value[Expression], ...], Attributes], Value[Expression]]


class LanguageLowerings:
    def __init__(self) -> None:
        self._rules: dict[DefinitionKey, LanguageRule] = {}

    def register(self, rule: LanguageRule) -> None:
        schema = rule.schema
        if schema.definition in (EMPTY, EPSILON, SYMBOL, UNION, CONCAT, STAR):
            raise ContractError("Built-in language operation semantics cannot be replaced by an extension rule.")
        if schema.result.python_type is not Expression:
            raise ContractError("Language rules must return an expression type.")
        if schema.stage != STAGE or not schema.pure or any(type_ != schema.result for type_ in schema.types):
            raise ContractError("Language rules require pure algebraic expression operands and results.")
        if schema.definition in self._rules:
            raise ContractError("A language lowering rule is already registered for this definition.")
        self._rules[schema.definition] = rule

    def copy(self) -> LanguageLowerings:
        result = LanguageLowerings()
        result._rules.update(self._rules)
        return result

    def normalize(self, body: AlgebraicBody, evaluation: Evaluation) -> AlgebraicBody:
        ops = language_ops(body.schema.input)
        supported = {op.definition: op for op in ops.schemas}
        schemas = supported | {key: rule.schema for key, rule in self._rules.items()}
        if any(not schema.pure for schema in body.region.schemas):
            raise MissingImplementation("Language lowering cannot discard or interpret impure operations.")

        def expand(
            rewriter: RegionRewriter,
            schema: OpSchema[object],
            operands: tuple[Value[object], ...],
            attributes: Attributes,
            request: Evaluation,
        ) -> Value[object]:
            rule = self._rules.get(schema.definition)
            if rule is None or rule.schema != schema or schema.result != ops.empty.result:
                raise MissingImplementation(f"Unsupported algebraic operation schema: {schema.definition}.")
            expansion = LanguageExpansion(rewriter, ops, schemas, request)
            return rule.expand(expansion, cast(tuple[Value[Expression], ...], operands), attributes)

        region, roots = legalize_region(
            body.region,
            (body.root,),
            evaluation,
            legal=lambda schema: schema == supported.get(schema.definition),
            expand=expand,
        )
        return AlgebraicBody(region, cast(Value[Expression], roots[0]), body.schema)
