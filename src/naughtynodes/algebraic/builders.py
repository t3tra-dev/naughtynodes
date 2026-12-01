"""Typed construction of finite rational-language expressions."""

from __future__ import annotations

from collections.abc import Hashable
from types import TracebackType
from typing import Self

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE, AlgebraicIR, Expression, expression_type
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError
from naughtynodes.foundation.ir import Attributes, OpSchema, RegionBuilder, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


class LanguageBuilder[S: Hashable]:
    """Six atoms compose into an immutable DAG; lowering is deferred until demand."""

    def __init__(self, *, input_domain: FiniteSymbols[S]) -> None:
        self._input_domain = input_domain
        self._schema = acceptor_schema(input_domain.type)
        self._type = expression_type(self.schema)
        self._ops = language_ops(input_domain.type)
        self._region = RegionBuilder(input_domain.context, STAGE)
        self._open = True
        self._shared: dict[tuple[DefinitionKey, tuple[int, ...], Attributes], Value[Expression]] = {}

    @property
    def input_domain(self) -> FiniteSymbols[S]:
        return self._input_domain

    @property
    def schema(self) -> MachineSchema:
        return self._schema

    @property
    def type(self) -> Type[Expression]:
        return self._type

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The language builder is closed.")

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._open = False
        self._region.close()
        self._shared.clear()

    def _emit(
        self, schema: OpSchema[Expression], *values: Value[Expression], attributes: Attributes = ()
    ) -> Value[Expression]:
        self._require_open()
        for value in values:
            self._region.require_value(value)
        # Only these pure atoms, with integer attributes, are interned here.
        key = schema.definition, tuple(value.index for value in values), attributes
        existing = self._shared.get(key)
        if existing is not None:
            return existing
        value = self._region.emit(schema, *values, attributes=attributes)
        self._shared[key] = value
        return value

    def empty(self) -> Value[Expression]:
        return self._emit(self._ops.empty)

    def epsilon(self) -> Value[Expression]:
        return self._emit(self._ops.epsilon)

    def symbol(self, value: S) -> Value[Expression]:
        self._require_open()
        return self._emit(self._ops.symbol, attributes=(("index", self.input_domain.index(value)),))

    def union(self, left: Value[Expression], right: Value[Expression]) -> Value[Expression]:
        return self._emit(self._ops.union, left, right)

    def concat(self, left: Value[Expression], right: Value[Expression]) -> Value[Expression]:
        return self._emit(self._ops.concat, left, right)

    def star(self, value: Value[Expression]) -> Value[Expression]:
        return self._emit(self._ops.star, value)

    def finish(self, root: Value[Expression]) -> AlgebraicIR:
        self._require_open()
        self._region.require_value(root)
        if root.type != self.type:
            raise ContractError("Root must be an expression over this builder's input domain.")
        region = self._region.finish()
        self._open = False
        self._shared.clear()
        return AlgebraicIR.from_region(region, root, self.schema)
