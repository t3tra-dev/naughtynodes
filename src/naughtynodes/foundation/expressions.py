"""Shared traversal for expression analysis and conversion across types/stages."""

from collections.abc import Callable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError, ExpressionOrigin
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.graphs import DAGResult, fold_dag
from naughtynodes.foundation.ir import Attributes, OpSchema, Region, RegionBuilder, Stage, Value


@dataclass(frozen=True, slots=True)
class ExpressionNode:
    value: Value[object]
    schema: OpSchema[object] | None
    operands: tuple[Value[object], ...]
    attributes: Attributes = ()
    origin: ExpressionOrigin | None = None


class ExpressionGraph:
    """A request-local index; it does not retain facts across snapshots."""

    def __init__(self, region: Region, evaluation: Evaluation) -> None:
        region.observe(evaluation)
        evaluation.consume(operations=len(region.operations) + len(region.schemas), bytes=64 * len(region.operations))
        self.region = region
        self._schemas = {schema.definition: schema for schema in region.schemas}
        self._definitions = {op.result: op for op in region.operations}

    def node(self, value: Value[object], evaluation: Evaluation) -> ExpressionNode:
        self.region.require_value(value)
        evaluation.consume(operations=1)
        op = self._definitions.get(value.index)
        if op is None:
            return ExpressionNode(value, None, ())
        evaluation.consume(operations=len(op.operands), bytes=64 + 32 * len(op.operands))
        return ExpressionNode(
            value,
            self._schemas[op.definition],
            tuple(self.region.value(i) for i in op.operands),
            op.attributes,
            op.origin,
        )

    def fold[V](
        self,
        roots: tuple[Value[object], ...],
        transfer: Callable[[ExpressionNode, tuple[V, ...], Evaluation], V],
        evaluation: Evaluation,
    ) -> DAGResult[int, V]:
        for root in roots:
            self.region.require_value(root)

        def operands(index: int, _request: Evaluation) -> tuple[int, ...]:
            op = self._definitions.get(index)
            return () if op is None else op.operands

        return fold_dag(
            tuple(root.index for root in roots),
            operands,
            lambda index, inputs, request: transfer(self.node(self.region.value(index), request), inputs, request),
            evaluation,
        )


def fold_region[V](
    source: Region,
    roots: tuple[Value[object], ...],
    transfer: Callable[[ExpressionNode, tuple[V, ...], Evaluation], V],
    evaluation: Evaluation,
) -> DAGResult[int, V]:
    return ExpressionGraph(source, evaluation).fold(roots, transfer, evaluation)


def convert_region(
    source: Region,
    roots: tuple[Value[object], ...],
    target: Stage,
    lower: Callable[[ExpressionNode, tuple[Value[object], ...], RegionBuilder, Evaluation], Value[object]],
    evaluation: Evaluation,
) -> tuple[Region, tuple[Value[object], ...]]:
    """Convert live values once, atomically, preserving sharing and operand order.

    Unlike rewriting, conversion may change value types and the stage. The host
    owns input/output semantic correspondence; this function issues no Evidence.
    Arguments also reach the callback, with schema=None. A converter must emit
    or bind every returned value in this transaction's destination builder.
    """
    builder = RegionBuilder(source.context, target, evaluation=evaluation)
    try:

        def transfer(node: ExpressionNode, inputs: tuple[Value[object], ...], request: Evaluation) -> Value[object]:
            value = lower(node, inputs, builder, request)
            if type(value) is not Value:
                raise ContractError("Expression conversion must return a destination Value.")
            builder.require_value(value)
            return value

        result = fold_region(source, roots, transfer, evaluation)
        return builder.finish(), result.roots
    finally:
        builder.close()
