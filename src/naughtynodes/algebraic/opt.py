"""Small language identities, applied transactionally within AlgebraicIR."""

from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD
from naughtynodes.algebraic.analysis import SYNTAX, ClosedExpression
from naughtynodes.algebraic.operations import CONCAT, EMPTY, EPSILON, STAR, UNION, language_ops
from naughtynodes.algebraic.repr import STAGE, AlgebraicBody, AlgebraicIR, validate_snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, OptimizationContract
from naughtynodes.foundation.ir import RegionRewriter, Snapshot, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.properties import Checkers, Passes, Transformation
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema

SIMPLIFY = OptimizationContract(
    DefinitionKey("naughtynodes.algebraic", "simplify"),
    (STAGE,),
    STAGE,
    preserves=frozenset({ClosedExpression.definition}),
    effects=frozenset({SYNTAX}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
)


def _simplify(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
    BOOLEAN.require(IDEMPOTENT_ADD)
    body = snapshot.body
    ops = language_ops(body.schema.input)
    supported = {op.definition: op for op in ops.schemas}
    declared = {op.definition: op for op in body.region.schemas}
    chosen: dict[int, Value[object]] = {i: body.region.value(i) for i in body.region.arguments}
    kinds: dict[Value[object], DefinitionKey] = {}
    with RegionRewriter(body.region, evaluation) as rw:
        for op in body.region.operations:
            evaluation.consume(operations=1)
            value = body.region.value(op.result)
            operands = [chosen[i] for i in op.operands]
            replacement = value
            if declared[op.definition] == supported.get(op.definition):
                kinds[value] = op.definition
                tags = [kinds.get(operand) for operand in operands]
                if op.definition == UNION:
                    left, right = operands
                    if tags[0] == EMPTY or left == right:
                        replacement = right
                    elif tags[1] == EMPTY:
                        replacement = left
                elif op.definition == CONCAT:
                    left, right = operands
                    if EMPTY in tags:
                        replacement = left if tags[0] == EMPTY else right
                    elif tags[0] == EPSILON:
                        replacement = right
                    elif tags[1] == EPSILON:
                        replacement = left
                elif op.definition == STAR:
                    if tags[0] in (EPSILON, STAR):
                        replacement = operands[0]
                    elif tags[0] == EMPTY:
                        evaluation.consume(operations=1)
                        replacement = rw.op(ops.epsilon)
                        kinds[replacement] = EPSILON
            chosen[op.result] = replacement
            rw.replace(value, replacement)
        region, root = rw.commit(body.root)
    return evaluation.snapshot(AlgebraicIR.from_region(region, root, body.schema))


_passes = Passes[AlgebraicBody]()
_passes.register(Transformation(SIMPLIFY, _simplify), trusted=True)


def simplify(source: AlgebraicIR, *, checkers: Checkers | None = None) -> AlgebraicIR:
    if source.schema != acceptor_schema(source.schema.input):
        raise ContractError("Language identities require finite Boolean acceptor semantics.")
    reference = _passes.plan(
        source,
        SIMPLIFY.definition,
        lambda value: validate_snapshot(value, source.context, source.schema),
        checkers=checkers,
    )
    return AlgebraicIR(reference, source.schema)
