"""Affix discovery as registered patterns; actual output cost decides adoption."""

from collections.abc import Callable

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.ir import RegionRewriter, attribute
from naughtynodes.foundation.rewriting import Match, Patterns, RewritePattern, rewrite_region
from naughtynodes.foundation.search import Objective, select

from .automata import deflated_source
from .ir import IR, Definition, Expr, Nodes, key, kind, schemas
from .source import Source, emit

type Affix = tuple[bool, bytes | Expr, tuple[tuple[Expr, ...], ...]]


def _discover(match: Match, evaluation: Evaluation) -> Affix | None:
    rows: list[tuple[Expr, ...]] = []
    for branch in match.operands:
        definition = match.lookup(branch)
        assert definition is not None
        schema, parts, _ = definition
        rows.append(parts if schema.definition.name.endswith(".concat") else (branch,))
    evaluation.consume(operations=sum(map(len, rows)), bytes=16 * sum(map(len, rows)))

    def literal(value: Expr) -> bytes | None:
        definition = match.lookup(value)
        assert definition is not None
        schema, parts, attributes = definition
        if schema.definition.name.endswith(".lift"):
            return literal(parts[0])
        return attribute(attributes, 0, bytes) if schema.definition.name.endswith(".literal") else None

    for suffix in (False, True):
        atoms = tuple(row[-1 if suffix else 0] for row in rows)
        if all(atom == atoms[0] for atom in atoms):
            return suffix, atoms[0], tuple(rows)
        values = tuple(literal(atom) for atom in atoms)
        if any(value is None for value in values):
            continue
        literals = tuple(value[::-1] if suffix else value for value in values if value is not None)
        common = literals[0]
        for value in literals[1:]:
            length = 0
            for left, right in zip(common, value):
                evaluation.consume(operations=1)
                if left != right:
                    break
                length += 1
            common = common[:length]
        if common:
            return suffix, common[::-1] if suffix else common, tuple(rows)
    return None


def _rewrite(rewriter: RegionRewriter, match: Match, evaluation: Evaluation) -> Expr:
    found = _discover(match, evaluation)
    assert found is not None
    suffix, common, rows = found
    nodes = Nodes(
        rewriter.source.context,
        evaluation,
        lambda schema, operands, attrs: rewriter.op(schema, *operands, attributes=attrs),
        rewriter.definition,
    )
    tails: list[Expr] = []
    for row in rows:
        rest = list(row[:-1] if suffix else row[1:])
        if isinstance(common, bytes):
            definition: Definition | None = nodes.lookup(row[-1 if suffix else 0])
            assert definition is not None
            schema, parts, attrs = definition
            if schema.definition.name.endswith(".lift"):
                definition = nodes.lookup(parts[0])
                assert definition is not None
                _, _, attrs = definition
            value = attribute(attrs, 0, bytes)
            tail = nodes.literal(value[: -len(common)] if suffix else value[len(common) :])
            if suffix:
                rest.append(tail)
            else:
                rest.insert(0, tail)
        tails.append(nodes.concat(*rest))
    affix = nodes.literal(common) if isinstance(common, bytes) else common
    choices = nodes.alternate(*tails)
    result = nodes.concat(choices, affix) if suffix else nodes.concat(affix, choices)
    return nodes.lift(result, kind(match.value))


def patterns(context: Context) -> Patterns:
    result = Patterns()
    # Ordered output choice deliberately has no commutative factoring pattern.
    for semantic in ("pure", "marked"):
        schema = schemas(context)[semantic + ".alternate"]
        result.register(
            RewritePattern(
                key("factor/" + semantic), schema, lambda match, e: _discover(match, e) is not None, _rewrite
            )
        )
    return result


def factor(
    source: IR,
    evaluation: Evaluation,
    *,
    max_rewrites: int = 10_000,
    measure: Callable[[Source], tuple[int, ...]] = deflated_source,
    registered: Patterns | None = None,
) -> IR:
    body = evaluation.snapshot(source).body
    result = rewrite_region(
        body.region, (body.root,), registered or patterns(source.context), evaluation, max_rewrites=max_rewrites
    ).require_convergence()
    candidate = IR.from_region(result.region, result.roots[0], evaluation)

    def cost(ir: IR, request: Evaluation) -> tuple[int, ...]:
        source = emit(ir, request)
        request.consume(operations=len(source.pattern), bytes=len(source.pattern))
        return measure(source)

    objective = Objective[IR, tuple[int, ...]](key("source-artifact-cost"), cost, lambda cost: cost)
    return select(source, (candidate,), objective, evaluation).value
