"""Byte-consumption and marker facts using the common DAG analysis driver."""

from dataclasses import dataclass

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.expressions import ExpressionNode, fold_region
from naughtynodes.foundation.graphs import fold_dag
from naughtynodes.foundation.ir import Attributes, Snapshot, attribute
from naughtynodes.properties import Analysis

from .ir import FULL, IR, STAGE, Body, Expr, Nodes, key


@dataclass(frozen=True, slots=True)
class Facts:
    """Conservative byte-language facts; width/nullable erase marker symbols.

    may_match and first/last are upper approximations for Boolean expressions.
    Marker bounds cover every accepted path. occurrences counts the expression
    tree, whereas the analysis itself visits each shared DAG node only once.
    """

    may_match: bool
    nullable: bool
    first: int
    last: int
    minimum: int | None
    maximum: int | None
    marker_minimum: int | None
    marker_maximum: int | None
    occurrences: int = 1
    literal_bytes: int = 0


def transfer(name: str, attributes: Attributes, facts: tuple[Facts, ...], evaluation: Evaluation) -> Facts:
    evaluation.consume(operations=1 + len(facts))
    operation = name.split(".", 1)[1]
    occurrences = 1 + sum(f.occurrences for f in facts)
    literal_bytes = sum(f.literal_bytes for f in facts)

    def result(
        may: bool,
        nullable: bool,
        first: int,
        last: int,
        minimum: int | None,
        maximum: int | None,
        markers_min: int | None = 0,
        markers_max: int | None = 0,
    ) -> Facts:
        return Facts(may, nullable, first, last, minimum, maximum, markers_min, markers_max, occurrences, literal_bytes)

    def empty() -> Facts:
        return result(False, False, 0, 0, None, None, None, None)

    if operation == "never":
        return empty()
    if operation in ("epsilon", "tag", "boundary"):
        markers = int(operation == "boundary")
        return result(True, True, 0, 0, 0, 0, markers, markers)
    if operation == "charset":
        bits = attribute(attributes, 0, int)
        return result(True, False, bits, bits, 1, 1)
    if operation == "literal":
        value = attribute(attributes, 0, bytes)
        literal_bytes = len(value)
        return result(True, False, 1 << value[0], 1 << value[-1], len(value), len(value))
    if operation == "lift":
        f = facts[0]
        return result(
            f.may_match, f.nullable, f.first, f.last, f.minimum, f.maximum, f.marker_minimum, f.marker_maximum
        )
    if operation == "concat":
        if not all(f.may_match for f in facts):
            return empty()
        first = last = 0
        for f in facts:
            first |= f.first
            if not f.nullable:
                break
        for f in reversed(facts):
            last |= f.last
            if not f.nullable:
                break
        return result(
            True,
            all(f.nullable for f in facts),
            first,
            last,
            sum(f.minimum or 0 for f in facts),
            None if any(f.maximum is None for f in facts) else sum(f.maximum or 0 for f in facts),
            sum(f.marker_minimum or 0 for f in facts),
            None if any(f.marker_maximum is None for f in facts) else sum(f.marker_maximum or 0 for f in facts),
        )
    if operation == "alternate":
        matching = tuple(f for f in facts if f.may_match)
        if not matching:
            return empty()
        first = last = 0
        for f in matching:
            first |= f.first
            last |= f.last
        return result(
            True,
            any(f.nullable for f in matching),
            first,
            last,
            min(f.minimum or 0 for f in matching),
            None if any(f.maximum is None for f in matching) else max(f.maximum or 0 for f in matching),
            min(f.marker_minimum or 0 for f in matching),
            None if any(f.marker_maximum is None for f in matching) else max(f.marker_maximum or 0 for f in matching),
        )
    if operation == "repeat":
        minimum, maximum = attribute(attributes, 0, int), attribute(attributes, 1, int)
        f = facts[0]
        if maximum == 0 or not f.may_match:
            return result(True, True, 0, 0, 0, 0) if minimum == 0 else empty()
        width = 0 if f.maximum == 0 else None if maximum == -1 or f.maximum is None else maximum * f.maximum
        markers = (
            0
            if f.marker_maximum == 0
            else None
            if maximum == -1 or f.marker_maximum is None
            else maximum * f.marker_maximum
        )
        return result(
            True,
            minimum == 0 or f.nullable,
            f.first,
            f.last,
            minimum * (f.minimum or 0),
            width,
            minimum * (f.marker_minimum or 0),
            markers,
        )
    if operation in ("universal", "complement"):
        return result(True, operation == "universal" or not facts[0].nullable, FULL, FULL, 0, None)
    if operation == "difference":
        f, other = facts
        return result(f.may_match, f.nullable and not other.nullable, f.first, f.last, f.minimum, f.maximum)
    if operation == "intersect":
        if not all(f.may_match for f in facts):
            return empty()
        first = last = FULL
        for f in facts:
            first &= f.first
            last &= f.last
        minimum = max(f.minimum or 0 for f in facts)
        finite = tuple(f.maximum for f in facts if f.maximum is not None)
        maximum = min(finite) if finite else None
        nullable = all(f.nullable for f in facts)
        if (maximum is not None and minimum > maximum) or (not first and not nullable):
            return empty()
        return result(True, nullable, first, last, minimum, maximum)
    raise ContractError(f"No facts declared for {name}.")


def analyze(source: IR, evaluation: Evaluation) -> Facts:
    body = evaluation.snapshot(source).body

    def compute(node: ExpressionNode, operands: tuple[Facts, ...], request: Evaluation) -> Facts:
        assert node.schema is not None
        return transfer(node.schema.definition.name, node.attributes, operands, request)

    return fold_region(body.region, (body.root,), compute, evaluation).roots[0]


def analyze_value(nodes: Nodes, root: Expr) -> Facts:
    def operands(value: Expr, _request: Evaluation) -> tuple[Expr, ...]:
        definition = nodes.lookup(value)
        assert definition is not None
        return definition[1]

    def compute(value: Expr, facts: tuple[Facts, ...], request: Evaluation) -> Facts:
        definition = nodes.lookup(value)
        assert definition is not None
        return transfer(definition[0].definition.name, definition[2], facts, request)

    return fold_dag((root,), operands, compute, nodes.evaluation).roots[0]


def _compute(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> Facts:
    if not isinstance(snapshot.body, Body):
        raise ContractError("REIR facts require an expression body.")
    body = snapshot.body
    return analyze(IR.from_region(body.region, body.root, evaluation), evaluation)


PROPERTIES = Analysis(key("properties"), STAGE, _compute)


def require_boundary(facts: Facts) -> None:
    if not facts.may_match or (facts.marker_minimum, facts.marker_maximum) != (1, 1):
        raise ContractError("Marked source requires exactly one Boundary on every accepted path.")
