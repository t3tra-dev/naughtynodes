"""REIR laws registered with the shared pattern driver; no private rewrite loop."""

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.ir import Attributes, RegionRewriter, attribute
from naughtynodes.foundation.rewriting import Match, Patterns, RewritePattern, rewrite_region

from .ir import IR, Expr, Nodes, key, kind, schemas


def describe(nodes: Nodes, value: Expr) -> tuple[str, tuple[Expr, ...], Attributes]:
    definition = nodes.lookup(value)
    if definition is None:
        raise ContractError("REIR normalization requires closed expressions.")
    schema, parts, attributes = definition
    while schema.definition.name.endswith(".lift"):
        definition = nodes.lookup(parts[0])
        assert definition is not None
        schema, parts, attributes = definition
    return schema.definition.name.split(".", 1)[1], parts, attributes


def construct(nodes: Nodes, name: str, parts: tuple[Expr, ...], attributes: Attributes) -> Expr:
    semantic, operation = name.split(".", 1)
    if any(kind(part) != semantic for part in parts):
        raise ContractError("REIR operation and operand semantics differ.")
    e = nodes.evaluation
    e.consume(operations=1 + len(parts), bytes=16 * len(parts))
    if operation in ("concat", "alternate", "intersect"):
        flattened: list[Expr] = []
        for part in parts:
            child, operands, _ = describe(nodes, part)
            if child == operation:
                e.consume(operations=len(operands), bytes=16 * len(operands))
                flattened.extend(nodes.lift(value, semantic) for value in operands)
            else:
                flattened.append(part)
        if operation == "concat":
            selected: list[Expr] = []
            literal = bytearray()

            def flush() -> None:
                if literal:
                    selected.append(nodes.lift(nodes.literal(bytes(literal)), semantic))
                    literal.clear()

            for part in flattened:
                child, _, attrs = describe(nodes, part)
                if child == "never":
                    return nodes.never(semantic)
                if child == "epsilon":
                    continue
                if child == "literal":
                    value = attribute(attrs, 0, bytes)
                    e.consume(operations=len(value), bytes=len(value))
                    literal.extend(value)
                else:
                    flush()
                    selected.append(part)
            flush()
            if not selected:
                return nodes.epsilon(semantic)
        else:
            selected = []
            bits = 0
            for part in flattened:
                child, _, attrs = describe(nodes, part)
                if operation == "alternate" and child == "never":
                    continue
                if operation == "intersect":
                    if child == "never":
                        return nodes.never()
                    if child == "universal":
                        continue
                if semantic == "pure" and operation == "alternate" and child == "charset":
                    bits |= attribute(attrs, 0, int)
                elif (
                    semantic == "pure"
                    and operation == "alternate"
                    and child == "literal"
                    and len(attribute(attrs, 0, bytes)) == 1
                ):
                    bits |= 1 << attribute(attrs, 0, bytes)[0]
                else:
                    selected.append(part)
            if bits:
                selected.append(nodes.charset(bits))
            if semantic != "tagged":
                e.consume(operations=len(selected) * max(1, len(selected).bit_length()))
                selected = sorted(set(selected), key=lambda value: value.index)
            if operation == "intersect":
                members = set(selected)
                for part in selected:
                    child, operands, _ = describe(nodes, part)
                    if child == "complement" and operands[0] in members:
                        return nodes.never()
            if not selected:
                return nodes.raw("pure.universal") if operation == "intersect" else nodes.never(semantic)
        return selected[0] if len(selected) == 1 else nodes.raw(name, *selected)
    if operation == "repeat":
        minimum, maximum = attribute(attributes, 0, int), attribute(attributes, 1, int)
        child, operands, attrs = describe(nodes, parts[0])
        if maximum == 0 or child == "epsilon" or (child == "never" and minimum == 0):
            return nodes.epsilon(semantic)
        if child == "never":
            return nodes.never(semantic)
        if minimum == maximum == 1:
            return parts[0]
        if child == "repeat" and (minimum, maximum) == (0, -1) and tuple(value for _, value in attrs) == (0, -1):
            return nodes.lift(parts[0], semantic)
    if operation == "complement":
        child, operands, _ = describe(nodes, parts[0])
        if child == "complement":
            return operands[0]
        if child == "never":
            return nodes.raw("pure.universal")
        if child == "universal":
            return nodes.never()
    if operation == "difference":
        left, _, _ = describe(nodes, parts[0])
        right, _, _ = describe(nodes, parts[1])
        if parts[0] == parts[1] or left == "never" or right == "universal":
            return nodes.never()
        if right == "never":
            return parts[0]
    return nodes.raw(name, *parts, attributes=attributes)


def _needed(match: Match, evaluation: Evaluation) -> bool:
    semantic, operation = match.schema.definition.name.split(".", 1)
    shapes: list[tuple[str, tuple[Expr, ...], Attributes]] = []
    for operand in match.operands:
        definition = match.lookup(operand)
        assert definition is not None
        schema, parts, attrs = definition
        while schema.definition.name.endswith(".lift"):
            definition = match.lookup(parts[0])
            assert definition is not None
            schema, parts, attrs = definition
        shapes.append((schema.definition.name.split(".", 1)[1], parts, attrs))
    evaluation.consume(operations=1 + len(shapes))
    names = [shape[0] for shape in shapes]
    if operation == "concat":
        return any(name in ("concat", "never", "epsilon") for name in names) or any(
            a == b == "literal" for a, b in zip(names, names[1:])
        )
    if operation in ("alternate", "intersect"):
        if operation in names or "never" in names or (operation == "intersect" and "universal" in names):
            return True
        if semantic != "tagged" and tuple(sorted(set(match.operands), key=lambda value: value.index)) != match.operands:
            return True
        if semantic == "pure" and operation == "alternate":
            byte_atoms = sum(
                name == "charset" or (name == "literal" and len(attribute(attrs, 0, bytes)) == 1)
                for name, _, attrs in shapes
            )
            return byte_atoms > 1 or any(
                name == "literal" and len(attribute(attrs, 0, bytes)) == 1 for name, _, attrs in shapes
            )
        if operation == "intersect":
            return any(name == "complement" and operands[0] in match.operands for name, operands, _ in shapes)
    if operation == "repeat":
        bounds = tuple(value for _, value in match.attributes)
        return (
            names[0] in ("never", "epsilon")
            or bounds in ((0, 0), (1, 1))
            or (names[0] == "repeat" and bounds == (0, -1) and tuple(value for _, value in shapes[0][2]) == bounds)
        )
    if operation == "complement":
        return names[0] in ("complement", "never", "universal")
    if operation == "difference":
        return match.operands[0] == match.operands[1] or names[0] == "never" or names[1] in ("never", "universal")
    return False


def _rewrite(rewriter: RegionRewriter, match: Match, evaluation: Evaluation) -> Expr:
    nodes = Nodes(
        rewriter.source.context,
        evaluation,
        lambda schema, operands, attrs: rewriter.op(schema, *operands, attributes=attrs),
        rewriter.definition,
    )
    return construct(nodes, match.schema.definition.name, match.operands, match.attributes)


def patterns(context: Context) -> Patterns:
    result = Patterns()
    for name, schema in schemas(context).items():
        if name.split(".", 1)[1] in ("concat", "alternate", "repeat", "complement", "intersect", "difference"):
            result.register(RewritePattern(key("normalize/" + name), schema, _needed, _rewrite))
    return result


def canonicalize(
    source: IR, evaluation: Evaluation, *, max_rewrites: int = 10_000, registered: Patterns | None = None
) -> IR:
    body = evaluation.snapshot(source).body
    result = rewrite_region(
        body.region, (body.root,), registered or patterns(source.context), evaluation, max_rewrites=max_rewrites
    )
    result.require_convergence()
    return IR.from_region(result.region, result.roots[0], evaluation)
