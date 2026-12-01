"""Read existing bpe2regex expression objects without depending on its package.

This boundary checks the legacy node shapes explicitly. Shared nodes are visited
by identity, avoiding recursive dataclass hashing on large expression DAGs.
"""

from typing import cast

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.graphs import fold_dag

from .ir import IR, Builder, Expr


def field(value: object, name: str) -> object:
    try:
        return getattr(value, name)
    except AttributeError as error:
        raise ContractError(f"Legacy {type(value).__name__} has no {name} field.") from error


def integer(value: object, name: str) -> int:
    result = field(value, name)
    if type(result) is not int:
        raise ContractError(f"Legacy {name} must be an integer.")
    return result


def raw_bytes(value: object, name: str) -> bytes:
    result = field(value, name)
    if type(result) is not bytes:
        raise ContractError(f"Legacy {name} must be bytes.")
    return result


def items(value: object) -> tuple[object, ...]:
    if not isinstance(value, (tuple, list)):
        raise ContractError("Expected a legacy sequence.")
    return tuple(cast(tuple[object, ...] | list[object], value))


def import_expression(root: object, context: Context, evaluation: Evaluation) -> IR:
    builder = Builder(context, evaluation)
    objects = {id(root): root}

    def operands(identity: int, request: Evaluation) -> tuple[int, ...]:
        values = items(field(objects[identity], "operands"))
        request.consume(operations=len(values), bytes=16 * len(values))
        objects.update((id(value), value) for value in values)
        return tuple(id(value) for value in values)

    def convert(identity: int, parts: tuple[Expr, ...], _e: Evaluation) -> Expr:
        node = objects[identity]
        name = type(node).__name__
        match name:
            case "Never":
                return builder.never()
            case "Epsilon":
                return builder.epsilon()
            case "CharSet":
                return builder.charset(integer(node, "bits"))
            case "Literal":
                return builder.literal(raw_bytes(node, "value"))
            case "Boundary":
                return builder.boundary()
            case "Tag":
                return builder.tag(integer(node, "value"))
            case "Concat":
                return builder.concat(*parts)
            case "Alternate":
                return builder.alternate(*parts)
            case "TaggedConcat":
                return builder.concat(*(builder.lift(part, "tagged") for part in parts))
            case "TaggedAlternate":
                return builder.alternate(*(builder.lift(part, "tagged") for part in parts))
            case "Repeat":
                maximum = field(node, "max")
                if maximum is not None and type(maximum) is not int:
                    raise ContractError("Legacy repetition maximum must be an integer or None.")
                return builder.repeat(parts[0], integer(node, "min"), maximum)
            case "Universal":
                return builder.raw("pure.universal")
            case "Complement":
                return builder.complement(parts[0])
            case "Difference":
                return builder.difference(*parts)
            case "Intersect":
                return builder.intersect(*parts)
            case _:
                raise ContractError(f"Unsupported legacy REIR operation {name}.")

    result = fold_dag((id(root),), operands, convert, evaluation)
    return builder.finish(result.roots[0])
