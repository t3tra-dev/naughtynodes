"""User-side Python/ECMAScript source rendering; capture effects are occurrence-local."""

from __future__ import annotations

from dataclasses import dataclass

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.expressions import ExpressionNode, fold_region
from naughtynodes.foundation.ir import attribute

from .analysis import analyze, require_boundary
from .ir import IR, kind


@dataclass(frozen=True, slots=True)
class Capture:
    rank: int | None


@dataclass(frozen=True, slots=True)
class Fragment:
    parts: tuple[str | Capture | Fragment, ...]
    length: int


@dataclass(frozen=True, slots=True)
class Source:
    pattern: str
    capture_ranks: tuple[int, ...]
    boundary_groups: tuple[int, ...]


def charset_source(bits: int) -> str:
    symbols = tuple(i for i in range(256) if bits & (1 << i))
    if len(symbols) == 1:
        return f"\\x{symbols[0]:02x}"
    parts: list[str] = []
    start = end = symbols[0]
    for symbol in (*symbols[1:], -1):
        if symbol == end + 1:
            end = symbol
            continue
        ranged = f"\\x{start:02x}-\\x{end:02x}"
        literal = "".join(f"\\x{value:02x}" for value in range(start, end + 1))
        parts.append(min((literal, ranged), key=len))
        start = end = symbol
    return "[" + "".join(parts) + "]"


def emit(source: IR, evaluation: Evaluation, *, max_source_bytes: int | None = 5_000_000) -> Source:
    if max_source_bytes is not None and (type(max_source_bytes) is not int or max_source_bytes < 0):
        raise ContractError("Source byte limit must be nonnegative.")
    body = evaluation.snapshot(source).body
    if kind(body.root) == "marked":
        require_boundary(analyze(source, evaluation))

    def fragment(*parts: str | Capture | Fragment) -> Fragment:
        length = sum(
            len(part) if isinstance(part, str) else 2 if isinstance(part, Capture) else part.length for part in parts
        )
        evaluation.consume(operations=1 + len(parts), bytes=24 + 8 * len(parts))
        if max_source_bytes is not None and length > max_source_bytes:
            raise ResourceLimit("Regex source expansion exceeds its byte limit.")
        return Fragment(parts, length)

    def lower(node: ExpressionNode, parts: tuple[Fragment, ...], request: Evaluation) -> Fragment:
        assert node.schema is not None
        operation = node.schema.definition.name.split(".", 1)[1]
        if operation == "never":
            return fragment("(?!)")
        if operation == "epsilon":
            return fragment("")
        if operation == "lift":
            return parts[0]
        if operation == "charset":
            request.consume(operations=256, bytes=1024)
            return fragment(charset_source(attribute(node.attributes, 0, int)))
        if operation == "literal":
            value = attribute(node.attributes, 0, bytes)
            if max_source_bytes is not None and 4 * len(value) > max_source_bytes:
                raise ResourceLimit("Regex source expansion exceeds its byte limit.")
            request.consume(operations=len(value), bytes=4 * len(value))
            return fragment("".join(f"\\x{byte:02x}" for byte in value))
        if operation == "boundary":
            return fragment(Capture(None))
        if operation == "tag":
            return fragment(Capture(attribute(node.attributes, 0, int)))
        if operation == "concat":
            return fragment(*parts)
        if operation == "alternate":
            interleaved: list[str | Capture | Fragment] = ["(?:"]
            for index, part in enumerate(parts):
                if index:
                    interleaved.append("|")
                interleaved.append(part)
            return fragment(*interleaved, ")")
        if operation == "repeat":
            minimum, maximum = attribute(node.attributes, 0, int), attribute(node.attributes, 1, int)
            quantifier = {(0, -1): "*", (1, -1): "+", (0, 1): "?"}.get((minimum, maximum))
            if quantifier is None:
                quantifier = (
                    f"{{{minimum}}}" if minimum == maximum else f"{{{minimum},{'' if maximum == -1 else maximum}}}"
                )
            return fragment("(?:", parts[0], ")", quantifier)
        raise MissingImplementation("Boolean operations require explicit automaton lowering before source emission.")

    plan = fold_region(body.region, (body.root,), lower, evaluation).roots[0]
    evaluation.ensure_available(operations=plan.length, bytes=plan.length)
    chunks: list[str] = []
    ranks: list[int] = []
    boundaries: list[int] = []
    groups = 0
    pending: list[str | Capture | Fragment] = [plan]
    while pending:
        evaluation.consume(operations=1)
        part = pending.pop()
        if isinstance(part, str):
            evaluation.consume(bytes=len(part) + 8)
            chunks.append(part)
        elif isinstance(part, Capture):
            evaluation.consume(bytes=24)
            groups += 1
            chunks.append("()")
            if part.rank is None:
                boundaries.append(groups)
            else:
                ranks.append(part.rank)
        else:
            if part.length == 0:
                continue
            evaluation.consume(bytes=8 * len(part.parts))
            pending.extend(reversed(part.parts))
    evaluation.consume(operations=plan.length, bytes=plan.length)
    return Source("".join(chunks), tuple(ranks), tuple(boundaries))
