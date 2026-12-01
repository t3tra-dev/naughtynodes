"""Target-local pattern construction and emission; no source-stage operations are reused."""

from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Attributes, OpRecord, OpSchema, RegionBuilder, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation
from naughtynodes.targets.regexp.repr import STAGE, Fragment, MatchMode, RegexIR, fragment_type

NEVER, EMPTY, LITERAL, ALTERNATE, SEQUENCE, REPEAT = (
    DefinitionKey("naughtynodes.regexp", name)
    for name in ("never", "empty", "literal", "alternate", "sequence", "repeat")
)


def _scalar(attributes: Attributes, evaluation: Evaluation) -> None:
    evaluation.consume(operations=1)
    value = attributes[0][1]
    if not isinstance(value, str) or len(value) != 1 or 0xD800 <= ord(value) <= 0xDFFF:
        raise ContractError("RegExp literals require a single Unicode scalar.")


def _schemas(context: Context) -> dict[DefinitionKey, OpSchema[Fragment]]:
    result = fragment_type(context)
    return {
        op.definition: op
        for op in (
            OpSchema(NEVER, (), result, stage=STAGE),
            OpSchema(EMPTY, (), result, stage=STAGE),
            OpSchema(LITERAL, (), result, stage=STAGE, attributes=(("scalar", str),), constraint=_scalar),
            OpSchema(ALTERNATE, (result, result), result, stage=STAGE),
            OpSchema(SEQUENCE, (result, result), result, stage=STAGE),
            OpSchema(REPEAT, (result,), result, stage=STAGE),
        )
    }


class RegexBuilder:
    def __init__(self, context: Context, mode: MatchMode, evaluation: Evaluation) -> None:
        self._region = RegionBuilder(context, STAGE, evaluation=evaluation)
        self._mode: MatchMode = mode
        self._evaluation = evaluation
        self._schemas = _schemas(context)
        self._shared: dict[tuple[DefinitionKey, tuple[int, ...], Attributes], Value[Fragment]] = {}
        self.never = self._emit(NEVER)
        self.empty = self._emit(EMPTY)

    def _emit(self, key: DefinitionKey, *values: Value[Fragment], attributes: Attributes = ()) -> Value[Fragment]:
        for value in values:
            self._region.require_value(value)
        identity = key, tuple(value.index for value in values), attributes
        existing = self._shared.get(identity)
        if existing is not None:
            return existing
        self._evaluation.consume(operations=1)
        value = self._region.emit(self._schemas[key], *values, attributes=attributes)
        self._shared[identity] = value
        return value

    def literal(self, value: str) -> Value[Fragment]:
        return self._emit(LITERAL, attributes=(("scalar", value),))

    def alternate(self, left: Value[Fragment], right: Value[Fragment]) -> Value[Fragment]:
        self._region.require_value(left)
        self._region.require_value(right)
        if left == self.never or left == right:
            return right
        if right == self.never:
            return left
        return self._emit(ALTERNATE, left, right)

    def sequence(self, left: Value[Fragment], right: Value[Fragment]) -> Value[Fragment]:
        self._region.require_value(left)
        self._region.require_value(right)
        if left == self.never or right == self.never:
            return self.never
        if left == self.empty:
            return right
        if right == self.empty:
            return left
        return self._emit(SEQUENCE, left, right)

    def repeat(self, value: Value[Fragment]) -> Value[Fragment]:
        self._region.require_value(value)
        if value in (self.never, self.empty):
            return self.empty
        return self._emit(REPEAT, value)

    def finish(self, root: Value[Fragment], *, observation: Observation | None = None) -> RegexIR:
        self._region.require_value(root)
        region = self._region.finish()
        self._shared.clear()
        return RegexIR.from_region(region, root, self._mode, observation=observation)


def emit(source: RegexIR, evaluation: Evaluation) -> str:
    body = evaluation.snapshot(source).body
    evaluation.consume(bytes=128)
    definitions: dict[int, OpRecord] = {}
    for op in body.region.operations:
        evaluation.consume(operations=1, bytes=32)
        definitions[op.result] = op
    declared: dict[DefinitionKey, OpSchema[object]] = {}
    for schema in body.region.schemas:
        evaluation.consume(operations=1, bytes=32)
        declared[schema.definition] = schema
    supported = _schemas(source.context)
    # Pieces contain target text and value indices. Measure the expanded output
    # before producing it, then stream occurrences without quadratic intermediate strings.
    evaluation.consume(bytes=64)
    pieces: dict[int, tuple[str | int, ...]] = {}
    pending = [body.root.index]
    while pending:
        evaluation.consume(operations=1)
        index = pending.pop()
        if index in pieces:
            continue
        op = definitions.get(index)
        if op is None or declared[op.definition] != supported.get(op.definition):
            raise MissingImplementation("Unsupported or unbound RegExp target operation.")
        # A target atom has at most five pieces; literals use at most two UTF-16 escapes.
        evaluation.consume(bytes=96 + 8 * len(op.operands))
        if op.definition == NEVER:
            part = ("(?!)",)
        elif op.definition == EMPTY:
            part = ("(?:)",)
        elif op.definition == LITERAL:
            scalar = op.attributes[0][1]
            assert isinstance(scalar, str)
            units = scalar.encode("utf-16-be")
            text = "".join(f"\\u{int.from_bytes(units[i : i + 2], 'big'):04x}" for i in range(0, len(units), 2))
            part = (f"(?:{text})",)
        elif op.definition == ALTERNATE:
            part = ("(?:", op.operands[0], "|", op.operands[1], ")")
        elif op.definition == SEQUENCE:
            part = ("(?:", op.operands[0], op.operands[1], ")")
        else:
            part = ("(?:", op.operands[0], ")*")
        pieces[index] = part
        pending.extend(op.operands)
    sizes: dict[int, int] = {}
    evaluation.consume(operations=len(pieces) * max(1, len(pieces).bit_length()), bytes=64 + 8 * len(pieces))
    for index in sorted(pieces):
        size = 0
        for piece in pieces[index]:
            amount = len(piece) if isinstance(piece, str) else sizes[piece]
            limbs = 1 + max(size.bit_length(), amount.bit_length()) // 32
            evaluation.consume(operations=1 + limbs, bytes=4 * limbs)
            size += amount
        evaluation.consume(bytes=32)
        sizes[index] = size
        evaluation.ensure_available(operations=size, bytes=size)
    prefix, suffix = ("^(?:", ")(?![\\s\\S])") if body.mode == "fullmatch" else ("", "")
    size = len(prefix) + sizes[body.root.index] + len(suffix)
    # Escaped ECMAScript text is ASCII. Check its final allocation before expanding the DAG.
    evaluation.ensure_available(operations=size, bytes=size)
    evaluation.consume(bytes=24)
    output = [prefix]
    stack: list[str | int] = [body.root.index]
    while stack:
        evaluation.consume(operations=1)
        piece = stack.pop()
        if isinstance(piece, str):
            evaluation.consume(bytes=8)
            output.append(piece)
        else:
            evaluation.consume(bytes=8 * len(pieces[piece]))
            stack.extend(reversed(pieces[piece]))
    output.append(suffix)
    evaluation.consume(operations=size, bytes=size)
    return "".join(output)
