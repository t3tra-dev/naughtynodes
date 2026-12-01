"""User-defined byte, marked-language and ordered-output expression dialects."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

from naughtynodes.foundation import Context, DefinitionKey, Evaluation
from naughtynodes.foundation.assembly import RegionCodec
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import IRHandle, Ref
from naughtynodes.foundation.expressions import ExpressionNode, fold_region
from naughtynodes.foundation.ir import (
    AttributeKey,
    Attributes,
    OpSchema,
    Region,
    RegionBuilder,
    Snapshot,
    Stage,
    Transaction,
    Value,
    attribute,
    attribute_key,
)
from naughtynodes.foundation.semantics import Observation

type Expr = Value[object]
type Definition = tuple[OpSchema[object], tuple[Expr, ...], Attributes]
FULL = (1 << 256) - 1
KINDS = ("pure", "marked", "tagged")


def key(name: str) -> DefinitionKey:
    return DefinitionKey("nn-reir", name)


def expression_type(context: Context, kind: str) -> Type[object]:
    if kind not in KINDS:
        raise ContractError("Unknown REIR observation kind.")
    return context.intern_type(key(kind), object)


def kind(value: Expr) -> str:
    if value.type.definition.namespace != "nn-reir" or value.type.definition.name not in KINDS:
        raise ContractError("Expected a REIR expression value.")
    return value.type.definition.name


def _charset(attributes: Attributes, evaluation: Evaluation) -> None:
    bits = attribute(attributes, 0, int)
    evaluation.consume(operations=1)
    if not 0 < bits <= FULL:
        raise ContractError("REIR character sets require a nonempty byte bitset.")


def _literal(attributes: Attributes, evaluation: Evaluation) -> None:
    value = attribute(attributes, 0, bytes)
    evaluation.consume(operations=len(value))
    if not value:
        raise ContractError("Use epsilon for an empty literal.")


def _repeat(attributes: Attributes, evaluation: Evaluation) -> None:
    minimum, maximum = attribute(attributes, 0, int), attribute(attributes, 1, int)
    evaluation.consume(operations=1)
    if minimum < 0 or (maximum != -1 and maximum < minimum):
        raise ContractError("Invalid repetition bounds; -1 is the unbounded maximum.")


def _tag(attributes: Attributes, evaluation: Evaluation) -> None:
    evaluation.consume(operations=1)
    if attribute(attributes, 0, int) < 0:
        raise ContractError("Terminal rank must be nonnegative.")


def schemas(context: Context) -> dict[str, OpSchema[object]]:
    types = {name: expression_type(context, name) for name in KINDS}
    result: dict[str, OpSchema[object]] = {}
    for name, type_ in types.items():
        for operation in ("never", "epsilon"):
            identifier = f"{name}.{operation}"
            result[identifier] = OpSchema(key(identifier), (), type_, stage=STAGE)
        for operation in ("concat", "alternate"):
            identifier = f"{name}.{operation}"
            result[identifier] = OpSchema(key(identifier), (), type_, stage=STAGE, variadic=type_, minimum_variadic=2)
        if name != "tagged":
            identifier = f"{name}.repeat"
            result[identifier] = OpSchema(
                key(identifier),
                (type_,),
                type_,
                stage=STAGE,
                attributes=(("min", int), ("max", int)),
                constraint=_repeat,
            )
        if name != "pure":
            identifier = f"{name}.lift"
            result[identifier] = OpSchema(key(identifier), (types["pure"],), type_, stage=STAGE)
    pure = types["pure"]
    declarations = (
        OpSchema(key("pure.charset"), (), pure, stage=STAGE, attributes=(("bits", int),), constraint=_charset),
        OpSchema(key("pure.literal"), (), pure, stage=STAGE, attributes=(("value", bytes),), constraint=_literal),
        OpSchema(key("pure.universal"), (), pure, stage=STAGE),
        OpSchema(key("pure.complement"), (pure,), pure, stage=STAGE),
        OpSchema(key("pure.difference"), (pure, pure), pure, stage=STAGE),
        OpSchema(key("pure.intersect"), (), pure, stage=STAGE, variadic=pure, minimum_variadic=2),
        OpSchema(key("marked.boundary"), (), types["marked"], stage=STAGE),
        OpSchema(key("tagged.tag"), (), types["tagged"], stage=STAGE, attributes=(("rank", int),), constraint=_tag),
    )
    result.update((schema.definition.name, schema) for schema in declarations)
    return result


@dataclass(frozen=True, slots=True)
class Body:
    region: Region
    root: Expr

    @property
    def observation(self) -> Observation:
        context = self.region.context
        name = kind(self.root)
        tuple_type = cast(type[object], tuple)
        input_type = tuple_type if name == "marked" else bytes
        result_type = tuple_type if name == "tagged" else bool
        return Observation(
            key(name),
            context.intern_type(key("input/" + name), input_type),
            context.intern_type(key("result/" + name), result_type),
        )


def _publish(context: Context, body: Body, evaluation: Evaluation) -> None:
    if body.region.context is not context or body.region.stage != STAGE or body.region.arguments:
        raise ContractError("REIR publication requires a closed region in its context and stage.")
    body.region.require_value(body.root)
    kind(body.root)
    declared = schemas(context)
    for schema in body.region.schemas:
        evaluation.consume(operations=1)
        if declared.get(schema.definition.name) != schema:
            raise ContractError("REIR contains an undeclared operation schema.")
    body.region.observe(evaluation)
    if kind(body.root) == "tagged":
        from .ordered import verify

        verify(body, evaluation)


STAGE = Stage(key("expressions"), Body, validate=_publish)


@dataclass(frozen=True, slots=True)
class IR(IRHandle[Body]):
    def __post_init__(self) -> None:
        if self.stage != STAGE:
            raise ContractError("REIR handle requires the expression stage.")

    @classmethod
    def from_region(cls, region: Region, root: Expr, evaluation: Evaluation) -> IR:
        snapshot = Transaction[Body](region.context, STAGE, lambda _body: None).commit(
            Body(region, root), evaluation=evaluation
        )
        return cls(Ref.ready(region.context, STAGE, snapshot, lambda _snapshot: None))

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[Body]:
        snapshot = super(IR, self).inspect_snapshot(evaluation)
        snapshot.body.region.observe(evaluation)
        return snapshot


class Nodes:
    """Dialect construction works with either a RegionBuilder or a RegionRewriter."""

    def __init__(
        self,
        context: Context,
        evaluation: Evaluation,
        emit: Callable[[OpSchema[object], tuple[Expr, ...], Attributes], Expr],
        lookup: Callable[[Expr], Definition | None],
    ) -> None:
        self.context, self.evaluation = context, evaluation
        self.schemas = schemas(context)
        self._emit, self.lookup = emit, lookup
        self._shared: dict[tuple[str, tuple[int, ...], AttributeKey], Expr] = {}

    def raw(self, name: str, *operands: Expr, attributes: Attributes = ()) -> Expr:
        self.evaluation.consume(operations=1 + len(operands))
        cache_key = name, tuple(value.index for value in operands), attribute_key(attributes, self.evaluation)
        # Even an interned hit must reject foreign-region operands.
        for value in operands:
            self.lookup(value)
        existing = self._shared.get(cache_key)
        if existing is not None:
            return existing
        value = self._emit(self.schemas[name], operands, attributes)
        self.evaluation.consume(bytes=64 + 8 * len(operands))
        self._shared[cache_key] = value
        return value

    def never(self, semantic: str = "pure") -> Expr:
        return self.raw(f"{semantic}.never")

    def epsilon(self, semantic: str = "pure") -> Expr:
        return self.raw(f"{semantic}.epsilon")

    def literal(self, value: bytes) -> Expr:
        return self.raw("pure.literal", attributes=(("value", value),)) if value else self.epsilon()

    def charset(self, bits: int) -> Expr:
        return self.raw("pure.charset", attributes=(("bits", bits),)) if bits else self.never()

    def boundary(self) -> Expr:
        return self.raw("marked.boundary")

    def tag(self, rank: int) -> Expr:
        return self.raw("tagged.tag", attributes=(("rank", rank),))

    def lift(self, value: Expr, semantic: str) -> Expr:
        source = kind(value)
        if source == semantic:
            return value
        if source != "pure" or semantic not in ("marked", "tagged"):
            raise ContractError("Marked symbols and ordered tags require distinct semantics.")
        return self.raw(f"{semantic}.lift", value)

    def semantic(self, values: tuple[Expr, ...]) -> str:
        kinds = {kind(value) for value in values} - {"pure"}
        if len(kinds) > 1:
            raise ContractError("Cannot mix marked symbols and ordered tags.")
        return next(iter(kinds), "pure")

    def concat(self, *parts: Expr) -> Expr:
        from .normalize import construct

        semantic = self.semantic(parts)
        return construct(self, f"{semantic}.concat", tuple(self.lift(p, semantic) for p in parts), ())

    def alternate(self, *parts: Expr) -> Expr:
        from .normalize import construct

        semantic = self.semantic(parts)
        return construct(self, f"{semantic}.alternate", tuple(self.lift(p, semantic) for p in parts), ())

    def repeat(self, body: Expr, minimum: int = 0, maximum: int | None = None) -> Expr:
        from .normalize import construct

        if kind(body) == "tagged":
            raise ContractError("Ordered tag repetition has no declared semantics.")
        attributes: Attributes = (("min", minimum), ("max", -1 if maximum is None else maximum))
        _repeat(attributes, self.evaluation)
        return construct(self, f"{kind(body)}.repeat", (body,), attributes)

    def complement(self, body: Expr) -> Expr:
        from .normalize import construct

        return construct(self, "pure.complement", (body,), ())

    def intersect(self, *parts: Expr) -> Expr:
        from .normalize import construct

        return construct(self, "pure.intersect", parts, ())

    def difference(self, left: Expr, right: Expr) -> Expr:
        from .normalize import construct

        return construct(self, "pure.difference", (left, right), ())


class Builder(Nodes):
    def __init__(self, context: Context | None = None, evaluation: Evaluation | None = None) -> None:
        request = Evaluation() if evaluation is None else evaluation
        self.region = RegionBuilder(Context() if context is None else context, STAGE, evaluation=request)
        super().__init__(
            self.region.context,
            request,
            lambda schema, operands, attrs: self.region.emit(schema, *operands, attributes=attrs),
            self.region.definition,
        )

    def import_ir(self, source: IR) -> Expr:
        body = self.evaluation.snapshot(source).body
        if source.context is not self.context:
            raise ContractError("Use the registered codec to import into a fresh context.")

        def lower(node: ExpressionNode, operands: tuple[Expr, ...], _request: Evaluation) -> Expr:
            assert node.schema is not None
            return self.raw(node.schema.definition.name, *operands, attributes=node.attributes)

        return fold_region(body.region, (body.root,), lower, self.evaluation).roots[0]

    def finish(self, root: Expr) -> IR:
        self.region.require_value(root)
        region = self.region.finish()
        self._shared.clear()
        return IR.from_region(region, root, self.evaluation)

    def snapshot(self, root: Expr) -> IR:
        """Publish one live subgraph without closing the candidate-construction arena."""
        from naughtynodes.foundation.graphs import fold_dag

        target = Builder(self.context, self.evaluation)

        def operands(value: Expr, _e: Evaluation) -> tuple[Expr, ...]:
            definition = self.lookup(value)
            assert definition is not None
            return definition[1]

        def copy(value: Expr, args: tuple[Expr, ...], _e: Evaluation) -> Expr:
            definition = self.lookup(value)
            assert definition is not None
            return target.raw(definition[0].definition.name, *args, attributes=definition[2])

        copied = fold_dag((root,), operands, copy, self.evaluation).roots[0]
        return target.finish(copied)

    def trie(self, pairs: Iterable[tuple[bytes, int]]) -> Expr:
        """Ordered acyclic lookup, terminal rank emitted after the complete key."""
        from naughtynodes.foundation.graphs import fold_dag

        rows: list[dict[int, int]] = [{}]
        outputs: dict[int, int] = {}
        for word, rank in pairs:
            state = 0
            for byte in word:
                self.evaluation.consume(operations=1)
                if byte not in rows[state]:
                    self.evaluation.consume(states=1, bytes=64)
                    rows[state][byte] = len(rows)
                    rows.append({})
                state = rows[state][byte]
            if state in outputs:
                raise ContractError("Duplicate trie key.")
            outputs[state] = rank

        def transfer(state: int, children: tuple[Expr, ...], _evaluation: Evaluation) -> Expr:
            branches = [self.tag(outputs[state])] if state in outputs else []
            branches.extend(
                self.concat(self.literal(bytes((byte,))), child)
                for byte, child in zip(sorted(rows[state]), children, strict=True)
            )
            return self.alternate(*branches) if branches else self.never("tagged")

        return fold_dag(
            (0,), lambda state, _e: (rows[state][byte] for byte in sorted(rows[state])), transfer, self.evaluation
        ).roots[0]


def codec(context: Context) -> RegionCodec:
    return RegionCodec(
        context,
        STAGE,
        types=tuple((key(name), expression_type(context, name)) for name in KINDS),
        operations=tuple(schemas(context).values()),
    )
