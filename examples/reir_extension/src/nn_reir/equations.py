"""Length-guarded equations with shared, implicit token selectors.

Variable references are attributes in a separate dialect, never cyclic Region
operands. Negated recursive equations are evaluated by decreasing input length,
not by the monotone dataflow solver. No selector is expanded into a dense row.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Generator
from dataclasses import dataclass
from typing import cast

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.assembly import RegionCodec, tuple_data
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import IRHandle, Ref, Request
from naughtynodes.foundation.expressions import ExpressionGraph, ExpressionNode
from naughtynodes.foundation.graphs import fold_dag
from naughtynodes.foundation.ir import (
    Attribute,
    Attributes,
    OpSchema,
    Region,
    RegionBuilder,
    Stage,
    Transaction,
    Value,
    attribute,
)
from naughtynodes.foundation.semantics import Observation
from naughtynodes.pipeline import InputCodec

from .bridge import field, integer, items, raw_bytes
from .ir import FULL, key

type Expr = Value[object]


@dataclass(frozen=True, slots=True)
class Selectors:
    active: tuple[int, ...]
    parents: tuple[int | None, ...]
    positions: tuple[int | None, ...]
    cones: tuple[tuple[int, int], ...]
    roots: tuple[tuple[int, ...] | None, ...]

    def verify(self, evaluation: Evaluation) -> None:
        if any(
            type(value) is not tuple for value in (self.active, self.parents, self.positions, self.cones, self.roots)
        ):
            raise ContractError("Selector columns must be immutable tuples.")
        count = len(self.parents)
        evaluation.consume(operations=count + len(self.active), bytes=16 * count)
        if any(type(t) is not int or not 0 <= t < count for t in self.active):
            raise ContractError("Selector token lies outside its domain.")
        if len(self.positions) != count or any(left >= right for left, right in zip(self.active, self.active[1:])):
            raise ContractError("Selector forest dimensions or active token order are invalid.")
        active = set(self.active)
        if any(type(t) is not int or not 0 <= t < count for t in active):
            raise ContractError("Selector token lies outside its domain.")
        children: dict[int, set[int]] = {}
        for token in self.active:
            parent, position = self.parents[token], self.positions[token]
            if parent is None:
                if position is not None:
                    raise ContractError("A root token cannot have a child position.")
            elif (
                type(parent) is not int
                or parent not in active
                or parent >= token
                or type(position) is not int
                or position < 0
            ):
                raise ContractError("Selector parents must precede their children and have valid positions.")
            else:
                row = children.setdefault(parent, set())
                if position in row:
                    raise ContractError("Duplicate selector child position.")
                row.add(position)
        for row in children.values():
            evaluation.consume(operations=len(row))
            if row != set(range(len(row))):
                raise ContractError("Selector child positions must be contiguous.")
        for cone in self.cones:
            evaluation.consume(operations=1)
            if type(cone) is not tuple or len(cone) != 2 or any(type(value) is not int for value in cone):
                raise ContractError("Selector cones must be integer root/cutoff pairs.")
            root, cutoff = cone
            if root not in active or not 0 <= cutoff <= len(children.get(root, ())):
                raise ContractError("Invalid selector cone root or cutoff.")
        for cones in self.roots:
            if cones is not None:
                if type(cones) is not tuple:
                    raise ContractError("Selector roots must be tuples of cone indices or None.")
                evaluation.consume(operations=len(cones))
                if any(type(c) is not int or not 0 <= c < len(self.cones) for c in cones):
                    raise ContractError("Selector references an unknown cone.")

    def contains(self, selector: int, token: int, evaluation: Evaluation) -> bool:
        if (
            type(selector) is not int
            or type(token) is not int
            or not 0 <= selector < len(self.roots)
            or not 0 <= token < len(self.parents)
        ):
            raise ContractError("Selector query lies outside the declared domain.")
        evaluation.consume(operations=1 + len(self.active).bit_length())
        position = bisect_left(self.active, token)
        if position == len(self.active) or self.active[position] != token:
            return False
        cones = self.roots[selector]
        if cones is None:
            return True
        for cone in cones:
            evaluation.consume(operations=1)
            root, cutoff = self.cones[cone]
            if token == root:
                return True
            child = token
            while self.parents[child] is not None:
                evaluation.consume(operations=1)
                parent = self.parents[child]
                assert parent is not None
                if parent == root:
                    position = self.positions[child]
                    assert position is not None
                    if position >= cutoff:
                        return True
                    break
                child = parent
        return False

    def data(self) -> Attribute:
        return self.active, self.parents, self.positions, self.cones, self.roots

    @classmethod
    def from_data(cls, data: Attribute) -> Selectors:
        active, parents, positions, cones, roots = tuple_data(data, 5)
        # Value validation is performed by publication; the codec only decodes shape.
        return cls(
            cast(tuple[int, ...], tuple_data(active)),
            cast(tuple[int | None, ...], tuple_data(parents)),
            cast(tuple[int | None, ...], tuple_data(positions)),
            cast(tuple[tuple[int, int], ...], tuple_data(cones)),
            cast(tuple[tuple[int, ...] | None, ...], tuple_data(roots)),
        )


@dataclass(frozen=True, slots=True)
class Body:
    region: Region
    equations: tuple[Expr, ...]
    entry: Expr
    alphabet: int
    tokens: tuple[bytes | None, ...]
    targets: tuple[int | None, ...]
    selectors: Selectors
    entry_denial: int

    @property
    def observation(self) -> Observation:
        context = self.region.context
        return Observation(
            key("equation-language"),
            context.intern_type(key("equation-input"), bytes),
            context.intern_type(key("equation-result"), bool),
            (("alphabet", self.alphabet),),
        )


def _index(attributes: Attributes, evaluation: Evaluation) -> None:
    evaluation.consume(operations=1)
    if attribute(attributes, 0, int) < 0:
        raise ContractError("An equation reference index must be nonnegative.")


def schemas(context: Context) -> tuple[OpSchema[object], ...]:
    type_ = context.intern_type(key("equation-expression"), object)
    return (
        *(OpSchema(key("equation." + name), (), type_, stage=STAGE) for name in ("never", "epsilon", "universal")),
        OpSchema(key("equation.literal"), (), type_, stage=STAGE, attributes=(("value", bytes),)),
        *(
            OpSchema(key("equation." + name), (), type_, stage=STAGE, attributes=(("index", int),), constraint=_index)
            for name in ("ref", "selector")
        ),
        *(
            OpSchema(key("equation." + name), (), type_, stage=STAGE, variadic=type_, minimum_variadic=2)
            for name in ("concat", "alternate")
        ),
        OpSchema(key("equation.difference"), (type_, type_), type_, stage=STAGE),
    )


def _validate(context: Context, body: Body, evaluation: Evaluation) -> None:
    if body.region.context is not context or body.region.stage != STAGE or body.region.arguments or not body.equations:
        raise ContractError("An equation module requires a closed region and nonempty equations.")
    if type(body.alphabet) is not int or not 0 <= body.alphabet <= FULL:
        raise ContractError("An equation alphabet must be a byte bitset.")
    if len(body.tokens) != len(body.targets) or len(body.tokens) != len(body.selectors.parents):
        raise ContractError("Equation vocabulary and selector columns differ.")
    body.selectors.verify(evaluation)
    if not 0 <= body.entry_denial < len(body.selectors.roots):
        raise ContractError("Unknown entry denial selector.")
    for token in body.selectors.active:
        value, target = body.tokens[token], body.targets[token]
        evaluation.consume(operations=1 + (len(value) if isinstance(value, bytes) else 0))
        if type(value) is not bytes or not value or type(target) is not int or not 0 <= target < len(body.equations):
            raise ContractError("Active tokens must consume bytes and reference a bound equation.")
        if any(not (body.alphabet >> byte) & 1 for byte in value):
            raise ContractError("A token lies outside the equation alphabet.")
    declared = {schema.definition: schema for schema in schemas(context)}
    if any(declared.get(schema.definition) != schema for schema in body.region.schemas):
        raise ContractError("Undeclared equation operation.")
    roots = (*body.equations, body.entry)
    graph = ExpressionGraph(body.region, evaluation)

    def minimum(node: ExpressionNode, lengths: tuple[int, ...], _e: Evaluation) -> int:
        assert node.schema is not None
        name = node.schema.definition.name
        if name == "equation.literal":
            value = attribute(node.attributes, 0, bytes)
            if not value or any(not (body.alphabet >> byte) & 1 for byte in value):
                raise ContractError("Equation literals must consume bytes in the declared alphabet.")
            return 1
        if name in ("equation.ref", "equation.selector"):
            index = attribute(node.attributes, 0, int)
            bound = len(body.equations) if name == "equation.ref" else len(body.selectors.roots)
            if not 0 <= index < bound:
                raise ContractError("Unbound equation reference.")
            return int(name == "equation.selector")
        if name == "equation.concat":
            return min(1, sum(lengths))
        if name == "equation.alternate":
            return min(lengths)
        if name == "equation.difference":
            return lengths[0]
        return 0

    minima = dict(graph.fold(roots, minimum, evaluation).facts)
    pending = [(root, 0) for root in roots]
    seen: dict[int, int] = {}
    while pending:
        value, guard = pending.pop()
        if seen.get(value.index, 2) <= guard:
            continue
        seen[value.index] = guard
        node = graph.node(value, evaluation)
        assert node.schema is not None
        name = node.schema.definition.name
        if name == "equation.ref" and guard == 0:
            raise ContractError("Equation references must be guarded by at least one consumed byte.")
        for part in node.operands:
            pending.append((part, guard))
            if name == "equation.concat":
                guard = min(1, guard + minima[part.index])
    evaluation.consume(bytes=16 * len(seen))


STAGE = Stage(key("equations"), Body, validate=_validate)


@dataclass(frozen=True, slots=True)
class Module(IRHandle[Body]):
    def __post_init__(self) -> None:
        if self.stage != STAGE:
            raise ContractError("Equation module requires its own stage.")

    @classmethod
    def publish(cls, body: Body, evaluation: Evaluation) -> Module:
        snapshot = Transaction[Body](body.region.context, STAGE, lambda _b: None).commit(body, evaluation=evaluation)
        return cls(Ref.ready(body.region.context, STAGE, snapshot, lambda _s: None))


def input_codec(context: Context) -> InputCodec[Module]:
    operations = schemas(context)
    assembly = RegionCodec(
        context, STAGE, types=((key("equation-expression"), operations[0].result),), operations=operations
    )

    def encode(module: Module, evaluation: Evaluation) -> Attribute:
        body = evaluation.snapshot(module).body
        return (
            assembly.encode(body.region, (*body.equations, body.entry), evaluation),
            body.alphabet,
            body.tokens,
            body.targets,
            body.selectors.data(),
            body.entry_denial,
        )

    def decode(payload: Attribute, evaluation: Evaluation) -> Module:
        region_data, alphabet, tokens, targets, selectors, denial = tuple_data(payload, 6)
        region, roots = assembly.decode(region_data, evaluation)
        if type(alphabet) is not int or type(denial) is not int or len(roots) < 2:
            raise ContractError("Invalid equation module header.")
        return Module.publish(
            Body(
                region,
                roots[:-1],
                roots[-1],
                alphabet,
                cast(tuple[bytes | None, ...], tuple_data(tokens)),
                cast(tuple[int | None, ...], tuple_data(targets)),
                Selectors.from_data(selectors),
                denial,
            ),
            evaluation,
        )

    return InputCodec(key("equation-input-codec"), Module, encode, decode)


def import_module(legacy: object, context: Context, evaluation: Evaluation) -> Module:
    dag = field(legacy, "selector_dag")
    selectors = Selectors(
        cast(tuple[int, ...], items(field(dag, "active_tokens"))),
        cast(tuple[int | None, ...], items(field(dag, "token_parents"))),
        cast(tuple[int | None, ...], items(field(dag, "child_positions"))),
        tuple((integer(node, "root"), integer(node, "child_cutoff")) for node in items(field(dag, "nodes"))),
        tuple(
            None if field(root, "all_tokens") is True else cast(tuple[int, ...], items(field(root, "cone_ids")))
            for root in items(field(dag, "selectors"))
        ),
    )
    equation_objects = items(field(legacy, "equations"))
    if tuple(integer(eq, "variable") for eq in equation_objects) != tuple(range(len(equation_objects))):
        raise ContractError("Legacy equation definitions must have contiguous variable indices.")
    roots = (*(field(eq, "body") for eq in equation_objects), field(legacy, "entry"))
    objects = {id(root): root for root in roots}
    declarations = {schema.definition.name: schema for schema in schemas(context)}
    builder = RegionBuilder(context, STAGE, evaluation=evaluation)

    def children(identity: int, request: Evaluation) -> tuple[int, ...]:
        values = items(field(objects[identity], "operands"))
        request.consume(operations=len(values), bytes=16 * len(values))
        objects.update((id(value), value) for value in values)
        return tuple(id(value) for value in values)

    def lower(identity: int, operands: tuple[Expr, ...], _e: Evaluation) -> Expr:
        node = objects[identity]
        name = type(node).__name__
        names = {
            "EquationNever": "never",
            "EquationEpsilon": "epsilon",
            "EquationUniversal": "universal",
            "EquationLiteral": "literal",
            "EquationRef": "ref",
            "EquationTokenSelectorRef": "selector",
            "EquationConcat": "concat",
            "EquationAlternate": "alternate",
            "EquationDifference": "difference",
        }
        if name not in names:
            raise ContractError(f"Unsupported legacy equation operation {name}.")
        operation = names[name]
        attrs: Attributes = ()
        if operation == "literal":
            attrs = (("value", raw_bytes(node, "value")),)
        if operation in ("ref", "selector"):
            attrs = (("index", integer(node, "variable" if operation == "ref" else "selector")),)
        return builder.emit(declarations["equation." + operation], *operands, attributes=attrs)

    converted = fold_dag(tuple(id(root) for root in roots), children, lower, evaluation).roots
    alphabet = field(legacy, "alphabet")
    if not isinstance(alphabet, frozenset) or any(
        type(byte) is not int or not 0 <= byte < 256 for byte in cast(frozenset[object], alphabet)
    ):
        raise ContractError("Legacy equation alphabet must be a set of bytes.")
    bits = sum(1 << byte for byte in cast(frozenset[int], alphabet))
    denial = items(field(dag, "state_selectors"))[integer(legacy, "start")]
    if type(denial) is not int:
        raise ContractError("Legacy entry selector must be an integer.")
    return Module.publish(
        Body(
            builder.finish(),
            converted[:-1],
            converted[-1],
            bits,
            cast(tuple[bytes | None, ...], items(field(legacy, "tokens"))),
            cast(tuple[int | None, ...], items(field(legacy, "token_targets"))),
            selectors,
            denial,
        ),
        evaluation,
    )


class Interpreter:
    """Exact reference execution, with explicit budgeted endpoint sets."""

    def __init__(self, module: Module, evaluation: Evaluation) -> None:
        self.body = evaluation.snapshot(module).body
        self.evaluation = evaluation
        self.graph = ExpressionGraph(self.body.region, evaluation)
        self.rows: list[dict[int, int]] = [{}]
        self.terminals: dict[int, int] = {}
        for token in self.body.selectors.active:
            value = self.body.tokens[token]
            assert value is not None
            node = 0
            for byte in value:
                evaluation.consume(operations=1)
                if byte not in self.rows[node]:
                    evaluation.consume(states=1, bytes=64)
                    self.rows[node][byte] = len(self.rows)
                    self.rows.append({})
                node = self.rows[node][byte]
            if node in self.terminals:
                raise ContractError("Canonical token selection requires distinct token byte strings.")
            self.terminals[node] = token

    def prefixes(self, data: bytes, position: int) -> Generator[tuple[int, int]]:
        node = 0
        for end in range(position, len(data)):
            self.evaluation.consume(operations=1)
            target = self.rows[node].get(data[end])
            if target is None:
                break
            node = target
            if node in self.terminals:
                yield self.terminals[node], end + 1

    def _request(self, data: bytes, scope: object, expression: Expr, position: int) -> Request[frozenset[int]]:
        def run(evaluation: Evaluation) -> Generator[Request[object], object, frozenset[int]]:
            node = self.graph.node(expression, evaluation)
            assert node.schema is not None
            operation = node.schema.definition.name.split(".")[1]
            result: set[int] = set()
            if operation == "epsilon":
                result.add(position)
            elif operation == "universal":
                result.add(position)
                for end in range(position, len(data)):
                    evaluation.consume(operations=1, bytes=16)
                    if not (self.body.alphabet >> data[end]) & 1:
                        break
                    result.add(end + 1)
            elif operation == "literal":
                value = attribute(node.attributes, 0, bytes)
                evaluation.consume(operations=len(value))
                if data.startswith(value, position):
                    result.add(position + len(value))
            elif operation == "ref":
                return (
                    yield from self._request(
                        data, scope, self.body.equations[attribute(node.attributes, 0, int)], position
                    )
                )
            elif operation == "selector":
                selector = attribute(node.attributes, 0, int)
                for token, end in self.prefixes(data, position):
                    if self.body.selectors.contains(selector, token, evaluation):
                        target = self.body.targets[token]
                        assert target is not None
                        ends = yield from self._request(data, scope, self.body.equations[target], end)
                        evaluation.consume(operations=len(ends), bytes=16 * len(ends))
                        result.update(ends)
            elif operation == "concat":
                result.add(position)
                for part in node.operands:
                    following: set[int] = set()
                    for start in sorted(result):
                        ends = yield from self._request(data, scope, part, start)
                        evaluation.consume(operations=len(ends), bytes=16 * len(ends))
                        following.update(ends)
                    result = following
            elif operation in ("alternate", "difference"):
                for index, part in enumerate(node.operands):
                    ends = yield from self._request(data, scope, part, position)
                    evaluation.consume(operations=len(ends), bytes=16 * len(ends))
                    if operation == "difference" and index == 1:
                        result.difference_update(ends)
                    else:
                        result.update(ends)
            elif operation != "never":
                raise ContractError("Unknown equation operation at execution.")
            evaluation.consume(bytes=32 + 8 * len(result))
            return frozenset(result)

        return Request((scope, expression.index, position), run)

    def matches(self, data: bytes, state: int | None = None) -> bool:
        if state is not None and not 0 <= state < len(self.body.equations):
            raise ContractError("Unknown equation state.")
        root = self.body.entry if state is None else self.body.equations[state]
        return len(data) in self.evaluation.resolve(self._request(data, object(), root, 0))

    def tokenize(self, data: bytes) -> tuple[int, ...]:
        position, scope = 0, object()
        result: list[int] = []
        while position < len(data):
            selected: list[tuple[int, int]] = []
            for token, end in self.prefixes(data, position):
                if self.body.selectors.contains(self.body.entry_denial, token, self.evaluation):
                    continue
                target = self.body.targets[token]
                assert target is not None
                ends = self.evaluation.resolve(self._request(data, scope, self.body.equations[target], end))
                if len(data) in ends:
                    selected.append((token, end))
            if len(selected) != 1:
                raise ContractError(f"Canonical equation entry requires exactly one token; observed {len(selected)}.")
            token, position = selected[0]
            result.append(token)
        return tuple(result)
