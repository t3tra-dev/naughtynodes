"""Stage-independent construction atoms. No automata semantics live here."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from struct import pack
from types import TracebackType
from typing import TYPE_CHECKING, Self, cast, final
from uuid import UUID, uuid4
from weakref import ReferenceType, ref

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContextMismatch,
    ContractError,
    ExpressionOrigin,
    MissingImplementation,
    ResourceLimit,
)
from naughtynodes.foundation.registry import DefinitionKey

if TYPE_CHECKING:
    from naughtynodes.foundation.evaluation import Evaluation

type Attribute = None | bool | int | float | str | bytes | tuple[Attribute, ...]
type Attributes = tuple[tuple[str, Attribute], ...]
type AttributeKey = tuple[None | bool | int | str | bytes, ...]


def attribute[T: Attribute](attributes: Attributes, index: int, kind: type[T]) -> T:
    """Read an attribute at its schema-defined position, retaining its exact scalar/container kind."""
    value = attributes[index][1]
    if not isinstance(value, kind) or type(value) is not kind:
        raise ContractError(f"Attribute {attributes[index][0]!r} requires exactly {kind.__name__}.")
    return value


def attribute_key(value: Attribute, evaluation: Evaluation | None = None) -> AttributeKey:
    """Structural identity, including scalar kinds and exact IEEE float bits.

    A canonical postorder table interns nodes by their scalar value or child
    identifiers. Sharing and equal but separately allocated subtrees have the
    same key, without expanding a DAG or recursively hashing nested tuples.
    This is declaration identity, not a model's numerical equality.
    """
    pending = [(value, False)]
    resolved: dict[int, int] = {}
    nodes: dict[AttributeKey, int] = {}
    key: list[None | bool | int | str | bytes] = []
    while pending:
        item, ready = pending.pop()
        if evaluation is not None:
            evaluation.consume(operations=1)
        if id(item) in resolved:
            continue
        if evaluation is not None:
            evaluation.consume(bytes=32)
        kind = type(item)
        node: AttributeKey
        if type(item) is tuple:
            members = item
            if members and not ready:
                if evaluation is not None:
                    evaluation.consume(bytes=16 * (1 + len(members)))
                pending.append((item, True))
                pending.extend((member, False) for member in reversed(members))
                continue
            if evaluation is not None:
                evaluation.consume(operations=len(members), bytes=8 * (2 + len(members)))
            node = ("tuple", len(members), *(resolved[id(member)] for member in members))
        elif type(item) is float:
            node = ("float", pack("!d", item))
        elif item is None or type(item) is bool or type(item) is int or type(item) is str or type(item) is bytes:
            if evaluation is not None:
                if isinstance(item, (str, bytes)):
                    evaluation.consume(operations=len(item))
                elif type(item) is int:
                    evaluation.consume(operations=max(1, (item.bit_length() + 31) // 32))
            node = (kind.__name__, item)
        else:
            raise ConstructionError("IR attributes must be immutable scalar values or tuples.")
        index = nodes.get(node)
        if index is None:
            if evaluation is not None:
                evaluation.consume(bytes=32 + 8 * len(node))
            index = len(nodes)
            nodes[node] = index
            key.extend(node)
        resolved[id(item)] = index
    # Node arities delimit the flat table; the explicit root also covers scalars.
    if evaluation is not None:
        evaluation.consume(bytes=16 + 8 * (len(key) + 2))
    key.extend(("root", resolved[id(value)]))
    return tuple(key)


def validate_attribute(value: object, evaluation: Evaluation | None = None) -> None:
    """Validate the exact immutable Attribute grammar, visiting shared nodes once.

    Charge the validation workspace when a request is available. Scalar content
    is neither copied nor hashed here; its producer accounts for its allocation.
    """
    pending = [value]
    seen: set[int] = set()
    while pending:
        if evaluation is not None:
            evaluation.consume(operations=1)
        item = pending.pop()
        if id(item) in seen:
            continue
        if evaluation is not None:
            evaluation.consume(bytes=16)
        seen.add(id(item))
        if item is None or type(item) in (bool, int, float, str, bytes):
            continue
        if type(item) is tuple:
            members = cast(tuple[object, ...], item)
            if evaluation is not None:
                evaluation.consume(bytes=8 * len(members))
            pending.extend(members)
        else:
            raise ConstructionError("IR attributes must be immutable scalar values or tuples.")


@dataclass(frozen=True, slots=True, init=False)
class Stage:
    definition: DefinitionKey
    body_type: type[object]
    _validate: Callable[[Context, object, Evaluation], None] = field(repr=False)

    def __init__[B](
        self,
        definition: DefinitionKey,
        body_type: type[B],
        *,
        validate: Callable[[Context, B, Evaluation], None] | None = None,
    ) -> None:
        def check(context: Context, body: object, evaluation: Evaluation) -> None:
            if validate is None:
                from naughtynodes.foundation.storage import require_immutable

                require_immutable(body, evaluation)
            else:
                # validate_publication has already checked this stage's exact body class.
                assert isinstance(body, body_type)
                validate(context, body, evaluation)

        object.__setattr__(self, "definition", definition)
        object.__setattr__(self, "body_type", body_type)
        object.__setattr__(self, "_validate", check)

    def validate_body(self, body: object) -> None:
        # A publication validator covers this concrete representation. Inherited
        # constructors cannot seal added fields or overridden accessors.
        if type(body) is not self.body_type:
            raise ContractError(f"Stage {self.definition} requires exactly a {self.body_type.__name__} body.")

    def validate_publication(self, context: Context, body: object, evaluation: Evaluation) -> None:
        """Intrinsic obligations cannot be replaced by a transaction's additional checks."""
        self.validate_body(body)
        self._validate(context, body, evaluation)


@final
@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class Snapshot[B]:
    identity: UUID
    context: Context
    stage: Stage
    body: B

    def __init__(self) -> None:
        raise ConstructionError("Snapshots are published by a transaction.")

    def __init_subclass__(cls) -> None:
        raise ConstructionError("Snapshot is an issued value; extend its body through a stage instead.")


class SnapshotRecords[T]:
    """Owner-managed metadata whose lifetime follows the exact completed snapshot.

    Values must not retain their target, directly or through another record.
    Record owners define validation and replacement rules; IR bodies stay fixed.
    """

    def __init__(self) -> None:
        self._entries: dict[UUID, tuple[ReferenceType[Snapshot[object]], T]] = {}

    def set(self, target: Snapshot[object], value: T) -> None:
        identity = target.identity

        def release(owner: ReferenceType[Snapshot[object]]) -> None:
            entry = self._entries.get(identity)
            if entry is not None and entry[0] is owner:
                del self._entries[identity]

        self._entries[identity] = ref(target, release), value

    def get(self, target: Snapshot[object]) -> T | None:
        entry = self._entries.get(target.identity)
        return entry[1] if entry is not None and entry[0]() is target else None


class SnapshotOrigins:
    """Adapter-owned construction records, alive exactly as long as the completed target."""

    def __init__(self) -> None:
        self._records = SnapshotRecords[tuple[Snapshot[object], ...]]()

    def record(self, target: Snapshot[object], sources: tuple[Snapshot[object], ...]) -> None:
        if not sources or any(s.context is not target.context or s is target for s in sources):
            raise ContractError("Snapshot origins require distinct sources in the same context.")
        if self._records.get(target) is not None:
            raise ContractError("Snapshot construction origins are immutable.")
        self._records.set(target, sources)

    def sources(self, target: Snapshot[object]) -> tuple[Snapshot[object], ...]:
        return self._records.get(target) or ()

    def matches(self, sources: tuple[Snapshot[object], ...], target: Snapshot[object]) -> bool:
        return bool(sources) and tuple(s.identity for s in self.sources(target)) == tuple(s.identity for s in sources)


def _snapshot[T](context: Context, stage: Stage, body: T) -> Snapshot[T]:
    result = cast(Snapshot[T], object.__new__(Snapshot))
    object.__setattr__(result, "identity", uuid4())
    object.__setattr__(result, "context", context)
    object.__setattr__(result, "stage", stage)
    object.__setattr__(result, "body", body)
    return result


class Transaction[B]:
    """Validate construction obligations before publishing an immutable body."""

    def __init__(self, context: Context, stage: Stage, validate: Callable[[B], None]) -> None:
        self.context = context
        self.stage = stage
        self._validate = validate
        self._open = True

    def require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The transaction is closed.")

    def commit(self, body: B, *, evaluation: Evaluation | None = None) -> Snapshot[B]:
        from naughtynodes.foundation.evaluation import Evaluation

        self.require_open()
        self.stage.validate_publication(self.context, body, Evaluation() if evaluation is None else evaluation)
        self._validate(body)
        result = _snapshot(self.context, self.stage, body)
        self._open = False
        return result

    def close(self) -> None:
        self._open = False


@dataclass(frozen=True, slots=True)
class OpSchema[T]:
    definition: DefinitionKey
    operands: tuple[Type[object], ...]
    result: Type[T]
    stage: Stage = field(kw_only=True)
    pure: bool = field(default=True, kw_only=True)
    variadic: Type[object] | None = field(default=None, kw_only=True)
    minimum_variadic: int = field(default=0, kw_only=True)
    attributes: tuple[tuple[str, type[object]], ...] = field(default=(), kw_only=True)
    constraint: Callable[[Attributes, Evaluation], None] | None = field(default=None, kw_only=True, compare=False)
    _constraint_identity: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Executable declarations are nominal, even if callable objects compare equal.
        # The strong constraint reference keeps this identity alive with the schema.
        object.__setattr__(self, "_constraint_identity", id(self.constraint))
        if (
            not isinstance(cast(object, self.result), Type)
            or type(self.operands) is not tuple
            or any(not isinstance(cast(object, operand), Type) for operand in self.operands)
        ):
            raise ContractError("Operation types require an immutable tuple of operands and a semantic result type.")
        if type(self.attributes) is not tuple or any(
            type(entry) is not tuple or len(entry) != 2 for entry in self.attributes
        ):
            raise ContractError("Attribute declarations must be immutable (name, kind) pairs.")
        if any(operand.context is not self.result.context for operand in self.operands):
            raise ContextMismatch("An operation schema must belong to one context.")
        if type(self.minimum_variadic) is not int or self.minimum_variadic < 0:
            raise ContractError("A variadic minimum must be a nonnegative integer.")
        if self.variadic is None:
            if self.minimum_variadic:
                raise ContractError("A variadic minimum requires a variadic operand type.")
        elif not isinstance(cast(object, self.variadic), Type):
            raise ContractError("A variadic operand requires a semantic type.")
        elif self.variadic.context is not self.result.context:
            raise ContextMismatch("Variadic operands must belong to the schema context.")
        names = [name for name, _ in self.attributes]
        if any(type(name) is not str or not name for name in names) or len(set(names)) != len(names):
            raise ContractError("Attribute declarations need distinct, nonempty names.")
        if any(kind not in (type(None), bool, int, float, str, bytes, tuple) for _, kind in self.attributes):
            raise ContractError("Attribute declarations must use immutable attribute kinds.")

    def operand_types(self, arity: int) -> tuple[Type[object], ...]:
        """Fixed prefix followed by a homogeneous tail; arity is not part of op identity."""
        if type(arity) is not int or arity < len(self.operands) + self.minimum_variadic:
            raise ContractError("Incorrect operation arity.")
        if self.variadic is None:
            if arity != len(self.operands):
                raise ContractError("Incorrect operation arity.")
            return self.operands
        return self.operands + (self.variadic,) * (arity - len(self.operands))

    @property
    def types(self) -> tuple[Type[object], ...]:
        return (*self.operands, *(() if self.variadic is None else (self.variadic,)), self.result)

    def bind_attributes(self, attributes: Attributes, evaluation: Evaluation) -> Attributes:
        """Validate the declaration and its constraints before creating any value."""
        validate_attribute(attributes, evaluation)
        values: dict[str, Attribute] = {}
        for entry in attributes:
            if type(entry) is not tuple or len(entry) != 2:
                raise ContractError("Operation attributes must be (name, value) pairs.")
            name, value = entry
            if type(name) is not str or not name or name in values:
                raise ContractError("Operation attributes need distinct, nonempty names.")
            values[name] = value
        if values.keys() != {name for name, _ in self.attributes}:
            raise ContractError("Operation attributes do not match the schema.")
        for name, kind in self.attributes:
            # In particular, bool is not an integer symbol index.
            if type(values[name]) is not kind:
                raise ContractError(f"Attribute {name!r} requires {kind.__name__}.")
        bound = tuple((name, values[name]) for name, _ in self.attributes)
        if self.constraint is not None:
            evaluation.consume(operations=1)
            self.constraint(bound, evaluation)
        return bound


@final
@dataclass(frozen=True, slots=True, init=False)
class Value[T]:
    owner: UUID
    index: int
    type: Type[T]

    def __init__(self) -> None:
        raise ConstructionError("Values are created by a region builder.")

    def __init_subclass__(cls) -> None:
        raise ConstructionError("Value is an issued value; create expressions through a region builder instead.")


def _value[T](owner: UUID, index: int, type_: Type[T]) -> Value[T]:
    result = cast(Value[T], object.__new__(Value))
    object.__setattr__(result, "owner", owner)
    object.__setattr__(result, "index", index)
    object.__setattr__(result, "type", type_)
    return result


@final
@dataclass(frozen=True, slots=True, init=False)
class OpRecord:
    origin: ExpressionOrigin = field(compare=False)
    definition: DefinitionKey
    operands: tuple[int, ...]
    result: int
    attributes: Attributes

    def __init__(self) -> None:
        raise ConstructionError("Operations are created by a region builder.")

    def __init_subclass__(cls) -> None:
        raise ConstructionError("OpRecord is an issued value; declare operations with OpSchema instead.")


def _op_record(
    definition: DefinitionKey, operands: tuple[int, ...], result: int, attributes: Attributes, origin: ExpressionOrigin
) -> OpRecord:
    record = object.__new__(OpRecord)
    object.__setattr__(record, "origin", origin)
    object.__setattr__(record, "definition", definition)
    object.__setattr__(record, "operands", operands)
    object.__setattr__(record, "result", result)
    object.__setattr__(record, "attributes", attributes)
    return record


@final
@dataclass(frozen=True, slots=True, init=False)
class Region:
    context: Context
    stage: Stage
    owner: UUID
    arguments: tuple[int, ...]
    value_types: tuple[Type[object], ...]
    operations: tuple[OpRecord, ...]
    schemas: tuple[OpSchema[object], ...]

    def __init__(self) -> None:
        raise ConstructionError("Regions are published by a region builder.")

    def __init_subclass__(cls) -> None:
        raise ConstructionError("Region is an issued value; publish expressions through a region builder instead.")

    def value(self, index: int) -> Value[object]:
        if not 0 <= index < len(self.value_types):
            raise ConstructionError("Unknown region value.")
        return _value(self.owner, index, self.value_types[index])

    def require_value(self, value: Value[object]) -> None:
        if type(value) is not Value:
            raise ConstructionError("A region requires an issued Value.")
        if value.owner is not self.owner or self.value(value.index).type != value.type:
            raise ConstructionError("Value belongs to another region or has an invalid type.")

    def observe(self, evaluation: Evaluation) -> None:
        """Observe logical records and shared attribute payloads once per request."""
        from naughtynodes.foundation.storage import observe_immutable

        complete = ("region", self.owner)
        if evaluation.has_observed(complete):
            return
        for op in self.operations:
            key = ("region-operation", self.owner, op.result)
            if evaluation.has_observed(key):
                continue
            evaluation.consume(operations=1)
            observe_immutable(op.attributes, evaluation)
            evaluation.observe(key, bytes=32 + 8 * len(op.operands))
        count = len(self.arguments) + len(self.value_types) + len(self.operations) + len(self.schemas)
        evaluation.consume(operations=1)
        evaluation.observe(complete, bytes=64 + 8 * count)


class RegionBuilder:
    """Single-result atoms compose through structured types; values never cross scopes."""

    def __init__(self, context: Context, stage: Stage, *, evaluation: Evaluation | None = None) -> None:
        from naughtynodes.foundation.evaluation import Evaluation

        self._evaluation = Evaluation() if evaluation is None else evaluation
        self._context = context
        self._stage = stage
        self._owner = uuid4()
        self._open = True
        self._arguments: list[int] = []
        self._types: list[Type[object]] = []
        self._operations: list[OpRecord] = []
        self._definitions: dict[int, OpRecord] = {}
        self._schemas: dict[DefinitionKey, OpSchema[object]] = {}
        self._consume(operations=1, bytes=64)

    def _consume(self, *, operations: int = 0, bytes: int = 0) -> None:
        try:
            self._evaluation.consume(operations=operations, bytes=bytes)
        except ResourceLimit:
            self.close()
            raise

    @property
    def context(self) -> Context:
        return self._context

    @property
    def stage(self) -> Stage:
        return self._stage

    def _new_value[T](self, type_: Type[T]) -> Value[T]:
        if not self._open:
            raise ConstructionError("The region builder is closed.")
        if type_.context is not self.context:
            raise ContextMismatch("Value type belongs to another context.")
        self._consume(operations=1, bytes=32)
        value = _value(self._owner, len(self._types), type_)
        self._types.append(type_)
        return value

    def argument[T](self, type_: Type[T]) -> Value[T]:
        self._consume(operations=1, bytes=8)
        value = self._new_value(type_)
        self._arguments.append(value.index)
        return value

    def require_value(self, value: Value[object]) -> None:
        if not self._open:
            raise ConstructionError("The region builder is closed.")
        if type(value) is not Value:
            raise ConstructionError("A region builder requires an issued Value.")
        if value.owner is not self._owner:
            raise ConstructionError("Operand belongs to another region.")
        if not 0 <= value.index < len(self._types) or self._types[value.index] != value.type:
            raise ConstructionError("Operand is not a defined value in this region.")

    def emit[T](
        self,
        schema: OpSchema[T],
        *operands: Value[object],
        attributes: Attributes = (),
        origin: ExpressionOrigin | None = None,
    ) -> Value[T]:
        from naughtynodes.foundation.storage import observe_immutable

        if not self._open:
            raise ConstructionError("The region builder is closed.")
        if schema.result.context is not self.context:
            raise ContextMismatch("Operation belongs to another context.")
        if schema.stage != self.stage:
            raise ContractError("Operation belongs to another IR stage.")
        previous = self._schemas.get(schema.definition)
        if previous is not None and previous != schema:
            raise ContractError("An operation definition cannot change within a region.")
        # Logical records and indices, not Python allocator overhead. Attributes
        # are shared immutable payloads; account for their validation separately.
        self._consume(operations=1 + len(operands), bytes=80 + 8 * len(operands))
        expected_types = schema.operand_types(len(operands))
        try:
            bound_attributes = schema.bind_attributes(attributes, self._evaluation)
            observe_immutable(bound_attributes, self._evaluation)
        except ResourceLimit:
            self.close()
            raise
        for value, expected in zip(operands, expected_types, strict=True):
            self.require_value(value)
            if value.type != expected:
                raise ContractError("Operand type does not match the operation schema.")
        self._schemas.setdefault(schema.definition, schema)
        value = self._new_value(schema.result)
        self._operations.append(
            _op_record(
                schema.definition,
                tuple(v.index for v in operands),
                value.index,
                bound_attributes,
                origin
                or ExpressionOrigin(str(self.stage.definition), str(self._owner), value.index, str(schema.definition)),
            )
        )
        self._definitions[value.index] = self._operations[-1]
        self._evaluation.observe(("region-operation", self._owner, value.index))
        return value

    def definition(self, value: Value[object]) -> tuple[OpSchema[object], tuple[Value[object], ...], Attributes] | None:
        self.require_value(value)
        self._consume(operations=1)
        op = self._definitions.get(value.index)
        if op is None:
            return None
        self._consume(operations=len(op.operands), bytes=32 * len(op.operands))
        return (
            self._schemas[op.definition],
            tuple(_value(self._owner, i, self._types[i]) for i in op.operands),
            op.attributes,
        )

    def close(self) -> None:
        self._open = False
        self._arguments.clear()
        self._types.clear()
        self._operations.clear()
        self._definitions.clear()
        self._schemas.clear()

    def finish(self) -> Region:
        if not self._open:
            raise ConstructionError("The region builder is closed.")
        count = len(self._arguments) + len(self._types) + len(self._operations) + len(self._schemas)
        self._consume(operations=1 + count, bytes=64 + 8 * count)
        self._open = False
        result = object.__new__(Region)
        object.__setattr__(result, "context", self.context)
        object.__setattr__(result, "stage", self.stage)
        object.__setattr__(result, "owner", self._owner)
        object.__setattr__(result, "arguments", tuple(self._arguments))
        object.__setattr__(result, "value_types", tuple(self._types))
        object.__setattr__(result, "operations", tuple(self._operations))
        object.__setattr__(result, "schemas", tuple(self._schemas.values()))
        # Record/table allocation and attribute payloads were charged during construction.
        self._evaluation.observe(("region", self._owner))
        self.close()
        return result


class RegionRewriter:
    """Atomic replacement in a pure typed DAG; no partially rewritten region escapes."""

    def __init__(self, source: Region, evaluation: Evaluation) -> None:
        self._evaluation = evaluation
        source.observe(evaluation)
        evaluation.consume(operations=len(source.schemas), bytes=32 * len(source.schemas))
        if any(not schema.pure for schema in source.schemas):
            raise ContractError("Region rewriting currently requires pure operations.")
        self._source = source
        self._draft = RegionBuilder(source.context, source.stage, evaluation=evaluation)
        self._values: dict[int, Value[object]] = {}
        self._replacements: dict[int, int] = {}
        self._origins: dict[int, ExpressionOrigin] = {}
        self._open = True
        schemas = {schema.definition: schema for schema in source.schemas}
        try:
            for index in source.arguments:
                evaluation.consume(operations=1, bytes=16)
                self._values[index] = self._draft.argument(source.value_types[index])
            for op in source.operations:
                self._origins[op.result] = op.origin
                evaluation.consume(operations=1, bytes=16)
                self._values[op.result] = self._draft.emit(
                    schemas[op.definition],
                    *(self._values[index] for index in op.operands),
                    attributes=op.attributes,
                    origin=op.origin,
                )
        except Exception:
            self._draft.close()
            self._values.clear()
            raise

    @property
    def source(self) -> Region:
        return self._source

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._open = False
        self._draft.close()
        self._values.clear()
        self._replacements.clear()
        self._origins.clear()

    def _consume(self, *, operations: int = 0, bytes: int = 0) -> None:
        try:
            self._evaluation.consume(operations=operations, bytes=bytes)
        except ResourceLimit:
            self._open = False
            self._draft.close()
            self._values.clear()
            self._replacements.clear()
            raise

    def _import[T](self, value: Value[T]) -> Value[T]:
        if not self._open:
            raise ConstructionError("The rewriter is closed.")
        if value.owner is self.source.owner:
            if self.source.value(value.index).type != value.type:
                raise ConstructionError("Invalid source value type.")
            return cast(Value[T], self._values[value.index])
        self._draft.require_value(value)
        return value

    def op[T](self, schema: OpSchema[T], *operands: Value[object], attributes: Attributes = ()) -> Value[T]:
        if not schema.pure:
            raise ContractError("Region rewriting currently requires pure operations.")
        return self._draft.emit(schema, *(self._import(value) for value in operands), attributes=attributes)

    def resolve[T](self, value: Value[T]) -> Value[T]:
        """Read the current replacement without publishing the draft."""
        current = self._import(value)
        seen: set[int] = set()
        while current.index in self._replacements:
            self._consume(operations=1, bytes=8)
            if current.index in seen:
                raise ConstructionError("Cyclic rewrite replacement.")
            seen.add(current.index)
            index = self._replacements[current.index]
            current = _value(current.owner, index, current.type)
        return current

    def definition(self, value: Value[object]) -> tuple[OpSchema[object], tuple[Value[object], ...], Attributes] | None:
        """Inspect a live pure expression, including operations generated in this transaction."""
        return self._draft.definition(self.resolve(value))

    def replace[T](self, old: Value[T], replacement: Value[T]) -> None:
        source, target = self._import(old), self._import(replacement)
        if source.type != target.type:
            raise ContractError("Replacement must preserve the value type.")
        if source.index != target.index:
            self._consume(operations=1, bytes=16)
            self._replacements[source.index] = target.index
            origin = self._origins.get(source.index)
            if origin is not None:
                # Attribute new dependencies too, while preserving origins of shared source nodes.
                # Each generated node is attributed once, including nested macro expansions.
                self._consume(bytes=8)
                pending: list[Value[object]] = [target]
                while pending:
                    current = pending.pop()
                    if current.index in self._origins:
                        continue
                    self._consume(operations=1, bytes=24)
                    self._origins[current.index] = origin
                    definition = self._draft.definition(current)
                    if definition is not None:
                        self._consume(bytes=8 * len(definition[1]))
                        pending.extend(definition[1])

    def commit[T](self, root: Value[T]) -> tuple[Region, Value[T]]:
        region, values = self.commit_many((root,))
        return region, cast(Value[T], values[0])

    def commit_many(self, roots: tuple[Value[object], ...]) -> tuple[Region, tuple[Value[object], ...]]:
        self._consume(operations=len(roots), bytes=8 * len(roots))
        indices = tuple(self._import(root).index for root in roots)
        self._open = False
        draft = self._draft.finish()
        builder = RegionBuilder(draft.context, draft.stage, evaluation=self._evaluation)
        self._evaluation.consume(
            operations=len(draft.schemas) + len(draft.operations),
            bytes=32 * (len(draft.schemas) + len(draft.operations)) + 16 * len(indices),
        )
        schemas = {schema.definition: schema for schema in draft.schemas}
        definitions = {op.result: op for op in draft.operations}
        values = {i: builder.argument(draft.value_types[i]) for i in draft.arguments}
        finished = set(values).difference(self._replacements)
        active: set[int] = set()
        pending = [(index, False) for index in reversed(indices)]
        try:
            while pending:
                self._evaluation.consume(operations=1)
                current, expanded = pending.pop()
                if current in finished:
                    continue
                if expanded:
                    replacement = self._replacements.get(current)
                    if replacement is not None:
                        values[current] = values[replacement]
                    else:
                        op = definitions[current]
                        values[current] = builder.emit(
                            schemas[op.definition],
                            *(values[i] for i in op.operands),
                            attributes=op.attributes,
                            origin=self._origins.get(current, op.origin),
                        )
                    active.remove(current)
                    finished.add(current)
                    continue
                if current in active:
                    raise ConstructionError("Cyclic rewrite replacement.")
                active.add(current)
                pending.append((current, True))
                replacement = self._replacements.get(current)
                dependencies = (replacement,) if replacement is not None else definitions[current].operands
                self._evaluation.consume(bytes=16 * (len(dependencies) + 1))
                pending.extend((i, False) for i in reversed(dependencies))
            results = tuple(values[index] for index in indices)
            if any(result.type != root.type for result, root in zip(results, roots, strict=True)):
                raise ContractError("Rewritten root changed type.")
            return builder.finish(), results
        finally:
            builder.close()


type _Expansion = tuple[DefinitionKey, tuple[int, ...], AttributeKey]


def legalize_region(
    source: Region,
    roots: tuple[Value[object], ...],
    evaluation: Evaluation,
    *,
    legal: Callable[[OpSchema[object]], bool],
    expand: Callable[
        [RegionRewriter, OpSchema[object], tuple[Value[object], ...], Attributes, Evaluation], Value[object]
    ],
) -> tuple[Region, tuple[Value[object], ...]]:
    """Normalize a pure DAG to a consumer's legal set, including generated expressions.

    Construction stays in the source stage. The caller owns the meaning and
    exact schemas of its rules; this mechanism owns traversal, cycle detection,
    resource accounting and atomic publication of the completed roots.
    """
    for root in roots:
        source.require_value(root)
    with RegionRewriter(source, evaluation) as rewriter:
        evaluation.consume(bytes=40 * len(roots), operations=len(roots))
        pending: list[tuple[Value[object], bool, tuple[_Expansion, ...]]] = [(v, False, ()) for v in roots]
        finished: set[int] = set()
        active: set[int] = set()
        while pending:
            evaluation.consume(operations=1)
            value, expanded, ancestors = pending.pop()
            value = rewriter.resolve(value)
            if value.index in finished:
                continue
            definition = rewriter.definition(value)
            if definition is None:
                finished.add(value.index)
                continue
            schema, args, attributes = definition
            if not expanded:
                if value.index in active:
                    raise ConstructionError("Cyclic expression replacement.")
                active.add(value.index)
                evaluation.consume(bytes=32 * (len(args) + 1))
                pending.append((value, True, ancestors))
                pending.extend((arg, False, ancestors) for arg in reversed(args))
                continue
            active.remove(value.index)
            if legal(schema):
                finished.add(value.index)
                continue
            arguments = tuple(rewriter.resolve(arg) for arg in args)
            key = attribute_key(attributes, evaluation)
            evaluation.consume(
                operations=1 + len(args) + sum(1 + len(a[1]) + len(a[2]) for a in ancestors),
                bytes=48 + 8 * len(args),
            )
            problem: _Expansion = schema.definition, tuple(arg.index for arg in arguments), key
            if problem in ancestors:
                raise MissingImplementation(f"Cyclic normalization through {schema.definition}.")
            replacement = expand(rewriter, schema, arguments, attributes, evaluation)
            rewriter.replace(value, replacement)
            evaluation.consume(bytes=32 + 8 * (len(ancestors) + 1))
            pending.append((replacement, False, (*ancestors, problem)))
        region, values = rewriter.commit_many(roots)
    if any(not legal(schema) for schema in region.schemas):
        raise MissingImplementation("Normalization did not produce the legal operation set.")
    return region, values
