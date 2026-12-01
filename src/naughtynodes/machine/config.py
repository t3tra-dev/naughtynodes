"""Machine-stage pure expressions over typed configuration fields."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import cast

from naughtynodes.algebra.output_monoids import Word, WordValue, symbols_of, word_type
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, InputDomain, ScalarEncoding, ScalarKind
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, OpSchema, RegionBuilder, Type, Value
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContractError,
    Diagnostic,
    DiagnosticError,
    MissingImplementation,
    Undefined,
)
from naughtynodes.foundation.ir import (
    Attribute,
    AttributeKey,
    Attributes,
    Region,
    RegionRewriter,
    attribute,
    attribute_key,
)
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.foundation.storage import observe_immutable
from naughtynodes.machine.repr import STAGE

INTEGER, BOOLEAN, FIELD, EVENT_IS, AT_END, ADD, SUBTRACT, LESS, EQUAL, BOTH, EITHER, NOT = (
    DefinitionKey("naughtynodes.machine.config", name)
    for name in (
        "integer",
        "boolean",
        "field",
        "event-is",
        "at-end",
        "add",
        "subtract",
        "less",
        "equal",
        "and",
        "or",
        "not",
    )
)


BOOL_FIELD, TYPED_FIELD, SYMBOL_VALUE, INPUT_VALUE, SYMBOL_EQUAL = (
    DefinitionKey("naughtynodes.machine.config", name)
    for name in ("boolean-field", "typed-field", "symbol-value", "input-value", "symbol-equal")
)

WORD_EMPTY, WORD_SINGLE, WORD_CONCAT = (
    DefinitionKey("naughtynodes.machine.config", name) for name in ("word-empty", "word-single", "word-concat")
)


@dataclass(frozen=True, slots=True)
class ConfigField[T]:
    name: str
    type: Type[T]

    @staticmethod
    def boolean(name: str, context: Context) -> ConfigField[bool]:
        return ConfigField(name, expression_types(context)[1])

    @staticmethod
    def natural(name: str, context: Context) -> ConfigField[int]:
        return ConfigField(name, expression_types(context)[0])


@dataclass(frozen=True, slots=True)
class ValueEncoding:
    """An immutable config value domain with an explicit semantic identity.

    Equal keys promise interchangeability in every guard, update and observation.
    The host pins that promise with the expression definitions. Membership and
    key production charge their own work; common ownership and structural key
    construction are charged here. Python value equality is never used for keys.
    No scalar representation, cardinality or enumeration is implied.
    """

    domain: Type[object]
    validate: Callable[[object, Evaluation], bool]
    key: Callable[[object, Evaluation], Attribute] = field(kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.validate, PureFunction):
            object.__setattr__(self, "validate", PureFunction(self.validate))
        if not isinstance(self.key, PureFunction):
            object.__setattr__(self, "key", PureFunction(self.key))

    def contains(self, value: object, evaluation: Evaluation | None = None) -> bool:
        request = Evaluation() if evaluation is None else evaluation
        request.consume(operations=1)
        valid = self.validate(value, request)
        if type(valid) is not bool:
            raise ContractError("Config value validation must return a Boolean.")
        if valid:
            observe_immutable(value, request)
        return valid

    def identity(self, value: object, evaluation: Evaluation) -> AttributeKey:
        if not self.contains(value, evaluation):
            raise ContractError("Config identity requires a value in its declared domain.")
        evaluation.consume(operations=1)
        return attribute_key(self.key(value, evaluation), evaluation)


@dataclass(frozen=True, slots=True, init=False)
class WordEncoding(ValueEncoding):
    """Intrinsic word representation, owned by the program's scalar binding."""

    symbols: ScalarEncoding

    def __init__(self, encoding: ScalarEncoding) -> None:
        def validate(value: object, evaluation: Evaluation) -> bool:
            evaluation.consume(operations=1)
            return isinstance(value, Word) and value.encoding == encoding

        def key(value: object, _evaluation: Evaluation) -> Attribute:
            if not isinstance(value, Word):
                raise ContractError("Word identity requires a word in the declared representation.")
            return value.indices

        super(WordEncoding, self).__init__(word_type(encoding.domain), validate, key=key)
        object.__setattr__(self, "symbols", encoding)


def field_types(domain: Type[object], fields: tuple[str | ConfigField[object], ...]) -> tuple[Type[object], ...]:
    integer, _ = expression_types(domain.context)
    result = tuple(integer if isinstance(f, str) else f.type for f in fields)
    if any(t.context is not domain.context for t in result):
        raise ContractError("Config field types must share the input context.")
    return result


@dataclass(frozen=True, slots=True)
class Interval:
    low: int | None
    high: int | None

    def __post_init__(self) -> None:
        if any(v is not None and type(v) is not int for v in (self.low, self.high)) or (
            self.low is not None and self.high is not None and self.high < self.low
        ):
            raise ContractError("Invalid integer interval.")

    def contains(self, value: int) -> bool:
        return (self.low is None or self.low <= value) and (self.high is None or value <= self.high)


type AbstractValue = Interval | frozenset[bool]


@dataclass(frozen=True, slots=True)
class ConfigRule:
    """A pure Machine declaration with independently optional implementations."""

    schema: OpSchema[object]
    evaluate: Callable[[tuple[object, ...], Attributes, Evaluation], object] | None = None
    abstract: Callable[[tuple[AbstractValue, ...], Attributes, Evaluation], AbstractValue] | None = None
    normalize: Callable[[RegionRewriter, tuple[Value[object], ...], Attributes, Evaluation], Value[object]] | None = (
        None
    )

    # Totality permits compile-time evaluation. Purity alone permits only demand-driven sharing.
    total: bool = False

    def compute(self, args: tuple[object, ...], attributes: Attributes, evaluation: Evaluation) -> object:
        """Invoke the same partiality/contract boundary during execution and constant folding."""
        if self.evaluate is None:
            raise MissingImplementation(f"No evaluation rule for config expression {self.schema.definition}.")
        try:
            return self.evaluate(args, attributes, evaluation)
        except Undefined as error:
            if not self.total or error.diagnostic.cleanup_failed:
                raise
            message = f"Total config expression {self.schema.definition} became undefined: {error}"
            raise ContractError(message, diagnostic=error.diagnostic) from error
        except DiagnosticError:
            raise
        except Exception as error:
            message = f"Config expression {self.schema.definition} failed: {error}"
            raise ContractError(message, diagnostic=Diagnostic("config-contract", message)) from error

    def __post_init__(self) -> None:
        if type(self.total) is not bool:
            raise ContractError("Config totality must be an explicit Boolean declaration.")
        if expression_kind(self.schema.definition) != self.schema.definition:
            raise ContractError("Parameterized symbol definitions are reserved for the config primitives.")
        if self.evaluate is not None and not isinstance(self.evaluate, PureFunction):
            object.__setattr__(self, "evaluate", PureFunction(self.evaluate))
        if self.abstract is not None and not isinstance(self.abstract, PureFunction):
            object.__setattr__(self, "abstract", PureFunction(self.abstract))
        if self.normalize is not None and not isinstance(self.normalize, PureFunction):
            object.__setattr__(self, "normalize", PureFunction(self.normalize))
        if self.schema.stage != STAGE or not self.schema.pure:
            raise ContractError("Config rules require pure Machine-stage expressions.")


def rule_schemas(
    context: Context,
    rules: tuple[ConfigRule, ...],
    domain: Type[object] | None = None,
    domains: tuple[Type[object], ...] = (),
    values: tuple[Type[object], ...] = (),
) -> dict[DefinitionKey, OpSchema[object]]:
    schemas = expression_schemas(context, domain, domains, values)
    if type(rules) is not tuple:
        raise ContractError("Expression rules must be an immutable tuple.")
    for rule in rules:
        schema = rule.schema
        if schema.result.context is not context or schema.definition in schemas:
            raise ContractError("Config expression rules must be unique and belong to this context.")
        types = (*expression_types(context), domain, *domains, *values)
        if any(t not in types for t in schema.types):
            raise ContractError("Config expression types must have a representation in this program.")
        schemas[schema.definition] = schema
    return schemas


def expression_types(context: Context) -> tuple[Type[int], Type[bool]]:
    return (
        context.intern_type(DefinitionKey("naughtynodes", "integer"), int),
        context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool),
    )


def expression_encoding(
    type_: Type[object], inputs: ScalarEncoding, domains: tuple[ScalarEncoding | ValueEncoding, ...] = ()
) -> ScalarEncoding | ValueEncoding:
    """Bind a nominal semantic type to its interpreter representation and value domain."""
    integer, boolean = expression_types(inputs.domain.context)
    for binding in (inputs, *domains):
        if type_ == binding.domain:
            return binding
    if type_ == integer:
        return ScalarEncoding(integer, interpretation=CANONICAL_SCALAR)
    if type_ == boolean:
        return ScalarEncoding(boolean, 0, 1, ScalarKind.BOOLEAN, interpretation=CANONICAL_SCALAR)
    raise ContractError("No config value representation for this semantic type.")


def symbol_key(key: DefinitionKey, domain: Type[object]) -> DefinitionKey:
    """Monomorphic definitions of the three domain-polymorphic Machine primitives."""
    return DefinitionKey(key.namespace, f"{key.name}[{domain.identity}]")


def expression_kind(key: DefinitionKey) -> DefinitionKey:
    for primitive in (TYPED_FIELD, SYMBOL_VALUE, SYMBOL_EQUAL, WORD_EMPTY, WORD_SINGLE, WORD_CONCAT):
        if key.namespace == primitive.namespace and key.name.startswith(primitive.name + "["):
            return primitive
    return key


def expression_schemas(
    context: Context,
    domain: Type[object] | None = None,
    domains: tuple[Type[object], ...] = (),
    values: tuple[Type[object], ...] = (),
) -> dict[DefinitionKey, OpSchema[object]]:
    integer, boolean = expression_types(context)
    schemas: dict[DefinitionKey, OpSchema[object]] = {
        op.definition: op
        for op in (
            OpSchema(INTEGER, (), integer, stage=STAGE, attributes=(("value", int),)),
            OpSchema(BOOLEAN, (), boolean, stage=STAGE, attributes=(("value", bool),)),
            OpSchema(FIELD, (), integer, stage=STAGE, attributes=(("index", int),)),
            OpSchema(BOOL_FIELD, (), boolean, stage=STAGE, attributes=(("index", int),)),
            OpSchema(EVENT_IS, (), boolean, stage=STAGE, attributes=(("value", int),)),
            OpSchema(AT_END, (), boolean, stage=STAGE),
            OpSchema(ADD, (integer, integer), integer, stage=STAGE),
            OpSchema(SUBTRACT, (integer, integer), integer, stage=STAGE),
            OpSchema(LESS, (integer, integer), boolean, stage=STAGE),
            OpSchema(EQUAL, (integer, integer), boolean, stage=STAGE),
            OpSchema(BOTH, (boolean, boolean), boolean, stage=STAGE),
            OpSchema(EITHER, (boolean, boolean), boolean, stage=STAGE),
            OpSchema(NOT, (boolean,), boolean, stage=STAGE),
        )
    }

    for symbol_type in dict.fromkeys((() if domain is None else (domain,)) + domains):
        word = word_type(symbol_type)
        for schema in (
            OpSchema(symbol_key(TYPED_FIELD, symbol_type), (), symbol_type, stage=STAGE, attributes=(("index", int),)),
            OpSchema(symbol_key(SYMBOL_VALUE, symbol_type), (), symbol_type, stage=STAGE, attributes=(("value", int),)),
            OpSchema(symbol_key(SYMBOL_EQUAL, symbol_type), (symbol_type, symbol_type), boolean, stage=STAGE),
            OpSchema(symbol_key(WORD_EMPTY, word), (), word, stage=STAGE),
            OpSchema(symbol_key(WORD_SINGLE, word), (symbol_type,), word, stage=STAGE),
            OpSchema(symbol_key(WORD_CONCAT, word), (word, word), word, stage=STAGE),
        ):
            schemas[schema.definition] = schema
    for value_type in values:
        schema = OpSchema(
            symbol_key(TYPED_FIELD, value_type), (), value_type, stage=STAGE, attributes=(("index", int),)
        )
        schemas[schema.definition] = schema
    if domain is not None:
        schemas[INPUT_VALUE] = OpSchema(INPUT_VALUE, (), domain, stage=STAGE, attributes=(("value", int),))
    return schemas


class ExpressionValues:
    """A demand-driven, nonrecursive evaluation of roots in one old config.

    Each demanded Op evaluates all its operands (including Boolean operators).
    Unused roots and updates of unselected rules are never evaluated.
    """

    def __init__(
        self,
        region: Region,
        fields: tuple[object, ...],
        event: int | None,
        evaluation: Evaluation,
        rules: tuple[ConfigRule, ...],
        encoding: ScalarEncoding,
        domains: tuple[ScalarEncoding | ValueEncoding, ...] = (),
    ) -> None:
        evaluation.consume(bytes=64 + 32 * len(rules), operations=len(rules))
        self.region, self.fields, self.event = region, fields, event
        self.evaluation, self.encoding, self.domains = evaluation, encoding, domains
        self.extensions = {rule.schema.definition: rule for rule in rules}
        self.values: dict[int, object] = {}
        self.site: dict[str, str] = {}

    def locate(self, **site: int | str | None) -> None:
        for name, value in site.items():
            if value is None:
                self.site.pop(name, None)
            else:
                self.site[name] = str(value)

    def diagnostic(self, root: int, message: str, code: str = "config-contract") -> Diagnostic:
        origin = self.region.operations[root].origin
        return Diagnostic(
            code,
            message,
            tuple(self.site.items())
            + (
                ("stage", origin.stage),
                ("region", origin.region),
                ("expression", str(origin.expression)),
                ("op", origin.operation),
            ),
        )

    def __getitem__(self, root: int) -> object:
        index = root
        try:
            self.evaluation.consume(bytes=8)
            pending = [root]
            while pending:
                index = pending[-1]
                if index in self.values:
                    pending.pop()
                    continue
                op = self.region.operations[index]
                missing = next((i for i in op.operands if i not in self.values), None)
                if missing is not None:
                    self.evaluation.consume(operations=1, bytes=8)
                    pending.append(missing)
                    continue
                self.evaluation.consume(operations=1, bytes=40 + 8 * len(op.operands))
                self.values[index] = self._compute(index)
                pending.pop()
            return self.values[root]
        except DiagnosticError as error:
            site = self.diagnostic(index, str(error), error.diagnostic.code)
            diagnostic = error.diagnostic.with_context(**dict(site.details))
            raise type(error)(str(error), diagnostic=diagnostic) from error

    def integer(self, root: int) -> int:
        value = self[root]
        if type(value) is not int:
            raise ContractError("An integer-valued expression is required here.")
        return value

    def _compute(self, index: int) -> object:
        op = self.region.operations[index]
        args = tuple(self.values[i] for i in op.operands)
        key = expression_kind(op.definition)
        value: object
        if key == INTEGER:
            value = op.attributes[0][1]
            assert type(value) is int
        elif key == BOOLEAN:
            value = op.attributes[0][1]
            assert type(value) is bool
        elif key in (FIELD, BOOL_FIELD, TYPED_FIELD):
            value = self.fields[attribute(op.attributes, 0, int)]
        elif key == SYMBOL_VALUE:
            value = attribute(op.attributes, 0, int)
        elif key == INPUT_VALUE:
            value = attribute(op.attributes, 0, int) if self.event is None else self.event
        elif key == EVENT_IS:
            value = self.event is not None and self.event == op.attributes[0][1]
        elif key == AT_END:
            value = self.event is None
        elif key in (ADD, SUBTRACT, LESS, EQUAL, SYMBOL_EQUAL):
            left, right = args
            if type(left) is not int or type(right) is not int:
                raise ContractError("Integer operations require integer representation operands.")
            integer_work(left, right, self.evaluation, allocate=key in (ADD, SUBTRACT))
            if key == ADD:
                value = left + right
            elif key == SUBTRACT:
                value = left - right
            elif key == LESS:
                value = left < right
            else:
                value = left == right
        elif key == BOTH:
            value = bool(args[0]) and bool(args[1])
        elif key == EITHER:
            value = bool(args[0]) or bool(args[1])
        elif key == NOT:
            value = not args[0]
        elif key in (WORD_EMPTY, WORD_SINGLE, WORD_CONCAT):
            domain = symbols_of(self.region.value_types[op.result])
            representation = expression_encoding(domain, self.encoding, self.domains)
            assert isinstance(representation, ScalarEncoding)
            if key == WORD_EMPTY:
                indices: tuple[int, ...] = ()
            elif key == WORD_SINGLE:
                symbol = args[0]
                if type(symbol) is not int:
                    raise ContractError("Word symbols require integer representation values.")
                indices = (symbol,)
            else:
                first, second = args
                if not isinstance(first, Word) or not isinstance(second, Word):
                    raise ContractError("Word concatenation requires word representation operands.")
                if first.encoding != representation or second.encoding != representation:
                    raise ContractError("Word concatenation requires the program's symbol interpretation.")
                size = len(first.indices) + len(second.indices)
                self.evaluation.consume(operations=size, bytes=8 * size)
                indices = first.indices + second.indices
            self.evaluation.consume(operations=1 + len(indices), bytes=48 + 8 * len(indices))
            value = Word(domain, indices, encoding=representation)
        else:
            rule = self.extensions.get(op.definition)
            if rule is None:
                raise MissingImplementation(f"No evaluation rule for config expression {key}.")
            value = rule.compute(args, op.attributes, self.evaluation)
            representation = expression_encoding(rule.schema.result, self.encoding, self.domains)
            self.evaluation.consume(operations=1)
            if not (
                representation.contains(value, self.evaluation)
                if isinstance(representation, ValueEncoding)
                else representation.contains(value)
            ):
                raise ContractError("Config expression evaluator returned a value outside its representation domain.")
        return value


def integer_work(left: int, right: int, evaluation: Evaluation, *, allocate: bool = False) -> None:
    """Conservative limb work and result storage; resident operands are accounted by their owner."""
    limbs = max(1, (max(left.bit_length(), right.bit_length()) + 31) // 32)
    evaluation.consume(operations=limbs, bytes=4 * (limbs + 1) if allocate else 0)


class ConfigExpressions[S: Hashable]:
    def __init__(
        self,
        domain: InputDomain[S],
        *,
        rules: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
    ) -> None:
        self.input_domain = domain
        self._open = True
        self._region = RegionBuilder(domain.context, STAGE)
        self._integer, self._boolean = expression_types(domain.context)
        self.expression_rules = rules
        self.domains: dict[Type[object], InputDomain[Hashable]] = {}
        for item in (cast(InputDomain[Hashable], domain), *domains):
            previous = self.domains.get(item.type)
            if previous is not None and previous.encoding != item.encoding:
                raise ContractError("Conflicting scalar representations for one semantic type.")
            self.domains[item.type] = item
        if any(item.context is not domain.context for item in self.domains.values()):
            raise ContractError("Scalar bindings must share one context.")
        types = tuple(v.domain for v in values)
        words = tuple(WordEncoding(item.encoding) for item in self.domains.values())
        if (
            type(values) is not tuple
            or len(set(types)) != len(types)
            or any(
                t.context is not domain.context
                or t in (*self.domains, self._integer, self._boolean, *(word.domain for word in words))
                for t in types
            )
        ):
            raise ContractError("Config value bindings must be distinct types in the program context.")
        self.value_encodings = (*words, *values)
        self._schemas = rule_schemas(
            domain.context, rules, domain.type, tuple(self.domains), tuple(v.domain for v in self.value_encodings)
        )

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The config expression builder is closed.")

    def _emit[T](
        self, key: DefinitionKey, result: Type[T], *values: Value[object], literal: int | bool | None = None
    ) -> Value[T]:
        self._require_open()
        kind = key
        if key in (TYPED_FIELD, SYMBOL_VALUE, SYMBOL_EQUAL, WORD_EMPTY, WORD_SINGLE, WORD_CONCAT):
            key = symbol_key(key, values[0].type if key == SYMBOL_EQUAL else result)
        schema = self._schemas[key]
        assert schema.result == result
        attributes = (
            ()
            if literal is None
            else (
                (
                    "index" if kind in (FIELD, BOOL_FIELD, TYPED_FIELD) else "value",
                    literal,
                ),
            )
        )
        return self._region.emit(cast(OpSchema[T], schema), *values, attributes=attributes)

    def expression[T](self, schema: OpSchema[T], *values: Value[object], attributes: Attributes = ()) -> Value[T]:
        self._require_open()
        if self._schemas.get(schema.definition) != schema:
            raise ConstructionError("Config expression has no registered semantics.")
        return self._region.emit(schema, *values, attributes=attributes)

    def integer(self, value: int) -> Value[int]:
        return self._emit(INTEGER, self._integer, literal=value)

    def boolean(self, value: bool) -> Value[bool]:
        return self._emit(BOOLEAN, self._boolean, literal=value)

    def symbol(self, value: S) -> Value[bool]:
        return self._emit(EVENT_IS, self._boolean, literal=self.input_domain.encode(value, Evaluation()))

    def symbol_value(self, value: S) -> Value[S]:
        return self._emit(SYMBOL_VALUE, self.input_domain.type, literal=self.input_domain.encode(value, Evaluation()))

    def value[T: Hashable](self, domain: InputDomain[T], value: T) -> Value[T]:
        if domain.type not in self.domains or self.domains[domain.type].encoding != domain.encoding:
            raise ConstructionError("Value domain has no binding in this config program.")
        return self._emit(SYMBOL_VALUE, domain.type, literal=domain.encode(value, Evaluation()))

    def input_value(self, *, at_end: S) -> Value[S]:
        """Read the current input symbol, with an explicit value at the true input end."""
        return self._emit(INPUT_VALUE, self.input_domain.type, literal=self.input_domain.encode(at_end, Evaluation()))

    def same_symbol[T: Hashable](self, left: Value[T], right: Value[T]) -> Value[bool]:
        if left.type not in self.domains:
            raise ContractError("Symbol comparison requires a bound scalar domain.")
        return self._emit(SYMBOL_EQUAL, self._boolean, left, right)

    def empty_word(self, domain: Type[object]) -> Value[WordValue]:
        if domain not in self.domains:
            raise ContractError("Word symbols require a bound scalar domain.")
        return self._emit(WORD_EMPTY, word_type(domain))

    def singleton(self, value: Value[object]) -> Value[WordValue]:
        if value.type not in self.domains:
            raise ContractError("Word symbols require a bound scalar domain.")
        return self._emit(WORD_SINGLE, word_type(value.type), value)

    def concat(self, left: Value[WordValue], right: Value[WordValue]) -> Value[WordValue]:
        if symbols_of(left.type) not in self.domains:
            raise ContractError("Word concatenation requires a bound symbol domain.")
        return self._emit(WORD_CONCAT, left.type, left, right)

    def at_end(self) -> Value[bool]:
        return self._emit(AT_END, self._boolean)

    def add(self, left: Value[int], right: Value[int]) -> Value[int]:
        return self._emit(ADD, self._integer, left, right)

    def subtract(self, left: Value[int], right: Value[int]) -> Value[int]:
        return self._emit(SUBTRACT, self._integer, left, right)

    def less(self, left: Value[int], right: Value[int]) -> Value[bool]:
        return self._emit(LESS, self._boolean, left, right)

    def equal(self, left: Value[int], right: Value[int]) -> Value[bool]:
        return self._emit(EQUAL, self._boolean, left, right)

    def both(self, left: Value[bool], right: Value[bool]) -> Value[bool]:
        return self._emit(BOTH, self._boolean, left, right)

    def either(self, left: Value[bool], right: Value[bool]) -> Value[bool]:
        return self._emit(EITHER, self._boolean, left, right)

    def negate(self, value: Value[bool]) -> Value[bool]:
        return self._emit(NOT, self._boolean, value)
