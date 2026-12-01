"""Typed fields and a pure config transition program, independent of observations."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Self, cast, overload
from uuid import UUID, uuid4

from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.algebra.symbol_spaces import InputDomain, ScalarEncoding, ScalarKind
from naughtynodes.foundation import DefinitionKey, Evaluation, Type, Value
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, MissingImplementation, Undefined
from naughtynodes.foundation.ir import AttributeKey, Region, attribute, attribute_key
from naughtynodes.machine.config import (
    BOOL_FIELD,
    BOOLEAN,
    EVENT_IS,
    FIELD,
    INPUT_VALUE,
    SYMBOL_VALUE,
    TYPED_FIELD,
    ConfigExpressions,
    ConfigField,
    ConfigRule,
    ExpressionValues,
    ValueEncoding,
    WordEncoding,
    expression_encoding,
    expression_kind,
    expression_types,
    field_types,
    rule_schemas,
)
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.transition import Consumption

type ConfigKey = tuple[int, tuple[AttributeKey, ...]]


@dataclass(frozen=True, slots=True)
class ControlLocation:
    owner: UUID
    index: int


@dataclass(frozen=True, slots=True)
class ConfigStep:
    source: int
    target: int
    guard: Value[bool]
    updates: tuple[Value[object], ...]
    consumption: Consumption


@dataclass(frozen=True, slots=True)
class GuardedRoots:
    """A condition and expressions demanded only when it succeeds; None means no candidate."""

    condition: Value[bool] | None
    values: tuple[Value[object], ...] = ()

    def enabled(self, program: ConfigProgram) -> bool:
        if self.condition is None:
            return False
        program.region.require_value(self.condition)
        op = program.region.operations[self.condition.index]
        return not (op.definition == BOOLEAN and op.attributes == (("value", False),))

    def required(self, program: ConfigProgram) -> tuple[Value[object], ...]:
        return (self.condition, *self.values) if self.condition is not None and self.enabled(program) else ()


@dataclass(frozen=True, slots=True)
class ConfigProgram:
    domain: Type[object]
    fields: tuple[str, ...]
    locations: int
    initial: RegisterConfig
    region: Region
    rules: tuple[ConfigStep, ...]
    expressions: tuple[ConfigRule, ...] = ()
    field_types: tuple[Type[object], ...] = field(kw_only=True)
    encoding: ScalarEncoding = field(kw_only=True)
    bindings: tuple[ScalarEncoding | ValueEncoding, ...] = field(default=(), kw_only=True)
    identity: UUID = field(default_factory=uuid4, init=False)
    # Construction facts about demand, independent of reachability and totality.
    live_rules: tuple[int, ...] = field(init=False, repr=False)
    _implemented: tuple[bool, ...] = field(init=False, repr=False)
    evaluable: bool = field(init=False, repr=False)
    scalar_only: bool = field(init=False, repr=False)

    def can_evaluate(self, roots: tuple[Value[object], ...]) -> bool:
        """Check implementation availability for exactly these expression dependencies."""
        for root in roots:
            self.region.require_value(root)
        return all(self._implemented[root.index] for root in roots)

    def require_total_expressions(self, roots: Iterable[Value[object]], evaluation: Evaluation) -> None:
        """Require implemented, total expressions on valid old configs, without inferring update closure.

        Core expressions are total in their represented types. Extension totality
        is the pinned rule's execution contract; a violation remains fatal. This
        checks only demanded dependencies and issues no property evidence.
        """
        evaluation.consume(operations=len(self.expressions), bytes=64 + 32 * len(self.expressions))
        rules = {rule.schema.definition: rule for rule in self.expressions}
        pending: list[int] = []
        for root in roots:
            evaluation.consume(operations=1, bytes=8)
            self.region.require_value(root)
            pending.append(root.index)
        seen: set[int] = set()
        while pending:
            index = pending.pop()
            evaluation.consume(operations=1)
            if index in seen:
                continue
            op = self.region.operations[index]
            rule = rules.get(op.definition)
            if rule is not None and (not rule.total or rule.evaluate is None):
                raise MissingImplementation(f"Config consumers require total implemented expressions: {op.definition}.")
            evaluation.consume(bytes=32 + 8 * len(op.operands))
            seen.add(index)
            pending.extend(op.operands)

    def prune_rules(self, evaluation: Evaluation) -> ConfigProgram:
        """Remove literal-false guards, without evaluating any extension or update."""
        if len(self.live_rules) == len(self.rules):
            return self
        evaluation.consume(operations=len(self.rules), bytes=64 + 8 * len(self.live_rules))
        return replace(self, rules=tuple(self.rules[i] for i in self.live_rules))

    @property
    def config_types(self) -> tuple[Type[object], ...]:
        integer, _ = expression_types(self.domain.context)
        natural = self.domain.context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
        return tuple(natural if t == integer else t for t in self.field_types)

    def valid_values(self, values: tuple[object, ...]) -> bool:
        return len(values) == len(self.fields) and all(self.valid_field(i, v) for i, v in enumerate(values))

    def valid_field(self, index: int, value: object, evaluation: Evaluation | None = None) -> bool:
        integer, boolean = expression_types(self.domain.context)
        type_ = self.field_types[index]
        binding = self.representation(type_)
        if isinstance(binding, ValueEncoding):
            return binding.contains(value, evaluation)
        return (
            type(value) is bool
            if type_ == boolean
            else type(value) is int and value >= 0
            if type_ == integer
            else binding.contains(value)
        )

    def update(self, rule: int, values: ExpressionValues) -> tuple[object, ...]:
        """Simultaneous updates demand their roots in the same old config."""
        updated: list[object] = []
        for index, root in enumerate(self.rules[rule].updates):
            values.locate(rule=rule, field=index, field_name=self.fields[index])
            value = values[root.index]
            if not self.valid_field(index, value, values.evaluation):
                message = "Config update is outside its field domain (negative or ill-typed configuration)."
                raise Undefined(message, diagnostic=values.diagnostic(root.index, message, "field-domain"))
            updated.append(value)
        values.locate(field=None, field_name=None)
        return tuple(updated)

    def representation(self, type_: Type[object]) -> ScalarEncoding | ValueEncoding:
        return expression_encoding(type_, self.encoding, self.bindings)

    def key(self, config: RegisterConfig, evaluation: Evaluation) -> ConfigKey:
        """Identity within this program's fixed field representations, independent of Python value equality."""
        evaluation.consume(operations=1, bytes=32 + 8 * len(self.fields))
        if type(config.location) is not int or not 0 <= config.location < self.locations:
            raise ContractError("Config identity requires a declared control location.")
        if type(config.values) is not tuple or len(config.values) != len(self.fields):
            raise ContractError("Config identity requires exactly the declared fields.")
        keys: list[AttributeKey] = []
        for i, value in enumerate(config.values):
            binding = self.representation(self.field_types[i])
            if isinstance(binding, ValueEncoding):
                keys.append(binding.identity(value, evaluation))
            else:
                if (type(value) is not int and type(value) is not bool) or not self.valid_field(i, value, evaluation):
                    raise ContractError("Config identity requires values in their declared fields.")
                keys.append(attribute_key(value, evaluation))
        return config.location, tuple(keys)

    def scalar(self, type_: Type[object]) -> ScalarEncoding:
        binding = self.representation(type_)
        if not isinstance(binding, ScalarEncoding):
            raise MissingImplementation("This config consumer requires scalar value representations.")
        return binding

    def require_scalars(self) -> None:
        if not self.scalar_only:
            raise MissingImplementation("This config consumer requires scalar value representations.")

    @property
    def scalar_initial(self) -> tuple[int | bool, ...]:
        self.require_scalars()
        return cast(tuple[int | bool, ...], self.initial.values)

    @property
    def domains(self) -> tuple[Type[object], ...]:
        return tuple(binding.domain for binding in self.bindings if isinstance(binding, ScalarEncoding))

    @property
    def value_types(self) -> tuple[Type[object], ...]:
        return tuple(binding.domain for binding in self.bindings if isinstance(binding, ValueEncoding))

    def __post_init__(self) -> None:
        self.encoding.require_complete()
        if self.encoding.kind is not ScalarKind.INTEGER or self.encoding.domain != self.domain:
            raise ContractError("Config input representation must match its domain.")
        types = self.domains + self.value_types
        if type(self.bindings) is not tuple or len(set(types)) != len(types):
            raise ContractError("Config value bindings must be immutable and unique.")
        integer, boolean = expression_types(self.domain.context)
        for binding in self.bindings:
            if binding.domain in (self.domain, integer, boolean) or binding.domain.context is not self.domain.context:
                raise ContractError("Invalid config value binding.")
            if isinstance(binding, ScalarEncoding):
                binding.require_complete()
                if binding.kind is not ScalarKind.INTEGER:
                    raise ContractError("Invalid scalar domain binding.")
            else:
                for scalar in (self.encoding, *(v for v in self.bindings if isinstance(v, ScalarEncoding))):
                    if binding.domain == word_type(scalar.domain) and not (
                        type(binding) is WordEncoding and binding.symbols == scalar
                    ):
                        raise ContractError("Word representation bindings are intrinsic to their scalar domain.")
        for kind in self.field_types:
            self.representation(kind)
        if len(self.field_types) != len(self.fields):
            raise ContractError("Config field type arity does not match.")
        field_types(self.domain, tuple(ConfigField(n, t) for n, t in zip(self.fields, self.field_types, strict=True)))
        if (
            type(self.fields) is not tuple
            or len(set(self.fields)) != len(self.fields)
            or any(type(name) is not str or not name for name in self.fields)
        ):
            raise ContractError("Config fields must have distinct, nonempty names.")
        if (
            self.region.stage != STAGE
            or self.region.context is not self.domain.context
            or self.region.arguments
            or type(self.locations) is not int
            or self.locations < 1
            or type(self.initial.location) is not int
            or not 0 <= self.initial.location < self.locations
            or type(self.initial.values) is not tuple
            or len(self.initial.values) != len(self.fields)
            or not self.valid_values(self.initial.values)
            or type(self.rules) is not tuple
        ):
            raise ContractError("Invalid register config, control graph, or expression scope.")
        schemas = rule_schemas(self.domain.context, self.expressions, self.domain, self.domains, self.value_types)
        if any(schemas.get(op.definition) != op for op in self.region.schemas):
            raise ContractError("Unknown register expression semantics.")
        for op in self.region.operations:
            kind = expression_kind(op.definition)
            if kind in (FIELD, BOOL_FIELD, TYPED_FIELD, EVENT_IS, SYMBOL_VALUE, INPUT_VALUE):
                index = attribute(op.attributes, 0, int)
                if not (
                    0 <= index < len(self.fields)
                    if kind in (FIELD, BOOL_FIELD, TYPED_FIELD)
                    else self.representation(self.region.value_types[op.result]).contains(index)
                    if kind == SYMBOL_VALUE
                    else self.encoding.contains(index)
                ):
                    raise ContractError("Expression field or event index is out of range.")
                if (
                    kind in (FIELD, BOOL_FIELD, TYPED_FIELD)
                    and self.region.value_types[op.result] != self.field_types[index]
                ):
                    raise ContractError("Field read type does not match its config field.")
        for rule in self.rules:
            if (
                type(rule.source) is not int
                or type(rule.target) is not int
                or not 0 <= rule.source < self.locations
                or not 0 <= rule.target < self.locations
                or type(rule.updates) is not tuple
                or len(rule.updates) != len(self.fields)
                or not isinstance(cast(object, rule.consumption), Consumption)
            ):
                raise ContractError("Invalid register transition references or update arity.")
            for value in (rule.guard, *rule.updates):
                self.region.require_value(value)
            if rule.guard.type != expression_types(self.domain.context)[1] or any(
                v.type != t for v, t in zip(rule.updates, self.field_types, strict=True)
            ):
                raise ContractError("Register guards and updates have incorrect types.")
        missing = {rule.schema.definition for rule in self.expressions if rule.evaluate is None}
        implemented: list[bool] = []
        for op in self.region.operations:
            implemented.append(op.definition not in missing and all(implemented[i] for i in op.operands))
        live = tuple(i for i, rule in enumerate(self.rules) if GuardedRoots(rule.guard).enabled(self))
        object.__setattr__(self, "live_rules", live)
        object.__setattr__(self, "_implemented", tuple(implemented))
        needed = {v.index for i in live for v in (self.rules[i].guard, *self.rules[i].updates)}
        for op in reversed(self.region.operations):
            if op.result in needed:
                needed.update(op.operands)
        object.__setattr__(
            self,
            "scalar_only",
            not any(kind in self.value_types for kind in self.field_types)
            and not any(self.region.value_types[i] in self.value_types for i in needed),
        )
        object.__setattr__(
            self,
            "evaluable",
            all(self.can_evaluate(GuardedRoots(rule.guard, rule.updates).required(self)) for rule in self.rules),
        )

    def observe(self, evaluation: Evaluation) -> None:
        complete = ("config-program", self.identity)
        if evaluation.has_observed(complete):
            return
        evaluation.observe(
            ("config-control", self.identity),
            states=self.locations,
            transitions=len(self.rules),
            bytes=64
            + len(self._implemented)
            + 8 * len(self.live_rules)
            + sum(4 * max(1, (v.bit_length() + 31) // 32) for v in self.initial.values if isinstance(v, int)),
        )
        for i, value in enumerate(self.initial.values):
            if isinstance(self.representation(self.field_types[i]), ValueEncoding):
                self.valid_field(i, value, evaluation)
        self.region.observe(evaluation)
        evaluation.observe(complete)

    def evaluate(self, fields: tuple[object, ...], event: int | None, evaluation: Evaluation) -> ExpressionValues:
        return ExpressionValues(self.region, fields, event, evaluation, self.expressions, self.encoding, self.bindings)


class ConfigBuilder[S: Hashable, R](ConfigExpressions[S]):
    def __init__(
        self,
        domain: InputDomain[S],
        fields: tuple[str | ConfigField[object], ...],
        finish: Callable[[MachineIR], R],
        *,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
    ) -> None:
        super().__init__(domain, rules=expressions, domains=domains, values=values)
        self._field_types = field_types(domain.type, fields)
        if any(
            t not in (self._integer, self._boolean, *self.domains, *(v.domain for v in self.value_encodings))
            for t in self._field_types
        ):
            raise ContractError("Every config field needs a value representation binding.")
        fields = tuple(f if isinstance(f, str) else f.name for f in fields)
        if len(set(fields)) != len(fields) or any(type(name) is not str or not name for name in fields):
            raise ContractError("Config fields must have distinct, nonempty names.")
        self.fields = fields
        self._finish = finish
        self._owner = uuid4()
        self._states: list[ControlLocation] = []
        self._initial: RegisterConfig | None = None
        self._rules: list[ConfigStep] = []
        self._reads = tuple(
            self._emit(FIELD if t == self._integer else BOOL_FIELD if t == self._boolean else TYPED_FIELD, t, literal=i)
            for i, t in enumerate(self._field_types)
        )

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._open = False

    @overload
    def field(self, name: str) -> Value[int]: ...

    @overload
    def field[T](self, name: ConfigField[T]) -> Value[T]: ...

    def field(self, name: str | ConfigField[object]) -> Value[object]:
        self._require_open()
        key = name if isinstance(name, str) else name.name
        if key not in self.fields:
            raise ContractError("Unknown config field.")
        value = self._reads[self.fields.index(key)]
        expected = self._integer if isinstance(name, str) else name.type
        if value.type != expected:
            raise ContractError("Use a matching typed field descriptor to read this field.")
        return value

    def state(self) -> ControlLocation:
        self._require_open()
        state = ControlLocation(self._owner, len(self._states))
        self._states.append(state)
        return state

    def _require_state(self, state: ControlLocation) -> None:
        self._require_open()
        if (
            type(state.index) is not int
            or not 0 <= state.index < len(self._states)
            or state != self._states[state.index]
        ):
            raise ConstructionError("Control location belongs to another register builder.")

    def _set_initial(self, state: ControlLocation, *, values: tuple[object, ...]) -> None:
        self._require_state(state)
        if type(values) is not tuple or len(values) != len(self.fields):
            raise ContractError("Initial config must match all fields.")
        encoded: list[object] = []
        for value, type_ in zip(values, self._field_types, strict=True):
            if type_ in self.domains:
                encoded.append(self.domains[type_].encode(cast(Hashable, value), Evaluation()))
            elif type_ == self._boolean and type(value) is bool:
                encoded.append(value)
            elif type_ == self._integer and type(value) is int and value >= 0:
                encoded.append(value)
            elif any(binding.domain == type_ and binding.contains(value) for binding in self.value_encodings):
                encoded.append(value)
            else:
                raise ContractError("Initial config field has the wrong type or domain.")
        self._initial = RegisterConfig(state.index, tuple(encoded))

    def _transition(
        self,
        *,
        source: ControlLocation,
        target: ControlLocation,
        guard: Value[bool],
        updates: Mapping[str, Value[object]],
        consumption: Consumption = Consumption.ONE,
    ) -> None:
        self._require_state(source)
        self._require_state(target)
        if set(updates) != set(self.fields):
            raise ContractError("An update must define every config field exactly once.")
        values = tuple(updates[name] for name in self.fields)
        for value in (guard, *values):
            self._region.require_value(value)
        if guard.type != self._boolean or any(
            value.type != type_ for value, type_ in zip(values, self._field_types, strict=True)
        ):
            raise ContractError("Register guard/update types do not match.")
        if not isinstance(cast(object, consumption), Consumption):
            raise ContractError("Unknown input consumption action.")
        self._rules.append(ConfigStep(source.index, target.index, guard, values, consumption))

    def _finish_program(self) -> ConfigProgram:
        self._require_open()
        if self._initial is None:
            raise ConstructionError("Config construction needs an initial config.")
        program = ConfigProgram(
            self.input_domain.type,
            self.fields,
            len(self._states),
            self._initial,
            self._region.finish(),
            tuple(self._rules),
            self.expression_rules,
            field_types=self._field_types,
            encoding=self.input_domain.encoding,
            bindings=tuple(d.encoding for t, d in self.domains.items() if t != self.input_domain.type)
            + self.value_encodings,
        )
        self._open = False
        return program
