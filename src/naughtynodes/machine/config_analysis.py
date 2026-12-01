"""Inductive intervals for typed scalar fields; finite proofs do not provide enumeration."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import overload

from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type, Value
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.ir import Attributes, Region, RegionRewriter, attribute
from naughtynodes.machine import config as ops
from naughtynodes.machine.config import AbstractValue, ConfigRule, ExpressionValues, Interval
from naughtynodes.machine.configuration import ConfigProgram
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.properties import (
    Analysis,
    Assessment,
    Checker,
    Checkers,
    CheckResult,
    FiniteConfigurations,
    Property,
    Scope,
    Verdict,
)
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.transition import Consumption, Selection


@dataclass(frozen=True, slots=True)
class ConfigBounds:
    locations: tuple[tuple[Interval, ...] | None, ...]
    reason: str = ""
    conserved_sum: int | None = None

    @property
    def finite(self) -> bool:
        return not self.reason and all(
            row is None or all(v.low is not None and v.high is not None for v in row) for row in self.locations
        )


def _bounds_data(bounds: ConfigBounds, evaluation: Evaluation | None = None) -> bool:
    """A proposal supplies standard interval data, never its own verification behavior."""
    if (
        type(bounds) is not ConfigBounds
        or type(bounds.locations) is not tuple
        or type(bounds.reason) is not str
        or (bounds.conserved_sum is not None and type(bounds.conserved_sum) is not int)
    ):
        return False
    for row in bounds.locations:
        if evaluation is not None:
            evaluation.consume(operations=1)
        if row is None:
            continue
        if type(row) is not tuple:
            return False
        for interval in row:
            if evaluation is not None:
                evaluation.consume(operations=1)
            if type(interval) is not Interval:
                return False
    return True


@dataclass(frozen=True, slots=True)
class ConfigTrust:
    """Host grants for exact executable rules, never merely for an extension's name."""

    abstract: tuple[ConfigRule, ...] = ()
    normalize: tuple[ConfigRule, ...] = ()

    def __post_init__(self) -> None:
        if type(self.abstract) is not tuple or type(self.normalize) is not tuple:
            raise ContractError("Host config grants must be immutable tuples of exact rules.")

    def agrees_with(self, other: "ConfigTrust") -> bool:
        """Grant sets compare pinned rule identities, never extension-defined callback equality."""
        return {id(rule) for rule in self.abstract} == {id(rule) for rule in other.abstract} and {
            id(rule) for rule in self.normalize
        } == {id(rule) for rule in other.normalize}

    def prepare(
        self, relation: ConfigProgram, evaluation: Evaluation
    ) -> tuple[ConfigProgram, tuple[DefinitionKey, ...]]:
        from naughtynodes.machine.config_opt import normalize_program

        relation.require_scalars()
        assumptions: list[DefinitionKey] = []
        legal = set(ops.expression_schemas(relation.domain.context, relation.domain, relation.domains))
        rules: list[ConfigRule] = []
        for rule in relation.expressions:
            evaluation.consume(operations=1, bytes=48)
            abstract = rule.abstract if any(rule is grant for grant in self.abstract) else None
            if abstract is not None:
                legal.add(rule.schema.definition)
            normalize = None
            if any(rule is grant for grant in self.normalize) and rule.normalize is not None:

                def expand(
                    rw: RegionRewriter,
                    args: tuple[Value[object], ...],
                    attrs: Attributes,
                    request: Evaluation,
                    rule: ConfigRule = rule,
                ) -> Value[object]:
                    assert rule.normalize is not None
                    assumptions.append(
                        DefinitionKey("naughtynodes.config-trust.normalize", "rule").derive(rule.schema.definition)
                    )
                    return rule.normalize(rw, args, attrs, request)

                normalize = expand
            rules.append(replace(rule, abstract=abstract, normalize=normalize))
        prepared, _ = normalize_program(
            replace(relation, expressions=tuple(rules)), (), evaluation, legal=frozenset(legal)
        )
        used = {op.definition for op in prepared.region.operations}
        assumptions.extend(
            DefinitionKey("naughtynodes.config-trust.abstract", "rule").derive(rule.schema.definition)
            for rule in prepared.expressions
            if rule.schema.definition in used
        )
        return prepared, tuple(dict.fromkeys(assumptions))


ANY = frozenset((False, True))
type AbstractEvent = int | Interval | None
# A field without scalar bounds stays opaque. Scalar-only analyses still require
# a complete scalar program before using intervals to prove finite reachability.
# None denotes an unsupported scalar abstraction, not an empty or unbounded interval.
type FieldBounds = tuple[Interval | None, ...]


def _add(left: int, right: int, evaluation: Evaluation, *, subtract: bool = False) -> int:
    ops.integer_work(left, right, evaluation, allocate=True)
    return left - right if subtract else left + right


def _sum(values: Iterable[int], evaluation: Evaluation) -> int:
    result = 0
    for value in values:
        result = _add(result, value, evaluation)
    return result


def _bounds_work(left: Interval, right: Interval, evaluation: Evaluation) -> None:
    # At most four endpoint comparisons, including interval construction checks.
    for a in (left.low, left.high):
        for b in (right.low, right.high):
            if a is not None and b is not None:
                ops.integer_work(a, b, evaluation)


def _le(left: int, right: int, evaluation: Evaluation) -> bool:
    ops.integer_work(left, right, evaluation)
    return left <= right


def input_partition(relation: ConfigProgram, evaluation: Evaluation) -> Iterable[AbstractEvent]:
    """Singletons at literal tests, interval cells elsewhere, and a separate EOF event."""
    size = relation.domain.context.domain_size(relation.domain)
    if size is not None:
        evaluation.consume(operations=size, bytes=8 * (size + 1))
        return (*range(size), None)
    cuts: set[int] = set()
    for op in relation.region.operations:
        evaluation.consume(operations=1)
        kind = ops.expression_kind(op.definition)
        if kind == ops.EVENT_IS or (
            kind == ops.SYMBOL_VALUE and relation.region.value_types[op.result] == relation.domain
        ):
            value = attribute(op.attributes, 0, int)
            if relation.encoding.contains(value):
                evaluation.consume(operations=max(1, (value.bit_length() + 31) // 32), bytes=16)
                cuts.add(value)
    lo, hi = relation.encoding.minimum, relation.encoding.maximum
    cells: list[AbstractEvent] = []
    evaluation.consume(
        operations=len(cuts)
        * max(1, len(cuts).bit_length())
        * max((max(1, (v.bit_length() + 31) // 32) for v in cuts), default=1),
        bytes=8 * len(cuts),
    )
    for value in sorted(cuts):
        evaluation.consume(operations=1, bytes=64)
        if lo is None or not _le(value, lo, evaluation):
            cells.append(Interval(lo, _add(value, 1, evaluation, subtract=True)))
        cells.append(Interval(value, value))
        lo = _add(value, 1, evaluation)
    if lo is None or hi is None or _le(lo, hi, evaluation):
        evaluation.consume(bytes=32)
        cells.append(Interval(lo, hi))
    cells.append(None)
    return tuple(cells)


def field_bounds(program: ConfigProgram, kind: Type[object]) -> Interval:
    program.scalar(kind)
    if kind in (program.domain, *program.domains):
        representation = program.scalar(kind)
        return Interval(representation.minimum, representation.maximum)
    return Interval(0, 1 if kind == ops.expression_types(program.domain.context)[1] else None)


def valid_fields(relation: ConfigProgram, fields: tuple[Interval, ...], evaluation: Evaluation) -> bool:
    for kind, value in zip(relation.field_types, fields, strict=True):
        domain = field_bounds(relation, kind)
        _bounds_work(value, domain, evaluation)
        lo, hi = domain.low, domain.high
        if (lo is not None and (value.low is None or value.low < lo)) or (
            hi is not None and (value.high is None or value.high > hi)
        ):
            return False
    return True


def _interval(value: AbstractValue) -> Interval:
    assert isinstance(value, Interval)
    return value


def _flags(value: AbstractValue) -> frozenset[bool]:
    assert isinstance(value, frozenset)
    return value


def abstract_values(
    region: Region,
    fields: FieldBounds,
    event: AbstractEvent,
    evaluation: Evaluation,
    rules: tuple[ConfigRule, ...] = (),
    *,
    roots: tuple[int, ...] | None = None,
) -> dict[int, AbstractValue]:
    extensions = {rule.schema.definition: rule for rule in rules}
    values: dict[int, AbstractValue] = {}
    needed: set[int] | None = None
    if roots is not None:
        needed = set()
        pending = list(roots)
        evaluation.consume(bytes=8 * len(roots))
        while pending:
            index = pending.pop()
            if index not in needed:
                evaluation.consume(operations=1, bytes=32 + 8 * len(region.operations[index].operands))
                needed.add(index)
                pending.extend(region.operations[index].operands)
    if needed is not None:
        evaluation.consume(operations=len(needed) * max(1, len(needed).bit_length()), bytes=8 * len(needed))
    operations = region.operations if needed is None else tuple(region.operations[i] for i in sorted(needed))
    for op in operations:
        evaluation.consume(operations=1, bytes=48)
        key, operands = ops.expression_kind(op.definition), op.operands
        if key in (ops.INTEGER, ops.SYMBOL_VALUE):
            literal = attribute(op.attributes, 0, int)
            value: AbstractValue = Interval(literal, literal)
        elif key == ops.BOOLEAN:
            value = frozenset((attribute(op.attributes, 0, bool),))
        elif key in (ops.FIELD, ops.TYPED_FIELD):
            bound = fields[attribute(op.attributes, 0, int)]
            if bound is None:
                raise MissingImplementation("This field has no scalar abstract representation.")
            value = bound
        elif key == ops.BOOL_FIELD:
            bound = fields[attribute(op.attributes, 0, int)]
            if bound is None:
                raise MissingImplementation("This field has no scalar abstract representation.")
            value = frozenset(flag for flag in (False, True) if bound.contains(int(flag)))
        elif key == ops.INPUT_VALUE:
            symbol = attribute(op.attributes, 0, int) if event is None else event
            value = symbol if isinstance(symbol, Interval) else Interval(symbol, symbol)
        elif key == ops.EVENT_IS:
            literal = attribute(op.attributes, 0, int)
            if event is not None:
                _bounds_work(
                    event if isinstance(event, Interval) else Interval(event, event),
                    Interval(literal, literal),
                    evaluation,
                )
            value = (
                frozenset((event.low == event.high == literal,))
                if isinstance(event, Interval) and (not event.contains(literal) or event.low == event.high)
                else ANY
                if isinstance(event, Interval)
                else frozenset((event == literal,))
            )
        elif key == ops.AT_END:
            value = frozenset((event is None,))
        elif key in (ops.ADD, ops.SUBTRACT, ops.LESS, ops.EQUAL, ops.SYMBOL_EQUAL):
            a, b = (_interval(values[i]) for i in operands)
            _bounds_work(a, b, evaluation)
            if key == ops.ADD:
                value = Interval(
                    None if a.low is None or b.low is None else _add(a.low, b.low, evaluation),
                    None if a.high is None or b.high is None else _add(a.high, b.high, evaluation),
                )
            elif key == ops.SUBTRACT:
                value = Interval(
                    None if a.low is None or b.high is None else _add(a.low, b.high, evaluation, subtract=True),
                    None if a.high is None or b.low is None else _add(a.high, b.low, evaluation, subtract=True),
                )
            elif key == ops.LESS:
                value = (
                    frozenset((True,))
                    if a.high is not None and b.low is not None and a.high < b.low
                    else frozenset((False,))
                    if b.high is not None and a.low is not None and a.low >= b.high
                    else ANY
                )
            else:
                value = (
                    frozenset((True,))
                    if a.low is not None and a.low == a.high == b.low == b.high
                    else frozenset((False,))
                    if (a.high is not None and b.low is not None and a.high < b.low)
                    or (b.high is not None and a.low is not None and b.high < a.low)
                    else ANY
                )
        elif key == ops.NOT:
            value = frozenset(not flag for flag in _flags(values[operands[0]]))
        elif key in (ops.BOTH, ops.EITHER):
            a, b = (_flags(values[i]) for i in operands)
            value = frozenset((x and y) if key == ops.BOTH else (x or y) for x in a for y in b)
        else:
            rule = extensions.get(op.definition)
            if rule is None or rule.abstract is None:
                raise MissingImplementation(f"No abstract rule for config expression {key}.")
            value = rule.abstract(tuple(values[i] for i in operands), op.attributes, evaluation)
            if (rule.schema.result != ops.expression_types(region.context)[1]) != isinstance(value, Interval) or (
                isinstance(value, frozenset) and any(type(flag) is not bool for flag in value)
            ):
                raise ContractError("Abstract config rule returned the wrong type.")
        values[op.result] = value
    return values


@overload
def refine(
    region: Region,
    root: int,
    fields: tuple[Interval, ...],
    event: AbstractEvent,
    evaluation: Evaluation,
    rules: tuple[ConfigRule, ...] = (),
    *,
    truth: bool = True,
) -> tuple[Interval, ...] | None: ...


@overload
def refine(
    region: Region,
    root: int,
    fields: FieldBounds,
    event: AbstractEvent,
    evaluation: Evaluation,
    rules: tuple[ConfigRule, ...] = (),
    *,
    truth: bool = True,
) -> FieldBounds | None: ...


def refine(
    region: Region,
    root: int,
    fields: FieldBounds,
    event: AbstractEvent,
    evaluation: Evaluation,
    rules: tuple[ConfigRule, ...] = (),
    *,
    truth: bool = True,
) -> FieldBounds | None:
    evaluation.consume(operations=len(region.operations), bytes=48 * len(region.operations) + 8 * len(fields))
    records = {op.result: op for op in region.operations}
    result = list(fields)
    pending = [(root, truth)]
    while pending:
        index, truth = pending.pop()
        if truth not in _flags(abstract_values(region, tuple(result), event, evaluation, rules, roots=(index,))[index]):
            return None
        op = records[index]
        if op.definition == ops.NOT:
            pending.append((op.operands[0], not truth))
        elif (op.definition == ops.BOTH and truth) or (op.definition == ops.EITHER and not truth):
            pending.extend((operand, truth) for operand in op.operands)
        elif op.definition in (ops.LESS, ops.EQUAL):
            left, right = (records[i] for i in op.operands)
            swapped = left.definition == ops.INTEGER
            field, literal = (right, left) if swapped else (left, right)
            if field.definition != ops.FIELD or literal.definition != ops.INTEGER:
                continue
            f = attribute(field.attributes, 0, int)
            k = attribute(literal.attributes, 0, int)
            old = result[f]
            if old is None:
                raise MissingImplementation("Cannot refine a field without scalar bounds.")
            _bounds_work(old, Interval(k, k), evaluation)
            lo, hi = old.low, old.high
            if op.definition == ops.EQUAL:
                if not truth:
                    continue
                lo, hi = k if lo is None else max(lo, k), k if hi is None else min(hi, k)
            elif truth != swapped:
                bound = _add(k, 1, evaluation, subtract=True) if truth else k
                hi = bound if hi is None else min(hi, bound)
            else:
                lower = _add(k, 1, evaluation) if truth else k
                lo = lower if lo is None else max(lo, lower)
            if hi is not None and lo is not None and lo > hi:
                return None
            result[f] = Interval(lo, hi)
    return tuple(result)


@overload
def selected_fields(
    program: ConfigProgram,
    selection: Selection,
    index: int,
    fields: tuple[Interval, ...],
    event: AbstractEvent,
    evaluation: Evaluation,
    *,
    abstract_rules: tuple[ConfigRule, ...] | None = None,
) -> tuple[Interval, ...] | None: ...


@overload
def selected_fields(
    program: ConfigProgram,
    selection: Selection,
    index: int,
    fields: FieldBounds,
    event: AbstractEvent,
    evaluation: Evaluation,
    *,
    abstract_rules: tuple[ConfigRule, ...] | None = None,
) -> FieldBounds | None: ...


def selected_fields(
    program: ConfigProgram,
    selection: Selection,
    index: int,
    fields: FieldBounds,
    event: AbstractEvent,
    evaluation: Evaluation,
    *,
    abstract_rules: tuple[ConfigRule, ...] | None = None,
) -> FieldBounds | None:
    """Selection refines the old config; it does not change the pure update expressions."""
    rules = program.expressions if abstract_rules is None else abstract_rules
    rule = program.rules[index]
    if event is None and rule.consumption is Consumption.ONE:
        return None
    if selection is Selection.PRIORITY:
        for previous in range(index):
            earlier = program.rules[previous]
            evaluation.consume(operations=1)
            if earlier.source != rule.source or (event is None and earlier.consumption is Consumption.ONE):
                continue
            narrowed = refine(program.region, earlier.guard.index, fields, event, evaluation, rules, truth=False)
            if narrowed is None:
                return None
            fields = narrowed
    return refine(program.region, rule.guard.index, fields, event, evaluation, rules)


def conserved_sum(relation: ConfigProgram, evaluation: Evaluation) -> int | None:
    """Prove one small relational invariant: the sum of all natural fields.

    Affine expressions are normalized against the same old config. Every rule
    must preserve the sum symbolically, so this check needs no path enumeration
    and makes no assumption about guards or selection order.
    """
    relation.require_scalars()
    initial_values = relation.scalar_initial
    count = len(initial_values)
    evaluation.consume(operations=count, bytes=8 * count)
    zero = (0,) * count
    forms: dict[int, tuple[tuple[int, ...], int]] = {}
    for op in relation.region.operations:
        evaluation.consume(operations=1, bytes=48)
        if op.definition == ops.INTEGER:
            forms[op.result] = zero, attribute(op.attributes, 0, int)
        elif op.definition == ops.FIELD:
            field = attribute(op.attributes, 0, int)
            evaluation.consume(operations=count, bytes=8 * count)
            forms[op.result] = tuple(int(i == field) for i in range(count)), 0
        elif op.definition in (ops.ADD, ops.SUBTRACT) and all(i in forms for i in op.operands):
            (left, a), (right, b) = (forms[i] for i in op.operands)
            evaluation.consume(operations=count, bytes=8 * count)
            subtract = op.definition == ops.SUBTRACT
            forms[op.result] = (
                tuple(_add(x, y, evaluation, subtract=subtract) for x, y in zip(left, right, strict=True)),
                _add(a, b, evaluation, subtract=subtract),
            )
    for rule in relation.rules:
        evaluation.consume(operations=count, bytes=8 * count)
        coefficients = [0] * count
        constant = 0
        for update in rule.updates:
            evaluation.consume(operations=1 + count, bytes=8 * count)
            form = forms.get(update.index)
            if form is None:
                return None
            weights, literal = form
            coefficients = [_add(x, y, evaluation) for x, y in zip(coefficients, weights, strict=True)]
            constant = _add(constant, literal, evaluation)
        for coefficient in coefficients:
            ops.integer_work(coefficient, 1, evaluation)
        if constant or coefficients != [1] * count:
            return None
    return _sum(initial_values, evaluation)


def _restrict_sum(
    fields: tuple[Interval, ...], total: int | None, evaluation: Evaluation
) -> tuple[Interval, ...] | None:
    if total is None:
        return fields

    def lower_bound(field: Interval) -> int:
        if field.low is None:
            raise MissingImplementation("Conservation refinement requires finite lower bounds.")
        return field.low

    lower = _sum((lower_bound(field) for field in fields), evaluation)
    if not _le(lower, total, evaluation):
        return None
    remainder = _add(total, lower, evaluation, subtract=True)
    evaluation.consume(bytes=40 * len(fields))
    result: list[Interval] = []
    for field in fields:
        high = _add(remainder, lower_bound(field), evaluation)
        if field.high is not None and _le(field.high, high, evaluation):
            high = field.high
        result.append(Interval(field.low, high))
    return tuple(result)


def infer(
    relation: ConfigProgram, evaluation: Evaluation, *, selection: Selection = Selection.EXISTENTIAL
) -> ConfigBounds:
    relation.require_scalars()
    start = relation.initial
    initial_values = relation.scalar_initial
    total = conserved_sum(relation, evaluation)
    events = input_partition(relation, evaluation)
    evaluation.consume(operations=len(initial_values), bytes=32 * (1 + len(initial_values)))
    for value in initial_values:
        ops.integer_work(value, value, evaluation)
    thresholds = {0, *initial_values}
    for op in relation.region.operations:
        if ops.expression_kind(op.definition) in (ops.INTEGER, ops.SYMBOL_VALUE):
            k = attribute(op.attributes, 0, int)
            evaluation.consume(bytes=96)
            thresholds.update((_add(k, 1, evaluation, subtract=True), k, _add(k, 1, evaluation)))
    evaluation.consume(
        operations=len(thresholds)
        * max(1, len(thresholds).bit_length())
        * max(max(1, (v.bit_length() + 31) // 32) for v in thresholds),
        bytes=8 * len(thresholds) + 16 * relation.locations + 40 * len(initial_values),
    )
    ordered = sorted(thresholds)
    locations: list[tuple[Interval, ...] | None] = [None] * relation.locations
    locations[start.location] = tuple(Interval(int(v), int(v)) for v in initial_values)
    queue = deque((start.location,))
    all_rules = relation.rules
    while queue:
        location = queue.popleft()
        fields = locations[location]
        assert fields is not None
        for index, rule in enumerate(all_rules):
            evaluation.consume(operations=1)
            if rule.source != location:
                continue
            for event in events:
                evaluation.consume(operations=1)
                if event is None and rule.consumption is Consumption.ONE:
                    continue
                narrowed = selected_fields(relation, selection, index, fields, event, evaluation)
                if narrowed is not None:
                    narrowed = _restrict_sum(narrowed, total, evaluation)
                if narrowed is None:
                    continue
                values = abstract_values(
                    relation.region,
                    narrowed,
                    event,
                    evaluation,
                    relation.expressions,
                    roots=tuple(value.index for value in rule.updates),
                )
                following = tuple(
                    _interval(values[value.index])
                    if isinstance(values[value.index], Interval)
                    else Interval(
                        min(map(int, _flags(values[value.index]))), max(map(int, _flags(values[value.index])))
                    )
                    for value in rule.updates
                )
                if not valid_fields(relation, following, evaluation):
                    return ConfigBounds(tuple(locations), "Update field-domain membership is not proven.")
                previous = locations[rule.target]
                if previous is not None:
                    joined: list[Interval] = []
                    for before, after, kind in zip(previous, following, relation.field_types, strict=True):
                        domain = field_bounds(relation, kind)
                        _bounds_work(before, after, evaluation)
                        _bounds_work(before, domain, evaluation)
                        _bounds_work(after, domain, evaluation)
                        hi = None if before.high is None or after.high is None else max(before.high, after.high)
                        if hi is not None and before.high is not None and hi > before.high:
                            hi = next((threshold for threshold in ordered if _le(hi, threshold, evaluation)), None)
                        lo = None if before.low is None or after.low is None else min(before.low, after.low)
                        if lo is not None and before.low is not None and lo < before.low:
                            lo = next(
                                (threshold for threshold in reversed(ordered) if _le(threshold, lo, evaluation)), None
                            )
                        if domain.low is not None:
                            lo = domain.low if lo is None else max(lo, domain.low)
                        if domain.high is not None:
                            hi = domain.high if hi is None else min(hi, domain.high)
                        evaluation.consume(bytes=40)
                        joined.append(Interval(lo, hi))
                    following = tuple(joined)
                restricted = _restrict_sum(following, total, evaluation)
                if restricted is None:
                    raise ContractError("Config update contradicts its proven conservation law.")
                following = restricted
                if previous is not None:
                    for before, after in zip(previous, following, strict=True):
                        _bounds_work(before, after, evaluation)
                if following != previous:
                    locations[rule.target] = following
                    queue.append(rule.target)
    return ConfigBounds(tuple(locations), conserved_sum=total)


def _relation(snapshot: Snapshot[object]) -> RegisterRelation | RegisterOutputRelation:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(
        snapshot.body.relation, (RegisterRelation, RegisterOutputRelation)
    ):
        raise MissingImplementation("No field expression analysis for this representation.")
    return snapshot.body.relation


@dataclass(frozen=True, slots=True)
class _BoundsComputer:
    trust: ConfigTrust

    def __call__(self, snapshot: Snapshot[object], options: Attributes, evaluation: Evaluation) -> ConfigBounds:
        source = _relation(snapshot)
        relation, _ = self.trust.prepare(source.program, evaluation)
        return infer(relation, evaluation, selection=source.selection)


BOUNDS = Analysis(DefinitionKey("naughtynodes.config", "inductive-bounds"), STAGE, _BoundsComputer(ConfigTrust()))
FINITE_REACHABLE = FiniteConfigurations.within(Scope.REACHABLE)


def registered_bounds(registry: Checkers) -> Analysis[ConfigBounds]:
    analysis = registry.registered_analysis(BOUNDS)
    if analysis is None:
        raise MissingImplementation("The host has not registered config bounds analysis.")
    if not isinstance(analysis.compute, _BoundsComputer):
        raise ContractError("Config bounds analysis has a different implementation contract.")
    return analysis


def install(registry: Checkers, *, trust: ConfigTrust | None = None) -> Analysis[ConfigBounds]:
    """An omitted policy reuses the host's grants; an explicit policy must agree with them."""
    key = DefinitionKey("naughtynodes.config", "finite-reachable")
    installed = registry.registered_analysis(BOUNDS)
    if installed is not None:
        if not isinstance(installed.compute, _BoundsComputer) or (
            trust is not None and not installed.compute.trust.agrees_with(trust)
        ):
            raise ContractError("Conflicting config trust policy in this Checker registry.")
        policy = installed.compute.trust
    else:
        policy = ConfigTrust() if trust is None else trust
    analysis = installed or replace(BOUNDS, compute=_BoundsComputer(policy))
    if registry.contains(key):
        return analysis
    registry.register_analysis(analysis)

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        bounds = registry.analyze(analysis, snapshot, evaluation)
        return validate_bounds(snapshot, bounds, evaluation, trust=policy)

    registry.register(
        Checker(
            key,
            FINITE_REACHABLE,
            STAGE,
            inspect,
            supports=lambda s: (
                isinstance(s.body, MachineBody)
                and isinstance(s.body.relation, (RegisterRelation, RegisterOutputRelation))
            ),
        ),
        trusted=True,
    )
    return analysis


@dataclass(frozen=True, slots=True)
class ConfigExplorer:
    program: ConfigProgram
    selection: Selection

    def successors(
        self, config: RegisterConfig, event: int | None, evaluation: Evaluation
    ) -> tuple[ExpressionValues, tuple[tuple[int, RegisterConfig], ...]]:
        """Return old-config expression values and selected rule indices with their new configs."""
        values = self.program.evaluate(config.values, event, evaluation)
        values.locate(location=config.location)
        enabled: list[int] = []
        for index, rule in enumerate(self.program.rules):
            values.locate(rule=index)
            evaluation.consume(operations=1)
            if (
                rule.source == config.location
                and (event is not None or rule.consumption is Consumption.EPSILON)
                and values[rule.guard.index]
            ):
                evaluation.consume(bytes=8)
                enabled.append(index)
                if self.selection is Selection.PRIORITY:
                    break
        if self.selection is Selection.UNIQUE and len(enabled) > 1:
            raise ContractError("Unique config selection encountered overlapping enabled rules.")
        result: list[tuple[int, RegisterConfig]] = []
        for index in enabled:
            rule = self.program.rules[index]
            evaluation.consume(bytes=64 + 8 * len(rule.updates), operations=len(rule.updates))
            updated = self.program.update(index, values)
            evaluation.consume(transitions=1)
            result.append((index, RegisterConfig(rule.target, updated)))
        return values, tuple(result)


def _explorer(snapshot: Snapshot[object]) -> ConfigExplorer | None:
    if (
        isinstance(snapshot.body, MachineBody)
        and isinstance(snapshot.body.relation, (RegisterRelation, RegisterOutputRelation))
        and snapshot.context.domain_size(snapshot.body.schema.input) is not None
        and snapshot.body.relation.program.evaluable
    ):
        return ConfigExplorer(snapshot.body.relation.program, snapshot.body.relation.selection)
    return None


CONFIG_ENUMERATION = Capability(DefinitionKey("naughtynodes.config", "enumerate-successors"), _explorer)


def validate_invariant(
    snapshot: Snapshot[object], bounds: ConfigBounds, evaluation: Evaluation, *, trust: ConfigTrust = ConfigTrust()
) -> Assessment:
    """Check a proposed invariant independently of the widening/fixpoint that may have found it."""
    if not _bounds_data(bounds, evaluation) or bounds.reason:
        return Assessment(Verdict.UNKNOWN, "Certificate requires standard ConfigBounds and Interval data.")
    source = _relation(snapshot)
    relation, assumptions = trust.prepare(source.program, evaluation)
    if len(bounds.locations) != relation.locations:
        return Assessment(Verdict.UNKNOWN, "Certificate does not describe control-wise invariant bounds.")
    for row in bounds.locations:
        evaluation.consume(operations=1)
        if row is not None and (len(row) != len(relation.fields) or not valid_fields(relation, row, evaluation)):
            return Assessment(Verdict.UNKNOWN, "Certificate field bounds are invalid.")
    initial = bounds.locations[relation.initial.location]
    if initial is not None:
        for value, interval in zip(relation.scalar_initial, initial, strict=True):
            _bounds_work(Interval(int(value), int(value)), interval, evaluation)
    if initial is None or any(
        not interval.contains(value) for value, interval in zip(relation.scalar_initial, initial, strict=True)
    ):
        return Assessment(Verdict.UNKNOWN, "Initial config is outside the proposed invariant.")
    if bounds.conserved_sum is not None:
        established = conserved_sum(relation, evaluation)
        if established is not None:
            ops.integer_work(established, bounds.conserved_sum, evaluation)
        if established != bounds.conserved_sum:
            return Assessment(Verdict.UNKNOWN, "Proposed conservation law was not independently established.")
    events = input_partition(relation, evaluation)
    for index, rule in enumerate(relation.rules):
        fields = bounds.locations[rule.source]
        if fields is None:
            continue
        for event in events:
            evaluation.consume(operations=1, bytes=16 * len(fields))
            if event is None and rule.consumption is Consumption.ONE:
                continue
            narrowed = selected_fields(relation, source.selection, index, fields, event, evaluation)
            if narrowed is not None:
                narrowed = _restrict_sum(narrowed, bounds.conserved_sum, evaluation)
            if narrowed is None:
                continue
            values = abstract_values(
                relation.region,
                narrowed,
                event,
                evaluation,
                relation.expressions,
                roots=tuple(value.index for value in rule.updates),
            )
            target = bounds.locations[rule.target]
            if target is None:
                return Assessment(Verdict.UNKNOWN, "An update may leave the proposed reachable control set.")
            for update, allowed in zip(rule.updates, target, strict=True):
                value = values[update.index]
                if isinstance(value, frozenset):
                    value = Interval(min(map(int, value)), max(map(int, value)))
                _bounds_work(value, allowed, evaluation)
                if (allowed.low is not None and (value.low is None or value.low < allowed.low)) or (
                    allowed.high is not None and (value.high is None or value.high > allowed.high)
                ):
                    return Assessment(Verdict.UNKNOWN, "An update does not preserve the proposed interval invariant.")
    return Assessment(Verdict.PROVEN, assumptions=assumptions)


def validate_bounds(
    snapshot: Snapshot[object], bounds: ConfigBounds, evaluation: Evaluation, *, trust: ConfigTrust = ConfigTrust()
) -> Assessment:
    if not _bounds_data(bounds, evaluation) or not bounds.finite:
        return Assessment(Verdict.UNKNOWN, "Certificate does not describe finite control-wise bounds.")
    return validate_invariant(snapshot, bounds, evaluation, trust=trust)


class ConfigInvariant:
    """An inductive predicate over reachable configs, without a finiteness claim."""


def invariant_property(bounds: ConfigBounds) -> Property[ConfigInvariant]:
    if not _bounds_data(bounds):
        raise ContractError("An invariant predicate requires standard ConfigBounds and Interval data.")
    return Property(
        DefinitionKey("naughtynodes.config", "inductive-invariant"),
        ConfigInvariant,
        scope=Scope.REACHABLE,
        parameters=(
            ("bounds", tuple(None if row is None else tuple((v.low, v.high) for v in row) for row in bounds.locations)),
            ("sum", bounds.conserved_sum),
        ),
    )


def prepare_analysis(program: ConfigProgram, checkers: Checkers, evaluation: Evaluation) -> ConfigProgram:
    analysis = registered_bounds(checkers)
    assert isinstance(analysis.compute, _BoundsComputer)
    return analysis.compute.trust.prepare(program, evaluation)[0]


def verify_invariant(
    snapshot: Snapshot[object], bounds: ConfigBounds, evaluation: Evaluation, *, checkers: Checkers
) -> CheckResult[ConfigInvariant]:
    """Bind the exact proposed predicate to its proof; no registry or cache retains proposals."""
    from naughtynodes.properties import Certificate, CertificateVerifier

    analysis = registered_bounds(checkers)
    assert isinstance(analysis.compute, _BoundsComputer)
    policy = analysis.compute.trust
    property_ = invariant_property(bounds)
    evaluation.consume(operations=1, bytes=128 + 32 * sum(len(row) for row in bounds.locations if row is not None))
    verifier = DefinitionKey("naughtynodes.config", "verify-invariant")
    scoped = Checkers(cache_size=0)
    scoped.register_verifier(
        CertificateVerifier[ConfigInvariant, ConfigBounds](
            verifier,
            property_,
            STAGE,
            lambda subject, proposed, request: validate_invariant(subject, proposed, request, trust=policy),
        ),
        trusted=True,
    )
    return scoped.verify_certificate(
        verifier,
        snapshot,
        Certificate(
            snapshot.identity,
            property_,
            snapshot.body.schema.observation if isinstance(snapshot.body, MachineBody) else None,
            bounds,
        ),
        evaluation,
    )


BOUNDS_VERIFIER = DefinitionKey("naughtynodes.config", "verify-inductive-bounds")


def install_bounds_verifier(registry: Checkers, *, trust: ConfigTrust | None = None) -> None:
    from naughtynodes.properties import CertificateVerifier

    analysis = install(registry, trust=trust)
    assert isinstance(analysis.compute, _BoundsComputer)
    policy = analysis.compute.trust
    if not registry.contains_verifier(BOUNDS_VERIFIER):

        def verify(snapshot: Snapshot[object], bounds: ConfigBounds, evaluation: Evaluation) -> Assessment:
            return validate_bounds(snapshot, bounds, evaluation, trust=policy)

        registry.register_verifier(
            CertificateVerifier(
                BOUNDS_VERIFIER,
                FINITE_REACHABLE,
                STAGE,
                verify,
            ),
            trusted=True,
        )
