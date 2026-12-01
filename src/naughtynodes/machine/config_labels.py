"""Adapters from total, epsilon-free config programs to Boolean predicate capabilities."""

from itertools import chain

from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.foundation import Evaluation, Snapshot
from naughtynodes.foundation.cleanup import closing
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.machine.config import Interval, expression_types
from naughtynodes.machine.config_analysis import (
    ConfigExplorer,
    abstract_values,
    field_bounds,
    infer,
    selected_fields,
    validate_bounds,
)
from naughtynodes.machine.configuration import ConfigKey
from naughtynodes.machine.labels import BooleanEnumeration, BooleanSource, LabelGraph, enumerate_reachable
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import MachineBody
from naughtynodes.properties import Verdict
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.transition import Consumption, Selection


def _relation(snapshot: Snapshot[object]) -> RegisterRelation | None:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, RegisterRelation):
        return None
    relation = snapshot.body.relation
    program = relation.program
    if (
        program.domain.context.domain_size(program.domain) is None
        or not relation.evaluable
        or relation.selection is Selection.UNIQUE
        or any(rule.consumption is not Consumption.ONE for rule in program.rules)
    ):
        return None
    return relation


def _total(relation: RegisterRelation, evaluation: Evaluation) -> None:
    """Check update membership over all configs, without claiming finite reachable coverage.

    Expression totality and field membership are separate. Typed word, Boolean
    and symbol updates preserve their represented domains. Natural registers
    restrict integer expressions further, so their updates also need bounds.
    """
    program = relation.program
    size = program.domain.context.domain_size(program.domain)
    assert size is not None
    program.require_total_expressions(
        chain(
            (value for i in program.live_rules for value in chain((program.rules[i].guard,), program.rules[i].updates)),
            relation.observation_roots,
        ),
        evaluation,
    )
    evaluation.consume(operations=len(program.fields), bytes=32 * len(program.fields))
    fields = tuple(
        field_bounds(program, kind) if isinstance(program.representation(kind), ScalarEncoding) else None
        for kind in program.field_types
    )
    integer, _ = expression_types(program.domain.context)
    for index in program.live_rules:
        rule = program.rules[index]
        evaluation.consume(operations=len(rule.updates), bytes=8 * len(rule.updates))
        constrained = tuple(
            v.index for v, kind in zip(rule.updates, program.field_types, strict=True) if kind == integer
        )
        if not constrained:
            continue
        for event in range(size):
            evaluation.consume(operations=1)
            try:
                # Extension totality is not permission to trust its abstract rule.
                narrowed = selected_fields(
                    program, relation.selection, index, fields, event, evaluation, abstract_rules=()
                )
            except MissingImplementation as error:
                error.raise_if_cleanup_failed()
                # A total opaque guard may enable the rule anywhere. Proving the
                # update over the full field domain is a conservative fallback.
                narrowed = fields
            if narrowed is None:
                continue
            values = abstract_values(program.region, narrowed, event, evaluation, roots=constrained)
            for root in constrained:
                bound = values[root]
                assert isinstance(bound, Interval)
                if bound.low is None or bound.low < 0:
                    raise MissingImplementation("Boolean config cursors require total enabled updates.")


class ConfigCursor:
    initial = 0
    epsilon_free = True

    def __init__(self, relation: RegisterRelation, evaluation: Evaluation) -> None:
        _total(relation, evaluation)
        self.relation, self.evaluation = relation, evaluation
        self.algebra = FinitePredicate.algebra(relation.program.domain, evaluation)
        self.explorer = ConfigExplorer(relation.program, relation.selection)
        evaluation.consume(bytes=96)
        self.configs: list[RegisterConfig] = []
        self.indices: dict[ConfigKey, int] = {}
        self.rows: dict[int, tuple[tuple[FinitePredicate[object], int], ...]] = {}
        self._closed = False
        self.intern(relation.program.initial)

    def close(self) -> None:
        self._closed = True
        self.configs.clear()
        self.indices.clear()
        self.rows.clear()

    def _require_open(self) -> None:
        if self._closed:
            raise ContractError("Boolean config cursor is closed.")

    def intern(self, config: RegisterConfig) -> int:
        self._require_open()
        request = self.evaluation
        key = self.relation.program.key(config, request)
        existing = self.indices.get(key)
        if existing is not None:
            return existing
        request.consume(states=1, bytes=80 + 8 * len(config.values))
        index = len(self.configs)
        self.configs.append(config)
        self.indices[key] = index
        return index

    def accepting(self, state: int) -> bool:
        self._require_open()
        config = self.configs[state]
        self.evaluation.consume(operations=1)
        if config.location not in self.relation.finals or self.relation.terminal is None:
            return False
        values = self.relation.program.evaluate(config.values, None, self.evaluation)
        return bool(values[self.relation.terminal.index])

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        self._require_open()
        if state not in self.rows:
            request = self.evaluation
            size = self.relation.program.domain.context.domain_size(self.relation.program.domain)
            assert size is not None
            request.consume(bytes=32)
            row: list[tuple[FinitePredicate[object], int]] = []
            for event in range(size):
                request.consume(operations=1)
                _, successors = self.explorer.successors(self.configs[state], event, request)
                for _rule, target in successors:
                    request.consume(bytes=64)
                    row.append((FinitePredicate(self.algebra.domain, frozenset({event})), self.intern(target)))
            request.consume(bytes=8 * len(row))
            self.rows[state] = tuple(row)
        return self.rows[state]


def source(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    relation = _relation(snapshot)
    if relation is None:
        return None

    def witness(guard: FinitePredicate[object], evaluation: Evaluation) -> object:
        symbols = guard.domain.context.domain_values(guard.domain)
        if symbols is None:
            raise MissingImplementation("No semantic symbols are bound to this config input domain.")
        evaluation.consume(operations=len(guard.indices))
        return symbols[min(guard.indices)]

    return BooleanSource(lambda e: ConfigCursor(relation, e), witness, total=True)


def enumeration(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
    relation = _relation(snapshot)
    if relation is None or not relation.program.scalar_only:
        return None

    def read(evaluation: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
        bounds = infer(relation.program, evaluation, selection=relation.selection)
        if not bounds.finite or validate_bounds(snapshot, bounds, evaluation).verdict is not Verdict.PROVEN:
            raise MissingImplementation("Config enumeration requires verified finite reachable bounds.")
        with closing(ConfigCursor(relation, evaluation), evaluation) as cursor:
            return enumerate_reachable(cursor, evaluation)

    return BooleanEnumeration(read)
