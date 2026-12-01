"""Typed config fields, updated simultaneously by shared Machine expressions."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Self, cast
from uuid import UUID, uuid4

from naughtynodes.algebra.symbol_spaces import InputDomain, ScalarEncoding
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Value
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContractError,
    Diagnostic,
    MissingImplementation,
    Undefined,
)
from naughtynodes.machine.config import (
    ConfigField,
    ConfigRule,
    ValueEncoding,
    expression_types,
)
from naughtynodes.machine.configuration import ConfigBuilder, ConfigProgram, ControlLocation, GuardedRoots
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.properties import Checkers
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, register_schema
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import Consumption, MachineSchema, Selection


@dataclass(frozen=True, slots=True)
class RegisterRelation:
    program: ConfigProgram
    finals: frozenset[int]
    terminal: Value[bool] | None
    selection: Selection = Selection.EXISTENTIAL
    _identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.terminal is not None:
            self.program.region.require_value(self.terminal)
        if (
            (self.terminal is None and self.finals)
            or (self.terminal is not None and self.terminal.type != expression_types(self.program.domain.context)[1])
            or type(self.finals) is not frozenset
            or any(type(q) is not int or not 0 <= q < self.program.locations for q in self.finals)
            or not isinstance(cast(object, self.selection), Selection)
        ):
            raise ContractError("Invalid Boolean terminal observation or successor selection.")

    @property
    def schema(self) -> MachineSchema:
        return register_schema(
            self.program.domain, len(self.program.fields), self.selection, fields=self.program.config_types
        )

    @property
    def observation_roots(self) -> tuple[Value[object], ...]:
        return GuardedRoots(self.terminal if self.finals else None).required(self.program)

    @property
    def evaluable(self) -> bool:
        return self.program.evaluable and self.program.can_evaluate(self.observation_roots)

    def prune_rules(self, evaluation: Evaluation) -> Self:
        program = self.program.prune_rules(evaluation)
        finals = self.finals if GuardedRoots(self.terminal).enabled(program) else frozenset[int]()
        terminal = self.terminal if finals else None
        if program is self.program and finals == self.finals and terminal is self.terminal:
            return self
        evaluation.consume(operations=1, bytes=64)
        return replace(self, program=program, finals=finals, terminal=terminal)

    def with_program(self, program: ConfigProgram, roots: tuple[Value[object], ...]) -> Self:
        if len(roots) != int(self.terminal is not None):
            raise ContractError("Boolean observation roots do not match its terminal condition.")
        return replace(self, program=program, terminal=cast(Value[bool], roots[0]) if roots else None)

    def observe(self, evaluation: Evaluation) -> None:
        self.program.observe(evaluation)
        evaluation.observe(("register-acceptance", self._identity), bytes=32 + 8 * len(self.finals))

    def accepts(self, word: tuple[int, ...], evaluation: Evaluation) -> bool:
        self.observe(evaluation)
        for position, event in enumerate(word):
            evaluation.consume(operations=1)
            if not self.program.encoding.contains(event):
                message = "Register input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
            evaluation.consume(operations=max(1, (event.bit_length() + 31) // 32))
        evaluation.consume(bytes=64 + 24 * self.program.locations)
        rows: list[list[int]] = [[] for _ in range(self.program.locations)]
        for index, rule in enumerate(self.program.rules):
            evaluation.consume(operations=1, bytes=8)
            rows[rule.source].append(index)
        evaluation.consume(states=1, bytes=160 + 8 * len(self.program.fields))
        queue = deque([(0, self.program.initial)])
        seen = {(0, self.program.key(self.program.initial, evaluation))}
        failure: Undefined | None = None

        def undefined(error: Undefined) -> None:
            nonlocal failure
            # Existence has the order reject < undefined < accept. Only a
            # semantic failure of this path can be deferred, never a broken
            # provider contract, missing implementation or exhausted budget.
            if self.selection is not Selection.EXISTENTIAL or error.diagnostic.cleanup_failed:
                raise error
            if failure is None:
                evaluation.consume(bytes=64)
                failure = error

        while queue:
            position, config = queue.popleft()
            values = self.program.evaluate(
                config.values,
                word[position] if position < len(word) else None,
                evaluation,
            )
            values.locate(position=position, location=config.location)
            if position == len(word) and config.location in self.finals:
                assert self.terminal is not None
                try:
                    if values[self.terminal.index]:
                        return True
                except Undefined as error:
                    undefined(error)
            evaluation.consume(bytes=24)
            enabled: list[int] = []
            for index in rows[config.location]:
                rule = self.program.rules[index]
                values.locate(rule=index)
                evaluation.consume(operations=1)
                if rule.consumption is not Consumption.EPSILON and position == len(word):
                    continue
                try:
                    applicable = values[rule.guard.index]
                except Undefined as error:
                    undefined(error)
                    continue
                if applicable:
                    evaluation.consume(bytes=8)
                    enabled.append(index)
                    if self.selection is Selection.PRIORITY:
                        break
            if self.selection is Selection.UNIQUE and len(enabled) > 1:
                values.locate(rule=enabled[1])
                rule = self.program.rules[enabled[1]]
                message = "Unique register selection encountered overlapping enabled rules."
                raise ContractError(
                    message, diagnostic=values.diagnostic(rule.guard.index, message, "selection-overlap")
                )
            for index in enabled:
                rule = self.program.rules[index]
                evaluation.consume(bytes=64 + 8 * len(self.program.fields), operations=len(self.program.fields))
                try:
                    updated = self.program.update(index, values)
                except Undefined as error:
                    undefined(error)
                    continue
                next_ = position + int(rule.consumption is Consumption.ONE), RegisterConfig(rule.target, updated)
                key = next_[0], self.program.key(next_[1], evaluation)
                evaluation.consume(transitions=1)
                if key not in seen:
                    evaluation.consume(states=1, bytes=64)
                    seen.add(key)
                    queue.append(next_)
        if failure is not None:
            raise failure
        return False


class RegisterAcceptanceBuilder[S: Hashable, R](ConfigBuilder[S, R]):
    def __init__(
        self,
        domain: InputDomain[S],
        fields: tuple[str | ConfigField[object], ...],
        finish: Callable[[MachineIR], R],
        selection: Selection = Selection.EXISTENTIAL,
        *,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
    ) -> None:
        super().__init__(domain, fields, finish, expressions=expressions, domains=domains, values=values)
        self._selection = selection
        self._finals: set[int] = set()

    def set_final(self, state: ControlLocation) -> None:
        self._require_state(state)
        self._finals.add(state.index)

    def finish(self, *, accept: Value[bool]) -> R:
        self._require_open()
        self._region.require_value(accept)
        if accept.type != self._boolean:
            raise ConstructionError("Register terminal condition must be Boolean.")
        relation = RegisterRelation(self._finish_program(), frozenset(self._finals), accept, self._selection)
        return self._finish(MachineIR.from_relation(relation))


class RegisterBuilder[S: Hashable, R](RegisterAcceptanceBuilder[S, R]):
    def set_initial(self, state: ControlLocation, *, values: tuple[object, ...]) -> None:
        self._set_initial(state, values=values)

    def transition(
        self,
        *,
        source: ControlLocation,
        target: ControlLocation,
        guard: Value[bool],
        updates: Mapping[str, Value[object]],
        consumption: Consumption = Consumption.ONE,
    ) -> None:
        self._transition(source=source, target=target, guard=guard, updates=updates, consumption=consumption)


def install_checkers(registry: Checkers | None = None) -> None:
    from naughtynodes.foundation import Snapshot
    from naughtynodes.machine.config_analysis import install
    from naughtynodes.machine.register_output import RegisterOutputRelation
    from naughtynodes.properties import (
        Assessment,
        Checker,
        FiniteConfigurations,
        FiniteControl,
        Property,
        Scope,
        Verdict,
        default_checkers,
    )

    registry = default_checkers() if registry is None else registry
    install(registry)
    for scope in Scope:
        for property_ in (FiniteControl.within(scope), FiniteConfigurations.within(scope)):
            definition = DefinitionKey("naughtynodes.config", f"{property_.definition.name}.{scope.name}")
            if registry.contains(definition):
                continue

            def inspect(
                snapshot: Snapshot[object], _evaluation: Evaluation, property_: Property[object] = property_
            ) -> Assessment:
                assert isinstance(snapshot.body, MachineBody) and isinstance(
                    snapshot.body.relation, (RegisterRelation, RegisterOutputRelation)
                )
                relation = snapshot.body.relation
                finite = all(
                    t.definition != DefinitionKey("naughtynodes", "natural-register")
                    and isinstance(binding := relation.program.representation(t), ScalarEncoding)
                    and binding.finite
                    for t in relation.program.config_types
                )
                if property_.definition == FiniteControl.definition or finite:
                    return Assessment(Verdict.PROVEN)
                return Assessment(
                    Verdict.REFUTED
                    if property_.scope is Scope.ALL_CONFIGS
                    and all(
                        isinstance(relation.program.representation(t), ScalarEncoding)
                        for t in relation.program.field_types
                    )
                    else Verdict.UNKNOWN,
                    "Unbounded fields do not determine reachable cardinality.",
                )

            registry.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    inspect,
                    priority=10,
                    supports=lambda snapshot: (
                        isinstance(snapshot.body, MachineBody)
                        and isinstance(snapshot.body.relation, (RegisterRelation, RegisterOutputRelation))
                    ),
                ),
                trusted=True,
            )


def acceptance_kernels() -> Kernels[MachineBody, tuple[int, ...], bool]:
    from naughtynodes.algorithms import Kernel
    from naughtynodes.foundation import Snapshot
    from naughtynodes.machine.operations import ACCEPTS

    def inputs(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> DefinitionKey:
        evaluation.consume(operations=1)
        relation = snapshot.body.relation
        if not isinstance(relation, RegisterRelation):
            raise MissingImplementation("No register input representation for this relation.")
        return relation.program.encoding.format(INDEX_WORD_INPUT)

    result = Kernels[MachineBody, tuple[int, ...], bool](ACCEPTS, STAGE, result=BOOLEAN_RESULT, inputs=inputs)

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        relation = snapshot.body.relation
        assert isinstance(relation, RegisterRelation)
        return relation.accepts(word, evaluation)

    result.register(
        Kernel(
            DefinitionKey("naughtynodes.config", "reference-accepts"),
            lambda snapshot: isinstance(snapshot.body.relation, RegisterRelation) and snapshot.body.relation.evaluable,
            run,
        )
    )
    return result
