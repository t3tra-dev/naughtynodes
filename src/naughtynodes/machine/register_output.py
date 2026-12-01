"""Machine value emissions over the same old config used by guards and simultaneous updates."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, replace
from typing import Self, cast
from uuid import UUID, uuid4

from naughtynodes.algebra.output_monoids import Word, WordValue, word_type
from naughtynodes.algebra.symbol_spaces import InputDomain, ScalarDomain
from naughtynodes.foundation import Evaluation, Type, Value
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, Diagnostic
from naughtynodes.machine.config import ConfigField, ConfigRule, ExpressionValues, ValueEncoding, expression_types
from naughtynodes.machine.configuration import ConfigBuilder, ConfigProgram, ControlLocation, GuardedRoots
from naughtynodes.machine.repr import MachineIR
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.semantics.words import register_output_schema
from naughtynodes.transition import Consumption, MachineSchema, Selection


@dataclass(frozen=True, slots=True)
class ValueEmission[S: Hashable]:
    domain: Type[S]
    value: Value[WordValue]

    def __post_init__(self) -> None:
        if self.value.type != word_type(self.domain):
            raise ContractError("Value emissions require a word expression in their output domain.")

    def evaluate(self, values: ExpressionValues) -> tuple[int, ...]:
        value = values[self.value.index]
        if not isinstance(value, Word):
            raise ContractError("Value emission evaluated outside its word domain.")
        word = cast(Word[Hashable], value)
        if word.domain != self.domain:
            raise ContractError("Value emission evaluated outside its word domain.")
        values.evaluation.consume(operations=1 + len(word.indices), bytes=8 * len(word.indices))
        return word.indices


@dataclass(frozen=True, slots=True)
class RegisterOutputRelation:
    program: ConfigProgram
    selection: Selection
    output_domain: Type[object]
    terminal: Value[bool] | None
    emissions: tuple[ValueEmission[object], ...]
    terminals: tuple[ValueEmission[object] | None, ...]
    _identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            self.selection not in (Selection.UNIQUE, Selection.PRIORITY)
            or any(rule.consumption is not Consumption.ONE for rule in self.program.rules)
            or type(self.emissions) is not tuple
            or len(self.emissions) != len(self.program.rules)
            or type(self.terminals) is not tuple
            or len(self.terminals) != self.program.locations
        ):
            raise ContractError(
                "Value transducers require real-time unique or priority selection and matching outputs."
            )
        if self.terminal is not None:
            self.program.region.require_value(self.terminal)
        if (self.terminal is None and any(word is not None for word in self.terminals)) or (
            self.terminal is not None and self.terminal.type != expression_types(self.program.domain.context)[1]
        ):
            raise ContractError("Value terminal condition must be Boolean.")
        self.program.scalar(self.output_domain)
        for output in (*self.emissions, *self.terminals):
            if output is not None:
                if output.domain != self.output_domain:
                    raise ContractError("Value emission belongs to another domain.")
                self.program.region.require_value(output.value)

    @property
    def schema(self) -> MachineSchema:
        return register_output_schema(
            self.program.domain, self.program.config_types, self.selection, self.output_domain
        )

    @property
    def observation_roots(self) -> tuple[Value[object], ...]:
        terminal = self.terminal if any(word is not None for word in self.terminals) else None
        roots = GuardedRoots(terminal).required(self.program)
        return (
            roots
            + tuple(self.emissions[i].value for i in self.program.live_rules)
            + tuple(word.value for word in self.terminals if word is not None and roots)
        )

    @property
    def evaluable(self) -> bool:
        return self.program.evaluable and self.program.can_evaluate(self.observation_roots)

    def prune_rules(self, evaluation: Evaluation) -> Self:
        program = self.program.prune_rules(evaluation)
        active = GuardedRoots(self.terminal).enabled(program) and any(word is not None for word in self.terminals)
        terminal = self.terminal if active else None
        if program is self.program and terminal is self.terminal:
            return self
        evaluation.consume(
            operations=len(self.program.live_rules) + len(self.terminals),
            bytes=64 + 8 * (len(self.program.live_rules) + len(self.terminals)),
        )
        return replace(
            self,
            program=program,
            terminal=terminal,
            emissions=tuple(self.emissions[i] for i in self.program.live_rules),
            terminals=self.terminals if active else (None,) * len(self.terminals),
        )

    def with_program(self, program: ConfigProgram, roots: tuple[Value[object], ...]) -> Self:
        cursor = int(self.terminal is not None)

        def rebuild(word: ValueEmission[object]) -> ValueEmission[object]:
            nonlocal cursor
            value = roots[cursor]
            cursor += 1
            return ValueEmission(word.domain, cast(Value[WordValue], value))

        emissions = tuple(rebuild(word) for word in self.emissions)
        terminals = tuple(None if word is None else rebuild(word) for word in self.terminals)
        if cursor != len(roots):
            raise ContractError("Output observation roots do not match its words.")
        return replace(
            self,
            program=program,
            terminal=cast(Value[bool], roots[0]) if self.terminal is not None else None,
            emissions=emissions,
            terminals=terminals,
        )

    def observe(self, evaluation: Evaluation) -> None:
        self.program.observe(evaluation)
        evaluation.observe(
            ("register-output", self._identity),
            bytes=32 + 24 * (len(self.emissions) + len(self.terminals)),
        )

    def reference(self, word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        self.observe(evaluation)
        for position, symbol in enumerate(word):
            evaluation.consume(operations=1)
            if not self.program.encoding.contains(symbol):
                message = "Value transducer input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        current = self.program.initial
        output: list[int] = []

        def emit(emission: ValueEmission[object], values: ExpressionValues) -> None:
            for value in emission.evaluate(values):
                evaluation.consume(operations=1, bytes=8)
                if type(value) is not int or not self.program.scalar(self.output_domain).contains(value):
                    message = "Value transducer emitted a value outside its output domain."
                    raise ContractError(
                        message, diagnostic=values.diagnostic(emission.value.index, message, "output-domain")
                    )
                output.append(value)

        for position, symbol in enumerate(word):
            values = self.program.evaluate(current.values, symbol, evaluation)
            values.locate(position=position, location=current.location)
            selected: int | None = None
            for i, rule in enumerate(self.program.rules):
                values.locate(rule=i)
                evaluation.consume(operations=1)
                if rule.source == current.location and values[rule.guard.index]:
                    if selected is not None:
                        message = "Unique value selection encountered overlapping rules."
                        raise ContractError(
                            message, diagnostic=values.diagnostic(rule.guard.index, message, "selection-overlap")
                        )
                    selected = i
                    if self.selection is Selection.PRIORITY:
                        break
            if selected is None:
                return None
            rule = self.program.rules[selected]
            evaluation.consume(operations=len(rule.updates), states=1, transitions=1, bytes=64 + 8 * len(rule.updates))
            updated = self.program.update(selected, values)
            emit(self.emissions[selected], values)
            current = RegisterConfig(rule.target, updated)
        values = self.program.evaluate(current.values, None, evaluation)
        values.locate(position=len(word), location=current.location)
        terminal = self.terminals[current.location]
        if terminal is None or self.terminal is None or not values[self.terminal.index]:
            return None
        emit(terminal, values)
        evaluation.consume(bytes=8 * len(output))
        return tuple(output)


class RegisterOutputBuilder[I: Hashable, O: Hashable, R](ConfigBuilder[I, R]):
    def __init__(
        self,
        domain: ScalarDomain[I],
        output_domain: ScalarDomain[O],
        fields: tuple[str | ConfigField[object], ...],
        finish: Callable[[MachineIR], R],
        selection: Selection = Selection.UNIQUE,
        *,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
    ) -> None:
        if selection not in (Selection.UNIQUE, Selection.PRIORITY):
            raise ConstructionError("Value transducers require unique or priority selection.")
        super().__init__(
            domain,
            fields,
            finish,
            expressions=expressions,
            domains=(*domains, cast(InputDomain[Hashable], output_domain)),
            values=values,
        )
        self.output_domain = output_domain
        self._selection = selection
        self._emissions: list[ValueEmission[object]] = []
        self._terminals: dict[int, ValueEmission[object]] = {}

    def emit(self, *values: Value[O] | Value[WordValue]) -> ValueEmission[O]:
        """Build one word expression from symbol expressions and word expressions."""
        self._require_open()
        words: list[Value[WordValue]] = []
        for value in values:
            self._region.require_value(value)
            if value.type == self.output_domain.type:
                word = self.singleton(value)
            elif value.type == word_type(self.output_domain.type):
                word = cast(Value[WordValue], value)
            else:
                raise ConstructionError("Emission expressions must have the output symbol or word type.")
            words.append(word)
        # Balance the convenience constructor; explicit concat still has the
        # structure requested by the caller, including shared subexpressions.
        while len(words) > 1:
            words = [
                self.concat(words[i], words[i + 1]) if i + 1 < len(words) else words[i] for i in range(0, len(words), 2)
            ]
        return ValueEmission(self.output_domain.type, words[0] if words else self.empty_word(self.output_domain.type))

    def _output(self, output: ValueEmission[O] | None) -> ValueEmission[O]:
        result = self.emit() if output is None else output
        if result.domain != self.output_domain.type:
            raise ConstructionError("Value emission belongs to another domain.")
        self._region.require_value(result.value)
        return result

    def set_initial(self, state: ControlLocation, *, values: tuple[object, ...]) -> None:
        self._set_initial(state, values=values)

    def set_final(self, state: ControlLocation, *, output: ValueEmission[O] | None = None) -> None:
        self._require_state(state)
        emission = self._output(output)
        self._terminals[state.index] = emission

    def transition(
        self,
        *,
        source: ControlLocation,
        target: ControlLocation,
        guard: Value[bool],
        updates: Mapping[str, Value[object]],
        output: ValueEmission[O] | None = None,
    ) -> None:
        emission = self._output(output)
        self._transition(source=source, target=target, guard=guard, updates=updates)
        self._emissions.append(emission)

    def finish(self, *, accept: Value[bool]) -> R:
        self._region.require_value(accept)
        program = self._finish_program()
        relation = RegisterOutputRelation(
            program,
            self._selection,
            self.output_domain.type,
            accept,
            tuple(self._emissions),
            tuple(self._terminals.get(i) for i in range(program.locations)),
        )
        return self._finish(MachineIR.from_relation(relation))
