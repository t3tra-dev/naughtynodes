"""Transactional construction of a finite subsequential word transducer."""

from collections.abc import Callable, Hashable, Iterable
from types import TracebackType
from typing import Self, cast

from naughtynodes._native import AcceptorDraft, StateHandle, TransducerStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid, Word
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError
from naughtynodes.machine.repr import MachineIR, TransducerRelation
from naughtynodes.semantics.finite import Effect, Guard, Rule
from naughtynodes.semantics.words import Emission, subsequential_schema


class TransducerBuilder[I: Hashable, O: Hashable, R]:
    def __init__(
        self, input_domain: FiniteSymbols[I], output_domain: FiniteSymbols[O], finish: Callable[[MachineIR], R]
    ) -> None:
        self.input_domain = input_domain
        self.output_domain = output_domain
        self._schema = subsequential_schema(input_domain.type, output_domain.type)
        self._monoid = FreeMonoid(output_domain)
        self._draft = AcceptorDraft(input_domain.context.native, input_domain.type.identity)
        self._finish = finish
        self._states: list[StateHandle] = []
        self._emissions: list[tuple[int, ...]] = []
        self._final_outputs: list[tuple[int, ...]] = []
        self._occupied: set[tuple[int, int]] = set()
        self._open = True

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The transducer builder is closed.")

    def _require_state(self, state: StateHandle) -> None:
        self._require_open()
        if state.index >= len(self._states) or self._states[state.index].owner != state.owner:
            raise ConstructionError("State belongs to another transducer builder.")

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._open = False
        self._draft.close()

    def state(self) -> StateHandle:
        self._require_open()
        state = self._draft.state()
        self._states.append(state)
        self._final_outputs.append(())
        return state

    def guard(self, symbols: Iterable[I]) -> FinitePredicate[I]:
        self._require_open()
        return FinitePredicate(self.input_domain.type, frozenset(self.input_domain.index(symbol) for symbol in symbols))

    def symbol(self, symbol: I) -> FinitePredicate[I]:
        return self.guard((symbol,))

    def word(self, symbols: Iterable[O]) -> Word[O]:
        self._require_open()
        return self._monoid.word(symbols)

    def set_initial(self, state: StateHandle) -> None:
        self._require_state(state)
        self._draft.set_initial(state)

    def set_final(self, state: StateHandle, *, output: Word[O] | None = None) -> None:
        self._require_state(state)
        word = output if output is not None else self._monoid.empty()
        if word.domain != self.output_domain.type or word.encoding != self.output_domain.encoding:
            raise ContractError("Final emission belongs to another output monoid.")
        self._draft.set_final(state)
        self._final_outputs[state.index] = word.indices

    def transition(
        self,
        *,
        source: StateHandle,
        input: FinitePredicate[I],
        output: Word[O],
        target: StateHandle,
    ) -> None:
        if not isinstance(cast(object, input), FinitePredicate):
            raise ContractError("Subsequential transitions require a finite input guard; epsilon input is unsupported.")
        self.add(Rule(source, Guard(input), Effect(target), Emission(output)))

    def add(self, rule: Rule[StateHandle, I, O]) -> None:
        self._require_state(rule.source)
        self._require_state(rule.effect.target)
        guard, emission = rule.guard.predicate, rule.emission.word
        if not isinstance(guard, FinitePredicate):
            raise ContractError("This subsequential builder requires finite-set guards.")
        if guard.domain != self.input_domain.type or emission.domain != self.output_domain.type:
            raise ContractError("Guard and emission must use the transducer's declared domains.")
        if any((rule.source.index, symbol) in self._occupied for symbol in guard.indices):
            raise ContractError("Input guards must be disjoint at each location.")
        for symbol in sorted(guard.indices):
            self._draft.transition(rule.source, self._draft.symbol(symbol), rule.effect.target)
            self._occupied.add((rule.source.index, symbol))
            self._emissions.append(emission.indices)

    def finish(self) -> R:
        self._require_open()
        control = self._draft.finish()
        self._open = False
        storage = TransducerStorage(control, self.output_domain.type.identity, self._emissions, self._final_outputs)
        return self._finish(MachineIR.from_relation(TransducerRelation(self._schema, self.output_domain.type, storage)))
