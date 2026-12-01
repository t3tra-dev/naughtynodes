"""Transactional construction of finite Boolean acceptor snapshots."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from naughtynodes._native import AcceptorDraft, StateHandle, SymbolHandle
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.machine.repr import MachineIR

__all__ = ["MachineBuilder", "StateHandle", "Symbol"]


def from_rows(
    domain: Type[object],
    initial: int,
    finals: frozenset[int],
    rows: tuple[tuple[tuple[int, int], ...], ...],
    evaluation: Evaluation,
) -> MachineIR:
    """Publish an epsilon-free finite Boolean table after a model-specific construction."""
    size = domain.context.domain_size(domain)
    if size is None:
        raise ContractError("A finite table requires a finite input domain.")
    draft = AcceptorDraft(domain.context.native, domain.identity)
    try:
        states: list[StateHandle] = []
        for _ in rows:
            evaluation.consume(operations=1, states=1, bytes=32)
            states.append(draft.state())
        if type(initial) is not int or not 0 <= initial < len(states):
            raise ContractError("Invalid finite table initial config.")
        draft.set_initial(states[initial])
        for state in finals:
            evaluation.consume(operations=1)
            if type(state) is not int or not 0 <= state < len(states):
                raise ContractError("Invalid finite table final config.")
            draft.set_final(states[state])
        for source, row in enumerate(rows):
            for label, target in row:
                evaluation.consume(operations=1, transitions=1, bytes=24)
                if type(label) is not int or not 0 <= label < size:
                    raise ContractError("Invalid finite table input event.")
                if type(target) is not int or not 0 <= target < len(states):
                    raise ContractError("Invalid finite table target config.")
                draft.transition(states[source], draft.symbol(label), states[target])
        return MachineIR.from_storage(domain, draft.finish())
    finally:
        draft.close()


@dataclass(frozen=True, slots=True)
class Symbol[S]:
    type: Type[S]
    handle: SymbolHandle


class MachineBuilder[S: Hashable, R]:
    """The result factory supplies a model facade without a dependency on models."""

    def __init__(self, input_domain: FiniteSymbols[S], finish: Callable[[MachineIR], R]) -> None:
        self.input_domain = input_domain
        self._finish = finish
        self._draft = AcceptorDraft(input_domain.context.native, input_domain.type.identity)
        self._open = True

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The builder is closed.")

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
        return self._draft.state()

    def symbol(self, value: S) -> Symbol[S]:
        self._require_open()
        return Symbol(self.input_domain.type, self._draft.symbol(self.input_domain.index(value)))

    def set_initial(self, state: StateHandle) -> None:
        self._require_open()
        self._draft.set_initial(state)

    def set_final(self, state: StateHandle) -> None:
        self._require_open()
        self._draft.set_final(state)

    def transition(self, *, source: StateHandle, input: Symbol[S] | None, target: StateHandle) -> None:
        self._require_open()
        if input is not None and input.type != self.input_domain.type:
            raise ContractError("Transition symbol belongs to a different input domain.")
        self._draft.transition(source, input.handle if input is not None else None, target)

    def finish(self) -> R:
        self._require_open()
        storage = self._draft.finish()
        self._open = False
        return self._finish(MachineIR.from_storage(self.input_domain.type, storage))
