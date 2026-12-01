"""Atomic graph editing of an explicit finite Machine relation, with transaction-scoped locations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Self
from uuid import UUID, uuid4

from naughtynodes._native import AcceptorDraft, AcceptorStorage, StateHandle
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.native import observe
from naughtynodes.machine.repr import FiniteRelation, MachineIR


@dataclass(frozen=True, slots=True)
class Location:
    owner: UUID
    index: int


class MachineRewriter:
    def __init__(self, source: MachineIR, evaluation: Evaluation) -> None:
        body = evaluation.snapshot(source).body
        relation = body.relation
        if not isinstance(relation, FiniteRelation) or not isinstance(relation.storage, AcceptorStorage):
            raise MissingImplementation("Graph editing requires explicit all-config finite storage.")
        self._source = source
        self._evaluation = evaluation
        self._owner = uuid4()
        self._open = True
        storage = relation.storage
        self._rows: dict[int, list[tuple[int | None, int]]] = {}
        self._finals: set[int] = set()
        self._consume(operations=1, bytes=96)
        try:
            for state in range(storage.state_count):
                self._consume(operations=1, states=1, bytes=48)
                row: list[tuple[int | None, int]] = []
                self._rows[state] = row
                for arc in relation.successors(state, evaluation):
                    self._consume(operations=1, transitions=1, bytes=24)
                    row.append((arc.input, arc.target))
                if relation.accepting(state, evaluation):
                    self._consume(bytes=16)
                    self._finals.add(state)
        except Exception:
            self.close()
            raise
        self._initial = storage.initial
        self._next = storage.state_count

    def _consume(self, *, operations: int = 0, states: int = 0, transitions: int = 0, bytes: int = 0) -> None:
        try:
            self._evaluation.consume(operations=operations, states=states, transitions=transitions, bytes=bytes)
        except ResourceLimit:
            self.close()
            raise

    def close(self) -> None:
        self._open = False
        self._rows.clear()
        self._finals.clear()

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The graph transaction is closed.")

    def _location(self, location: Location) -> int:
        self._require_open()
        if location.owner != self._owner or location.index not in self._rows:
            raise ConstructionError("Control location is foreign or has been removed.")
        return location.index

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def location(self, index: int) -> Location:
        self._require_open()
        if type(index) is not int or index not in self._rows:
            raise ConstructionError("Unknown control location.")
        return Location(self._owner, index)

    def add_state(self) -> Location:
        self._require_open()
        self._consume(operations=1, states=1, bytes=48)
        index = self._next
        self._next += 1
        self._rows[index] = []
        return self.location(index)

    def set_initial(self, location: Location) -> None:
        index = self._location(location)
        self._consume(operations=1)
        self._initial = index

    def set_final(self, location: Location, final: bool = True) -> None:
        index = self._location(location)
        self._consume(operations=1, bytes=16 if final and index not in self._finals else 0)
        if final:
            self._finals.add(index)
        else:
            self._finals.discard(index)

    def remove_state(self, location: Location) -> None:
        index = self._location(location)
        self._consume(operations=1)
        del self._rows[index]
        self._finals.discard(index)

    def clear_transitions(self, location: Location) -> None:
        index = self._location(location)
        self._consume(operations=1, bytes=16)
        self._rows[index] = []

    def transition(self, *, source: Location, input: int | None, target: Location) -> None:
        origin, destination = self._location(source), self._location(target)
        size = self._source.context.domain_size(self._source.schema.input)
        if input is not None and (type(input) is not int or size is None or not 0 <= input < size):
            raise ContractError("Graph label is outside the input domain.")
        self._consume(operations=1, transitions=1, bytes=24)
        self._rows[origin].append((input, destination))

    def retain_locations(self, locations: Iterable[Location]) -> None:
        """Keep an induced subgraph, validating all handles before changing the draft."""
        self._require_open()
        self._consume(bytes=48)
        retained: set[int] = set()
        for location in locations:
            self._consume(operations=1, bytes=32)
            retained.add(self._location(location))
        if self._initial not in retained:
            raise ConstructionError("Retaining locations must keep the initial control location.")
        self._consume(operations=len(self._rows), bytes=48 * len(retained))
        rows: dict[int, list[tuple[int | None, int]]] = {}
        for state, row in self._rows.items():
            if state not in retained:
                continue
            kept: list[tuple[int | None, int]] = []
            for edge in row:
                self._consume(operations=1)
                if edge[1] in retained:
                    self._consume(bytes=8)
                    kept.append(edge)
            rows[state] = kept
        self._rows = rows
        self._finals.intersection_update(retained)

    def commit(self) -> MachineIR:
        self._require_open()
        self._open = False  # Failure closes the draft; no partially constructed snapshot escapes.
        evaluation = self._evaluation
        draft: AcceptorDraft | None = None
        try:
            if self._initial not in self._rows:
                raise ConstructionError("Graph contains a dangling initial location or transition.")
            edges = 0
            for row in self._rows.values():
                self._consume(operations=1)
                for _, target in row:
                    self._consume(operations=1)
                    if target not in self._rows:
                        raise ConstructionError("Graph contains a dangling initial location or transition.")
                    edges += 1
            size = AcceptorStorage.storage_size(len(self._rows), edges)
            evaluation.ensure_available(bytes=size + 32 * len(self._rows))
            base = AcceptorStorage.storage_size(0, 0)
            state_bytes = AcceptorStorage.storage_size(1, 0) - base
            edge_bytes = AcceptorStorage.storage_size(0, 1) - base
            self._consume(operations=1, bytes=base)
            draft = AcceptorDraft(self._source.context.native, self._source.schema.input.identity)
            states: dict[int, StateHandle] = {}
            for state in self._rows:
                self._consume(operations=1, bytes=32 + state_bytes)
                states[state] = draft.state()
            draft.set_initial(states[self._initial])
            for state in self._finals:
                self._consume(operations=1)
                draft.set_final(states[state])
            for state, row in self._rows.items():
                for label, target in row:
                    self._consume(operations=1, bytes=edge_bytes)
                    draft.transition(states[state], None if label is None else draft.symbol(label), states[target])
            self._consume(operations=1 + len(self._rows) + edges)
            storage = draft.finish()
            # Logical states/edges and the resident allocation were charged as
            # the draft was built; later consumers must not charge them twice.
            observe(evaluation, storage.identity, states=0, transitions=0, bytes=0)
            self._consume(operations=1, bytes=64)
            result = MachineIR.from_storage(self._source.schema.input, storage)
            evaluation.snapshot(result)
            return result
        finally:
            if draft is not None:
                draft.close()
            self.close()
