"""Deterministic marker programs; capture boundaries are the cursor before consumption or at EOF."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self, cast
from uuid import UUID, uuid4

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, Snapshot, Stage, Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Call, IRHandle, OperationContract, Ref
from naughtynodes.foundation.ir import Transaction
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.captures import CAPTURE_RESULT, CaptureMatch, Span, capture_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class BoundaryMark:
    domain: Type[object]
    group: int
    closing: bool


@dataclass(frozen=True, slots=True)
class CaptureEdge:
    symbol: int
    target: int
    marks: tuple[BoundaryMark, ...] = ()


@dataclass(frozen=True, slots=True)
class CaptureBody:
    domain: Type[object]
    groups: Type[object]
    rows: tuple[tuple[CaptureEdge, ...], ...]
    finals: tuple[tuple[BoundaryMark, ...] | None, ...]
    initial: int
    _identity: UUID = field(default_factory=uuid4, init=False, repr=False, compare=False)

    @property
    def schema(self) -> MachineSchema:
        return capture_schema(self.domain, self.groups)

    @property
    def observation(self) -> Observation | None:
        return self.schema.observation

    def observe(self, evaluation: Evaluation) -> None:
        if evaluation.has_observed(("capture", self._identity)):
            return
        transitions, size = 0, 64 + 16 * len(self.rows)
        for row, final in zip(self.rows, self.finals, strict=True):
            evaluation.consume(operations=1 + len(row))
            transitions += len(row)
            size += sum(24 + 16 * len(edge.marks) for edge in row)
            size += 0 if final is None else 16 * len(final)
        evaluation.observe(
            ("capture", self._identity),
            states=len(self.rows),
            transitions=transitions,
            bytes=size,
        )

    def validate(self, evaluation: Evaluation) -> None:
        size, count = self.domain.context.domain_size(self.domain), self.groups.context.domain_size(self.groups)
        if (
            self.domain.context is not self.groups.context
            or size is None
            or count is None
            or type(self.rows) is not tuple
            or type(self.finals) is not tuple
            or len(self.rows) != len(self.finals)
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
        ):
            raise ContractError("Invalid capture program dimensions.")
        names = self.groups.context.domain_values(self.groups)
        evaluation.consume(operations=count)
        if names is None or any(type(name) is not str or not name for name in names):
            raise ContractError("Capture groups need nonempty string names.")
        for row, final in zip(self.rows, self.finals, strict=True):
            if type(row) is not tuple:
                raise ContractError("Capture rows must be immutable.")
            evaluation.consume(operations=len(row), bytes=16 * len(row))
            for edge in row:
                if (
                    type(edge) is not CaptureEdge
                    or type(edge.symbol) is not int
                    or not 0 <= edge.symbol < size
                    or type(edge.target) is not int
                    or not 0 <= edge.target < len(self.rows)
                    or type(edge.marks) is not tuple
                ):
                    raise ContractError("Capture edge is outside its domain.")
            if len({edge.symbol for edge in row}) != len(row):
                raise ContractError("Capture input guards must be disjoint.")
            for marks in (*(edge.marks for edge in row), final):
                if marks is None:
                    continue
                if type(marks) is not tuple:
                    raise ContractError("Capture marks must be immutable.")
                for mark in marks:
                    evaluation.consume(operations=1)
                    if (
                        type(mark) is not BoundaryMark
                        or mark.domain != self.groups
                        or type(mark.group) is not int
                        or not 0 <= mark.group < count
                        or type(mark.closing) is not bool
                    ):
                        raise ContractError("Invalid capture boundary mark.")
        evaluation.consume(states=1, bytes=64 + 8 * count)
        initial = self.initial, (0,) * count
        pending, seen = [initial], {initial}
        for q, phases in pending:
            final = self.finals[q]
            if final is not None and 1 in self._advance(phases, final, evaluation):
                raise ContractError("An accepting capture path leaves a group open.")
            for edge in self.rows[q]:
                following = edge.target, self._advance(phases, edge.marks, evaluation)
                evaluation.consume(operations=1, transitions=1)
                if following not in seen:
                    evaluation.consume(states=1, bytes=64 + 8 * count)
                    seen.add(following)
                    pending.append(following)

    @staticmethod
    def _advance(phases: tuple[int, ...], marks: tuple[BoundaryMark, ...], evaluation: Evaluation) -> tuple[int, ...]:
        evaluation.consume(operations=1 + len(phases), bytes=16 * len(phases))
        result = list(phases)
        for mark in marks:
            evaluation.consume(operations=1)
            expected = 1 if mark.closing else 0
            if result[mark.group] != expected:
                raise ContractError("A capture group must open once, then close once, on each path.")
            result[mark.group] += 1
        return tuple(result)

    def match(self, word: tuple[int, ...], evaluation: Evaluation) -> CaptureMatch | None:
        names = self.groups.context.domain_values(self.groups)
        size = self.domain.context.domain_size(self.domain)
        assert names is not None and size is not None
        evaluation.consume(bytes=16 * len(names))
        starts: list[int | None] = [None] * len(names)
        ends: list[int | None] = [None] * len(names)

        def mark_all(marks: tuple[BoundaryMark, ...], position: int) -> None:
            for mark in marks:
                evaluation.consume(operations=1, bytes=8)
                (ends if mark.closing else starts)[mark.group] = position

        # Validate the complete argument even if an earlier prefix rejects.
        for i, symbol in enumerate(word):
            evaluation.consume(operations=1)
            if type(symbol) is not int or not 0 <= symbol < size:
                message = "Capture input is outside its domain."
                raise ContractError(message, diagnostic=Diagnostic("input-domain", message, (("position", str(i)),)))
        state = self.initial
        for position, symbol in enumerate(word):
            selected: CaptureEdge | None = None
            for edge in self.rows[state]:
                evaluation.consume(operations=1)
                if edge.symbol == symbol:
                    selected = edge
                    break
            if selected is None:
                return None
            mark_all(selected.marks, position)
            state = selected.target
        final = self.finals[state]
        if final is None:
            return None
        mark_all(final, len(word))
        evaluation.consume(bytes=48 + 48 * len(names))
        groups = tuple(
            (cast(str, name), None if end is None else Span(cast(int, start), end))
            for name, start, end in zip(names, starts, ends, strict=True)
        )
        result = CaptureMatch(Span(0, len(word)), groups)
        CAPTURE_RESULT.check(self.schema.output, result, evaluation)
        return result


def _publish(context: Context, body: CaptureBody, evaluation: Evaluation) -> None:
    if body.domain.context is not context:
        raise ContractError("Capture body belongs to another context.")
    require_immutable(body, evaluation)
    body.validate(evaluation)


STAGE = Stage(DefinitionKey("naughtynodes", "capture-program"), CaptureBody, validate=_publish)


@dataclass(frozen=True, slots=True)
class CaptureIR(IRHandle[CaptureBody]):
    domain: Type[object]
    groups: Type[object]

    @property
    def schema(self) -> MachineSchema:
        return capture_schema(self.domain, self.groups)

    def __post_init__(self) -> None:
        if (
            self.reference.stage != STAGE
            or self.domain.context is not self.context
            or self.groups.context is not self.context
        ):
            raise ContractError("Invalid capture stage or domains.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[CaptureBody]:
        snapshot = super(CaptureIR, self).inspect_snapshot(evaluation)
        if snapshot.body.schema != self.schema:
            raise ContractError("Capture execution changed its domains.")
        snapshot.body.observe(evaluation)
        return snapshot


@dataclass(frozen=True, slots=True)
class CaptureState:
    owner: UUID
    index: int


class CaptureBuilder[S: Hashable, R]:
    def __init__(self, domain: FiniteSymbols[S], groups: tuple[str, ...], finish: Callable[[CaptureIR], R]) -> None:
        if (
            type(groups) is not tuple
            or any(type(g) is not str or not g for g in groups)
            or len(set(groups)) != len(groups)
        ):
            raise ContractError("Capture groups need distinct nonempty names.")
        self.domain, self.groups, self._finish = domain, FiniteSymbols(groups, context=domain.context), finish
        self._owner, self._open = uuid4(), True
        self._rows: list[list[CaptureEdge]] = []
        self._finals: list[tuple[BoundaryMark, ...] | None] = []
        self._initial: int | None = None

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._open = False

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("Capture builder is closed.")

    def _state(self, state: CaptureState) -> int:
        self._require_open()
        if state.owner != self._owner or type(state.index) is not int or not 0 <= state.index < len(self._rows):
            raise ConstructionError("Capture state belongs to another builder.")
        return state.index

    def state(self) -> CaptureState:
        self._require_open()
        self._rows.append([])
        self._finals.append(None)
        return CaptureState(self._owner, len(self._rows) - 1)

    def begin(self, name: str) -> BoundaryMark:
        self._require_open()
        return BoundaryMark(self.groups.type, self.groups.index(name), False)

    def end(self, name: str) -> BoundaryMark:
        self._require_open()
        return BoundaryMark(self.groups.type, self.groups.index(name), True)

    def set_initial(self, state: CaptureState) -> None:
        self._initial = self._state(state)

    def set_final(self, state: CaptureState, *, marks: tuple[BoundaryMark, ...] = ()) -> None:
        self._finals[self._state(state)] = marks

    def transition(
        self, *, source: CaptureState, target: CaptureState, input: S, marks: tuple[BoundaryMark, ...] = ()
    ) -> None:
        origin, destination = self._state(source), self._state(target)
        self._rows[origin].append(CaptureEdge(self.domain.index(input), destination, marks))

    def finish(self) -> R:
        self._require_open()
        if self._initial is None:
            raise ConstructionError("Capture construction needs an initial state.")
        body = CaptureBody(
            self.domain.type,
            self.groups.type,
            tuple(tuple(row) for row in self._rows),
            tuple(self._finals),
            self._initial,
        )
        self._open = False

        def execute(evaluation: Evaluation) -> Snapshot[CaptureBody]:
            return Transaction[CaptureBody](self.domain.context, STAGE, lambda _: None).commit(
                body, evaluation=evaluation
            )

        reference = Ref.deferred(
            Call(
                self.domain.context,
                OperationContract(DefinitionKey("naughtynodes.capture", "construct"), (), STAGE),
                (),
                execute,
                lambda _: None,
                observation=body.observation,
            )
        )
        return self._finish(CaptureIR(reference, self.domain.type, self.groups.type))
