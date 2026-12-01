"""A separate target IR and reference runtime for interval bytecode."""

from collections.abc import Iterable
from dataclasses import dataclass
from json import loads
from typing import cast

from naughtynodes.foundation import Context, Evaluation, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import IRHandle, ResourceBudget
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import require_immutable

FORMAT = DefinitionKey("nn_demo", "interval-program")
MIN_EVENT, END_EVENT = -(1 << 63), 1 << 63


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ContractError("Expected an interval bytecode array.")
    return cast(list[object], value)


def _integer(value: object) -> int:
    if type(value) is not int:
        raise ContractError("Expected an interval bytecode integer.")
    return value


@dataclass(frozen=True, slots=True)
class IntervalProgram:
    initial: int
    finals: frozenset[int]
    rows: tuple[tuple[tuple[int, int, int], ...], ...]
    observation: Observation | None = None

    def __post_init__(self) -> None:
        if (
            type(self.rows) is not tuple
            or not self.rows
            or type(self.finals) is not frozenset
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or any(type(q) is not int or not 0 <= q < len(self.rows) for q in self.finals)
        ):
            raise ContractError("Invalid interval program control references.")
        for row in self.rows:
            if type(row) is not tuple:
                raise ContractError("Program instructions must be immutable.")
            for instruction in row:
                if type(instruction) is not tuple or len(instruction) != 3:
                    raise ContractError("Invalid interval instruction.")
                lo, hi, target = instruction
                if (
                    type(lo) is not int
                    or type(hi) is not int
                    or type(target) is not int
                    or not MIN_EVENT <= lo < hi <= END_EVENT
                    or not 0 <= target < len(self.rows)
                ):
                    raise ContractError("Invalid interval instruction operands.")

    def execute(self, word: Iterable[int], evaluation: Evaluation) -> bool:
        evaluation.observe((FORMAT, self), states=len(self.rows), transitions=sum(map(len, self.rows)))
        states = {self.initial}
        for value in word:
            evaluation.consume(operations=1)
            if type(value) is not int or not MIN_EVENT <= value < END_EVENT:
                raise ContractError("Expected a signed 64-bit integer event.")
            following: set[int] = set()
            for state in states:
                for lo, hi, target in self.rows[state]:
                    evaluation.consume(operations=1)
                    if lo <= value < hi:
                        following.add(target)
            states = following
        return bool(states & self.finals)

    def accepts(
        self, word: Iterable[int], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        return self.execute(word, Evaluation.request(budget, evaluation))


def decode(payload: bytes, evaluation: Evaluation) -> IntervalProgram:
    evaluation.consume(operations=len(payload))
    raw: object = loads(payload)
    parts = _array(raw)
    if len(parts) != 3:
        raise ContractError("Invalid interval bytecode header.")
    rows: list[tuple[tuple[int, int, int], ...]] = []
    for raw_row in _array(parts[2]):
        row: list[tuple[int, int, int]] = []
        for raw_instruction in _array(raw_row):
            instruction = _array(raw_instruction)
            if len(instruction) != 3:
                raise ContractError("Invalid interval bytecode instruction.")
            row.append((_integer(instruction[0]), _integer(instruction[1]), _integer(instruction[2])))
        rows.append(tuple(row))
    return IntervalProgram(_integer(parts[0]), frozenset(_integer(q) for q in _array(parts[1])), tuple(rows))


def _publish(context: Context, program: IntervalProgram, evaluation: Evaluation) -> None:
    require_immutable(program, evaluation)
    if program.observation is not None and (
        program.observation.input.context is not context or program.observation.result.context is not context
    ):
        raise ContractError("Interval program observation belongs to another context.")


STAGE = Stage(FORMAT, IntervalProgram, validate=_publish)


@dataclass(frozen=True, slots=True)
class IntervalProgramIR(IRHandle[IntervalProgram]):
    def __post_init__(self) -> None:
        if self.reference.stage != STAGE:
            raise ContractError("Expected interval program target IR.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[IntervalProgram]:
        snapshot = super(IntervalProgramIR, self).inspect_snapshot(evaluation)
        program = snapshot.body
        evaluation.observe(
            (FORMAT, snapshot.identity), states=len(program.rows), transitions=sum(map(len, program.rows))
        )
        return snapshot
