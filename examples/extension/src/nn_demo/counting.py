"""Natural path weights with finite epsilon closure on an acyclic epsilon subgraph."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algebra.semiring import NATURAL, SEMIRING
from naughtynodes.foundation import Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, PreconditionError
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.weights import natural_weight_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class WeightedArc:
    label: int | None
    target: int
    weight: int = 1


@dataclass(frozen=True, slots=True)
class CountingRelation:
    domain: Type[object]
    initial: int
    finals: tuple[int, ...]
    rows: tuple[tuple[WeightedArc, ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)
    byte_count: int = field(init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.finals, self.rows))
        size = self.domain.context.domain_size(self.domain)
        if (
            type(self.initial) is not int
            or size is None
            or not 0 <= self.initial < len(self.rows)
            or len(self.finals) != len(self.rows)
        ):
            raise ContractError("Counting requires finite events and valid control references.")
        if any(type(weight) is not int or weight < 0 for weight in self.finals):
            raise ContractError("Terminal weights must be natural numbers.")
        for row in self.rows:
            for arc in row:
                if (
                    (arc.label is not None and (type(arc.label) is not int or not 0 <= arc.label < size))
                    or type(arc.target) is not int
                    or not 0 <= arc.target < len(self.rows)
                    or type(arc.weight) is not int
                    or arc.weight < 0
                ):
                    raise ContractError("Invalid weighted transition.")
        object.__setattr__(
            self,
            "byte_count",
            64
            + 16 * len(self.rows)
            + sum(32 + (arc.weight.bit_length() + 7) // 8 for row in self.rows for arc in row)
            + sum((weight.bit_length() + 7) // 8 for weight in self.finals),
        )

    @property
    def schema(self) -> MachineSchema:
        return natural_weight_schema(self.domain)

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.observe(
            self.identity, states=len(self.rows), transitions=sum(map(len, self.rows)), bytes=self.byte_count
        )

    def weight(self, word: tuple[int, ...], evaluation: Evaluation) -> int:
        NATURAL.require(SEMIRING)
        self.observe(evaluation)
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < size:
                message = "Weighted input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        order = epsilon_order(self, evaluation)
        if order is None:
            raise PreconditionError("Finite epsilon aggregation requires an acyclic epsilon subgraph.")

        def contribute(result: dict[int, int], state: int, value: int) -> None:
            evaluation.consume(operations=1, bytes=32 if state not in result else 0)
            result[state] = NATURAL.add(result.get(state, 0), value, evaluation)

        def closure(current: dict[int, int]) -> dict[int, int]:
            evaluation.consume(operations=len(current), bytes=32 * len(current))
            result = current.copy()
            for state in order:
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label is None:
                        contribute(result, arc.target, NATURAL.multiply(result.get(state, 0), arc.weight, evaluation))
            return result

        evaluation.consume(bytes=32)
        current = closure({self.initial: NATURAL.one})
        for label in word:
            following: dict[int, int] = {}
            for state, weight in current.items():
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label == label:
                        contribute(following, arc.target, NATURAL.multiply(weight, arc.weight, evaluation))
            current = closure(following)
        return NATURAL.aggregate(
            (NATURAL.multiply(weight, self.finals[state], evaluation) for state, weight in current.items()), evaluation
        )


def epsilon_order(relation: CountingRelation, evaluation: Evaluation) -> tuple[int, ...] | None:
    """Kahn order for *all* controls. A cycle rejects this algorithm, not the model's meaning."""
    evaluation.consume(operations=len(relation.rows), bytes=24 * len(relation.rows))
    degrees = [0] * len(relation.rows)
    for row in relation.rows:
        evaluation.consume(operations=1)
        for arc in row:
            evaluation.consume(operations=1)
            if arc.label is None:
                degrees[arc.target] += 1
    order = [state for state, degree in enumerate(degrees) if degree == 0]
    for state in order:
        evaluation.consume(operations=1)
        for arc in relation.rows[state]:
            evaluation.consume(operations=1)
            if arc.label is None:
                degrees[arc.target] -= 1
                if degrees[arc.target] == 0:
                    order.append(arc.target)
    return tuple(order) if len(order) == len(relation.rows) else None
