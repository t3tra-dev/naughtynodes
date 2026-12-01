"""Predicate domain contracts and a finite-set implementation."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.registry import DefinitionKey

BOOLEAN_PARTITION = DefinitionKey("naughtynodes.law", "boolean-partition")


@dataclass(frozen=True, slots=True)
class PredicateAlgebra[P]:
    """Independent executable operations; consumers require only what they use.

    Declared laws are implementation obligations, not proofs or implementations.
    """

    domain: Type[object]
    universe: P
    domain_of: Callable[[P], Type[object]]
    intersection: Callable[[P, P, Evaluation], P] | None = None
    difference: Callable[[P, P, Evaluation], P] | None = None
    is_empty: Callable[[P, Evaluation], bool] | None = None
    laws: frozenset[DefinitionKey] = frozenset()
    witness: Callable[[P, Evaluation], Attribute] | None = None
    matches: Callable[[P, int, Evaluation], bool] | None = None
    # Sharing this token promises interchangeable predicates, including local
    # handles and their interpretation. A semantic domain or Python type alone
    # does not make independently owned representations compatible.
    representation: object = field(default_factory=object, kw_only=True)

    def validate(self, predicate: P) -> None:
        if self.domain_of(predicate) != self.domain:
            raise ContractError("Predicate capability received a different input domain.")

    def require_compatible[Q](self, other: PredicateAlgebra[Q]) -> None:
        if self.domain != other.domain:
            raise ContractError("Predicate operations require the same semantic input domain.")
        if self.representation is not other.representation:
            raise MissingImplementation("Predicate representations need an explicit compatibility adapter.")

    def require_partition(self) -> None:
        """Partitioning needs these operations even when the current label set is empty."""
        for name, implementation in (
            ("intersection", self.intersection),
            ("difference", self.difference),
            ("emptiness", self.is_empty),
        ):
            if implementation is None:
                raise MissingImplementation(f"Label partition requires predicate {name} capability.")
        if BOOLEAN_PARTITION not in self.laws:
            raise MissingImplementation("Label partition requires Boolean intersection/difference laws.")


@dataclass(frozen=True, slots=True)
class Cell[P]:
    predicate: P
    labels: frozenset[int]


def partition[P](algebra: PredicateAlgebra[P], labels: tuple[P, ...], evaluation: Evaluation) -> tuple[Cell[P], ...]:
    """Disjoint nonempty cells, including the part uncovered by all supplied labels."""
    algebra.require_partition()
    intersect, difference, is_empty = algebra.intersection, algebra.difference, algebra.is_empty
    assert intersect is not None and difference is not None and is_empty is not None
    algebra.validate(algebra.universe)
    evaluation.consume(operations=1, bytes=32)
    cells = [] if is_empty(algebra.universe, evaluation) else [Cell(algebra.universe, frozenset[int]())]
    for index, label in enumerate(labels):
        algebra.validate(label)
        following: list[Cell[P]] = []
        for cell in cells:
            evaluation.consume(operations=1)
            inside = intersect(cell.predicate, label, evaluation)
            outside = difference(cell.predicate, label, evaluation)
            for predicate, included in ((inside, True), (outside, False)):
                algebra.validate(predicate)
                if not is_empty(predicate, evaluation):
                    evaluation.consume(operations=1 + len(cell.labels), bytes=32 + 8 * (len(cell.labels) + included))
                    members = cell.labels | {index} if included else cell.labels
                    following.append(Cell(predicate, members))
        cells = following
    evaluation.consume(operations=len(cells), bytes=8 * len(cells))
    return tuple(cells)


class Predicate[S](Protocol):
    """A predicate names its input domain; decision procedures are optional capabilities."""

    @property
    def domain(self) -> Type[S]: ...


@dataclass(frozen=True, slots=True)
class FinitePredicate[S: Hashable]:
    representation: ClassVar[object] = object()
    domain: Type[S]
    indices: frozenset[int]

    def __post_init__(self) -> None:
        size = self.domain.context.domain_size(self.domain)
        if size is None or any(type(i) is not int or not 0 <= i < size for i in self.indices):
            raise ContractError("A finite guard must contain indices from its declared domain.")
        if type(self.indices) is not frozenset:
            raise ContractError("Predicate indices must be immutable.")

    def _require(self, other: FinitePredicate[S]) -> None:
        if self.domain != other.domain:
            raise ContractError("Predicate domains must match.")

    def __or__(self, other: FinitePredicate[S]) -> FinitePredicate[S]:
        self._require(other)
        return FinitePredicate(self.domain, self.indices | other.indices)

    def __and__(self, other: FinitePredicate[S]) -> FinitePredicate[S]:
        self._require(other)
        return FinitePredicate(self.domain, self.indices & other.indices)

    def __invert__(self) -> FinitePredicate[S]:
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        return FinitePredicate(self.domain, frozenset(range(size)) - self.indices)

    def matches(self, index: int) -> bool:
        return index in self.indices

    @staticmethod
    def algebra[T](domain: Type[T], evaluation: Evaluation) -> PredicateAlgebra[FinitePredicate[T]]:
        size = domain.context.domain_size(domain)
        if size is None:
            raise ContractError("Finite predicate algebra requires an enumerated finite domain.")

        def publish(indices: set[int], request: Evaluation) -> FinitePredicate[T]:
            request.consume(operations=1 + len(indices), bytes=32 + 8 * len(indices))
            return FinitePredicate(domain, frozenset(indices))

        def combine(
            left: FinitePredicate[T], right: FinitePredicate[T], request: Evaluation, *, difference: bool
        ) -> FinitePredicate[T]:
            left._require(right)
            if not difference and len(right.indices) < len(left.indices):
                left, right = right, left
            indices: set[int] = set()
            for index in left.indices:
                request.consume(operations=1)
                if (index in right.indices) != difference:
                    request.consume(bytes=8)
                    indices.add(index)
            return publish(indices, request)

        def empty(predicate: FinitePredicate[T], request: Evaluation) -> bool:
            request.consume(operations=1)
            return not predicate.indices

        def witness(predicate: FinitePredicate[T], request: Evaluation) -> int:
            smallest: int | None = None
            for index in predicate.indices:
                request.consume(operations=1)
                smallest = index if smallest is None else min(index, smallest)
            if smallest is None:
                raise ContractError("An empty predicate has no witness.")
            return smallest

        def matches(predicate: FinitePredicate[T], value: int, request: Evaluation) -> bool:
            request.consume(operations=1)
            return type(value) is int and value in predicate.indices

        universe: set[int] = set()
        for index in range(size):
            evaluation.consume(operations=1, bytes=8)
            universe.add(index)
        return PredicateAlgebra(
            domain,
            publish(universe, evaluation),
            lambda predicate: predicate.domain,
            lambda left, right, request: combine(left, right, request, difference=False),
            lambda left, right, request: combine(left, right, request, difference=True),
            empty,
            frozenset({BOOLEAN_PARTITION}),
            witness,
            matches,
            representation=FinitePredicate.representation,
        )
