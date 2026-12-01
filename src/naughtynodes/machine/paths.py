"""Finite Machine path algorithms parameterized by a weight algebra and word concatenation."""

from collections.abc import Hashable
from dataclasses import dataclass

from naughtynodes.algebra.semiring import SEMIRING, KleeneStar, Semiring
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError
from naughtynodes.machine.repr import TRANSITIONS
from naughtynodes.properties import Property


class EpsilonAcyclicTag:
    """The finite control graph's input-epsilon subgraph is acyclic."""


EpsilonAcyclic = Property(
    DefinitionKey("naughtynodes.paths", "epsilon-acyclic"),
    EpsilonAcyclicTag,
    frozenset({TRANSITIONS}),
)


@dataclass(frozen=True, slots=True)
class PathArc[W]:
    label: int | None
    target: int
    output: tuple[int, ...]
    weight: W


@dataclass(frozen=True, slots=True)
class PathGraph[W]:
    """An algorithm view, not a new IR stage or a public machine storage contract."""

    rows: tuple[tuple[PathArc[W], ...], ...]
    finals: tuple[tuple[tuple[tuple[int, ...], W], ...], ...]

    def __post_init__(self) -> None:
        if not self.rows or len(self.rows) != len(self.finals):
            raise ContractError("Path algorithms require matching finite control and terminal rows.")
        for row in self.rows:
            for arc in row:
                if type(arc.target) is not int or not 0 <= arc.target < len(self.rows):
                    raise ContractError("Path arc references an invalid control location.")


def epsilon_order[W](graph: PathGraph[W], evaluation: Evaluation) -> tuple[int, ...] | None:
    evaluation.consume(bytes=24 * len(graph.rows), operations=len(graph.rows))
    degrees = [0] * len(graph.rows)
    for row in graph.rows:
        for arc in row:
            evaluation.consume(operations=1)
            if arc.label is None:
                degrees[arc.target] += 1
    order = [q for q, degree in enumerate(degrees) if not degree]
    for state in order:
        for arc in graph.rows[state]:
            evaluation.consume(operations=1)
            if arc.label is None:
                degrees[arc.target] -= 1
                if not degrees[arc.target]:
                    order.append(arc.target)
    return tuple(order) if len(order) == len(graph.rows) else None


def eliminate_epsilon[W](
    graph: PathGraph[W],
    weights: Semiring[W],
    evaluation: Evaluation,
    *,
    star: KleeneStar[W] | None = None,
) -> PathGraph[W]:
    weights.require(SEMIRING)
    order = epsilon_order(graph, evaluation)
    if order is None:
        if star is not None:
            return _eliminate_closed(graph, weights, star, evaluation)
        raise PreconditionError("Finite epsilon elimination requires an acyclic epsilon subgraph.")
    evaluation.consume(bytes=64 * len(graph.rows))
    rows: list[dict[tuple[int, int, tuple[int, ...]], W]] = [{} for _ in graph.rows]
    finals: list[dict[tuple[int, ...], W]] = [{} for _ in graph.rows]

    def add[K: Hashable](target: dict[K, W], key: K, value: W) -> None:
        if weights.is_zero(value, evaluation):
            return
        evaluation.consume(operations=1, bytes=48 if key not in target else 0)
        total = weights.add(target.get(key, weights.zero), value, evaluation)
        if weights.is_zero(total, evaluation):
            target.pop(key, None)
        else:
            target[key] = total

    def concat(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        evaluation.consume(operations=1 + len(a) + len(b), bytes=24 + 4 * (len(a) + len(b)))
        return a + b

    for state in reversed(order):
        for word, weight in graph.finals[state]:
            add(finals[state], word, weight)
        for arc in graph.rows[state]:
            evaluation.consume(operations=1)
            if arc.label is not None:
                add(rows[state], (arc.label, arc.target, arc.output), arc.weight)
            elif not weights.is_zero(arc.weight, evaluation):
                # Close before an input event and at termination, never at both ends of the same edge.
                for (label, target, word), weight in rows[arc.target].items():
                    add(
                        rows[state],
                        (label, target, concat(arc.output, word)),
                        weights.multiply(arc.weight, weight, evaluation),
                    )
                for word, weight in finals[arc.target].items():
                    add(finals[state], concat(arc.output, word), weights.multiply(arc.weight, weight, evaluation))
    count, terminals = sum(map(len, rows)), sum(map(len, finals))
    evaluation.consume(
        operations=count + terminals, transitions=count, bytes=40 * count + 32 * terminals + 16 * len(rows)
    )
    return PathGraph(
        tuple(
            tuple(PathArc(label, target, word, weight) for (label, target, word), weight in row.items()) for row in rows
        ),
        tuple(tuple(row.items()) for row in finals),
    )


def epsilon_closure[W](
    graph: PathGraph[W],
    weights: Semiring[W],
    star: KleeneStar[W],
    evaluation: Evaluation,
) -> tuple[tuple[W, ...], ...]:
    """All finite epsilon paths, including the empty path; multiplication order is preserved.

    Cyclic epsilon output needs a series of words, not this scalar matrix. The
    capability must establish each scalar star; no iteration cutoff means zero.
    """
    weights.require(SEMIRING)
    if star.semiring != weights.definition:
        raise ContractError("Epsilon closure and path aggregation use different weight algebras.")
    count = len(graph.rows)
    evaluation.consume(operations=count * count, bytes=32 * count * count)
    matrix = [[weights.zero for _ in range(count)] for _ in range(count)]
    for source, row in enumerate(graph.rows):
        for arc in row:
            evaluation.consume(operations=1)
            if arc.label is None:
                if arc.output:
                    raise MissingImplementation("Scalar epsilon closure cannot represent epsilon output words.")
                matrix[source][arc.target] = weights.add(matrix[source][arc.target], arc.weight, evaluation)
    for pivot in range(count):
        evaluation.consume(operations=1, bytes=16 * count)
        column = tuple(matrix[i][pivot] for i in range(count))
        row = tuple(matrix[pivot])
        loop = star.apply(row[pivot], evaluation)
        for i in range(count):
            if i == pivot:
                continue
            incoming = weights.multiply(column[i], loop, evaluation)
            for j in range(count):
                evaluation.consume(operations=1)
                if j != pivot:
                    matrix[i][j] = weights.add(
                        matrix[i][j],
                        weights.multiply(incoming, row[j], evaluation),
                        evaluation,
                    )
            matrix[i][pivot] = incoming
        for j in range(count):
            if j != pivot:
                matrix[pivot][j] = weights.multiply(loop, row[j], evaluation)
        matrix[pivot][pivot] = loop
    evaluation.consume(operations=count * count, bytes=8 * count * (count + 1))
    return tuple(tuple(row) for row in matrix)


def _eliminate_closed[W](
    graph: PathGraph[W],
    weights: Semiring[W],
    star: KleeneStar[W],
    evaluation: Evaluation,
) -> PathGraph[W]:
    closure = epsilon_closure(graph, weights, star, evaluation)
    evaluation.consume(bytes=32 * len(graph.rows))
    rows: list[tuple[PathArc[W], ...]] = []
    finals: list[tuple[tuple[tuple[int, ...], W], ...]] = []
    for coefficients in closure:
        arcs: list[PathArc[W]] = []
        terminal: list[tuple[tuple[int, ...], W]] = []
        for state, prefix in enumerate(coefficients):
            if weights.is_zero(prefix, evaluation):
                continue
            for arc in graph.rows[state]:
                evaluation.consume(operations=1)
                if arc.label is not None:
                    weight = weights.multiply(prefix, arc.weight, evaluation)
                    if not weights.is_zero(weight, evaluation):
                        evaluation.consume(transitions=1, bytes=48)
                        arcs.append(PathArc(arc.label, arc.target, arc.output, weight))
            for word, suffix in graph.finals[state]:
                weight = weights.multiply(prefix, suffix, evaluation)
                if not weights.is_zero(weight, evaluation):
                    evaluation.consume(bytes=32)
                    terminal.append((word, weight))
        summed = weights.coalesce(terminal, evaluation)
        evaluation.consume(bytes=16 * (len(arcs) + len(summed) + 2))
        rows.append(tuple(arcs))
        finals.append(
            tuple((word, weight) for word, weight in summed.items() if not weights.is_zero(weight, evaluation))
        )
    evaluation.consume(bytes=16 * len(rows))
    return PathGraph(tuple(rows), tuple(finals))
