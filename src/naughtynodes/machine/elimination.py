"""Target-independent state elimination over an explicitly declared path algebra."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from naughtynodes.algebra.semiring import SEMIRING, KleeneStar, Semiring
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.graphs import strongly_connected_components
from naughtynodes.foundation.search import Objective, SearchResult, beam_search


@dataclass(frozen=True, slots=True)
class EliminationState[W]:
    active: tuple[int, ...]
    source: int
    final: int
    edges: tuple[tuple[int, int, W], ...]
    order: tuple[int, ...] = ()

    def expression(self, algebra: Semiring[W]) -> W:
        if self.active:
            raise ContractError("Elimination has not reached a complete expression.")
        return next((w for i, j, w in self.edges if (i, j) == (self.source, self.final)), algebra.zero)


def prepare[W](
    state_count: int,
    initial: int,
    finals: tuple[int, ...],
    arcs: Iterable[tuple[int, int, W]],
    algebra: Semiring[W],
    evaluation: Evaluation,
    *,
    max_edges: int | None = None,
) -> EliminationState[W]:
    algebra.require(SEMIRING)
    if type(state_count) is not int or state_count <= 0 or type(initial) is not int or not 0 <= initial < state_count:
        raise ContractError("Elimination needs a nonempty finite graph and a valid initial state.")
    if type(finals) is not tuple or any(type(q) is not int or not 0 <= q < state_count for q in finals):
        raise ContractError("Elimination finals must name states in the graph.")
    if max_edges is not None and (type(max_edges) is not int or max_edges < 0):
        raise ContractError("Elimination edge limit must be nonnegative.")
    edges: dict[tuple[int, int], W] = {}

    def add(i: int, j: int, value: W) -> None:
        evaluation.consume(operations=1)
        if algebra.is_zero(value, evaluation):
            return
        if (i, j) not in edges:
            if max_edges is not None and len(edges) >= max_edges:
                raise ResourceLimit("State elimination intermediate-edge budget exceeded.")
            evaluation.consume(transitions=1, bytes=48)
        edges[i, j] = algebra.add(edges.get((i, j), algebra.zero), value, evaluation)

    for i, j, value in arcs:
        if type(i) is not int or type(j) is not int or not 0 <= i < state_count or not 0 <= j < state_count:
            raise ContractError("Elimination arc references a state outside the graph.")
        add(i, j, value)
    add(state_count, initial, algebra.one)
    for q in finals:
        add(q, state_count + 1, algebra.one)
    evaluation.consume(operations=len(edges), bytes=24 * len(edges))
    rows: dict[int, list[int]] = {}
    for i, j in edges:
        rows.setdefault(i, []).append(j)
    reached = {initial}
    pending = [initial]
    for q in pending:
        evaluation.consume(states=1, operations=1, bytes=24)
        for target in rows.get(q, ()):
            evaluation.consume(operations=1)
            if target < state_count and target not in reached:
                reached.add(target)
                pending.append(target)
    evaluation.consume(states=2, operations=len(edges) + len(reached) * len(reached).bit_length())
    evaluation.consume(bytes=24 * len(edges))
    return EliminationState(
        tuple(sorted(reached)),
        state_count,
        state_count + 1,
        tuple((i, j, w) for (i, j), w in edges.items() if i in reached or i == state_count),
    )


def eliminate[W](
    graph: EliminationState[W],
    state: int,
    algebra: Semiring[W],
    star: KleeneStar[W],
    evaluation: Evaluation,
    *,
    max_edges: int | None = None,
) -> EliminationState[W]:
    algebra.require(SEMIRING)
    if star.semiring != algebra.definition:
        raise ContractError("Closure belongs to another path algebra.")
    if max_edges is not None and (type(max_edges) is not int or max_edges < 0):
        raise ContractError("Elimination edge limit must be nonnegative.")
    if max_edges is not None and len(graph.edges) > max_edges:
        raise ResourceLimit("State elimination intermediate-edge budget exceeded.")
    if type(state) is not int or state not in graph.active:
        raise ContractError("Only an active internal state can be eliminated.")
    evaluation.consume(operations=len(graph.edges) + len(graph.active), bytes=64 * len(graph.edges))
    edges = {(i, j): w for i, j, w in graph.edges if i != state and j != state}
    incoming = tuple((i, w) for i, j, w in graph.edges if j == state and i != state)
    outgoing = tuple((j, w) for i, j, w in graph.edges if i == state and j != state)
    loop = next((w for i, j, w in graph.edges if i == j == state), algebra.zero)
    closure = star.apply(loop, evaluation)
    for i, prefix in incoming:
        for j, suffix in outgoing:
            evaluation.consume(operations=1)
            value = algebra.multiply(algebra.multiply(prefix, closure, evaluation), suffix, evaluation)
            if algebra.is_zero(value, evaluation):
                continue
            if (i, j) not in edges:
                if max_edges is not None and len(edges) >= max_edges:
                    raise ResourceLimit("State elimination intermediate-edge budget exceeded.")
                evaluation.consume(transitions=1, bytes=48)
            combined = algebra.add(edges.get((i, j), algebra.zero), value, evaluation)
            if algebra.is_zero(combined, evaluation):
                edges.pop((i, j), None)
            else:
                edges[i, j] = combined
    evaluation.consume(bytes=24 * len(edges) + 8 * (len(graph.active) + len(graph.order)))
    return EliminationState(
        tuple(q for q in graph.active if q != state),
        graph.source,
        graph.final,
        tuple((i, j, w) for (i, j), w in edges.items()),
        (*graph.order, state),
    )


def minimum_fill[W](graph: EliminationState[W], evaluation: Evaluation) -> int:
    evaluation.consume(operations=len(graph.active) + 3 * len(graph.edges), bytes=32 * len(graph.active))
    incoming = dict.fromkeys(graph.active, 0)
    outgoing = dict.fromkeys(graph.active, 0)
    for i, j, _ in graph.edges:
        if i != j:
            if i in outgoing:
                outgoing[i] += 1
            if j in incoming:
                incoming[j] += 1
    return min(graph.active, key=lambda q: (incoming[q] * outgoing[q], q))


def eliminate_all[W](
    graph: EliminationState[W],
    algebra: Semiring[W],
    star: KleeneStar[W],
    evaluation: Evaluation,
    *,
    choose: Callable[[EliminationState[W], Evaluation], int] = minimum_fill,
    max_edges: int | None = None,
) -> EliminationState[W]:
    while graph.active:
        graph = eliminate(graph, choose(graph, evaluation), algebra, star, evaluation, max_edges=max_edges)
    return graph


def search_elimination[W: Hashable, C](
    graph: EliminationState[W],
    algebra: Semiring[W],
    star: KleeneStar[W],
    objective: Objective[W, C],
    proxy: Callable[[EliminationState[W], Evaluation], tuple[int, ...]],
    evaluation: Evaluation,
    *,
    beam_width: int = 3,
    max_expansions: int = 10_000,
    max_edges: int | None = None,
) -> SearchResult[EliminationState[W], C]:
    """Search SCC-local orders and retain the minimum-fill baseline.

    Output ordering laws come from the supplied semiring. Ordered regex choice
    must not claim these laws merely because its IR nodes are immutable/pure.
    """
    active = set(graph.active)
    evaluation.consume(operations=len(graph.edges), bytes=24 * (len(active) + len(graph.edges)))
    rows: dict[int, list[int]] = {q: [] for q in graph.active}
    for i, j, _ in graph.edges:
        if i in active and j in active:
            rows[i].append(j)
    components = strongly_connected_components(graph.active, lambda q, _e: rows[q], evaluation)
    baseline = eliminate_all(graph, algebra, star, evaluation, max_edges=max_edges)

    def expand(state: EliminationState[W], request: Evaluation) -> Iterable[EliminationState[W]]:
        request.consume(operations=len(state.active) + len(graph.active), bytes=16 * len(state.active))
        remaining = set(state.active)
        eligible = next(
            (tuple(q for q in group if q in remaining) for group in components if remaining.intersection(group)), ()
        )
        for q in eligible:
            yield eliminate(state, q, algebra, star, request, max_edges=max_edges)

    def identity(state: EliminationState[W], request: Evaluation) -> Hashable:
        request.consume(operations=len(state.active) + len(state.edges), bytes=24 * len(state.edges))
        return state.active, tuple(sorted(state.edges, key=lambda edge: edge[:2]))

    return beam_search(
        (graph,),
        baseline,
        expand=expand,
        complete=lambda state, _e: not state.active,
        identity=identity,
        proxy=proxy,
        objective=Objective(
            objective.definition, lambda state, e: objective.evaluate(state.expression(algebra), e), objective.key
        ),
        evaluation=evaluation,
        beam_width=beam_width,
        max_rounds=len(graph.active),
        max_expansions=max_expansions,
    )
