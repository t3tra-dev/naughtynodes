"""Finite directed-graph analyses; adapters bind vertices to their own IR semantics.

This algorithm view is not an IR or a storage contract. Rows are exact enabled
successors, closed under their targets, and include the initial vertex. Epsilon
edges count like consuming edges. Coverage may exclude unreachable vertices.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Analysis,
    Assessment,
    Checker,
    Checkers,
    Coaccessible,
    Scope,
    Terminating,
    Verdict,
)


@dataclass(frozen=True, slots=True)
class FiniteGraph:
    initial: int
    rows: tuple[tuple[int, ...], ...]
    finals: frozenset[int]
    scope: Scope = Scope.ALL_CONFIGS
    epsilon: tuple[tuple[int, ...], ...] | None = None

    def validate(self, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        if (
            type(self.rows) is not tuple
            or not self.rows
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or type(self.finals) is not frozenset
            or type(self.scope) is not Scope
        ):
            raise ContractError("A graph needs immutable rows, an initial vertex, finals and exact coverage.")
        for state in self.finals:
            evaluation.consume(operations=1)
            if type(state) is not int or not 0 <= state < len(self.rows):
                raise ContractError("Graph final is outside its vertex set.")
        for row in self.rows:
            evaluation.consume(operations=1)
            if type(row) is not tuple:
                raise ContractError("Graph rows must be immutable.")
            for target in row:
                evaluation.consume(operations=1)
                if type(target) is not int or not 0 <= target < len(self.rows):
                    raise ContractError("Graph successor coverage is not closed.")
        if self.epsilon is not None:
            if type(self.epsilon) is not tuple or len(self.epsilon) != len(self.rows):
                raise ContractError("Epsilon coverage must match the graph's vertices.")
            for row, silent in zip(self.rows, self.epsilon, strict=True):
                evaluation.consume(operations=1)
                if type(silent) is not tuple:
                    raise ContractError("Epsilon rows must be immutable.")
                if silent:
                    evaluation.consume(operations=len(row), bytes=32 + 32 * len(row))
                    targets = set(row)
                    for target in silent:
                        evaluation.consume(operations=1)
                        if type(target) is not int or target not in targets:
                            raise ContractError("An epsilon edge must belong to the full transition graph.")


@dataclass(frozen=True, slots=True)
class GraphFacts:
    graph: FiniteGraph
    reachable: frozenset[int]
    productive: frozenset[int]


def _closure(rows: Sequence[Sequence[int]], roots: Iterable[int], evaluation: Evaluation) -> frozenset[int]:
    evaluation.consume(bytes=32)
    seen: set[int] = set()
    pending: list[int] = []
    for root in roots:
        evaluation.consume(operations=1)
        if root not in seen:
            evaluation.consume(states=1, bytes=40)
            seen.add(root)
            pending.append(root)
    while pending:
        state = pending.pop()
        evaluation.consume(operations=1)
        for target in rows[state]:
            evaluation.consume(operations=1)
            if target not in seen:
                evaluation.consume(states=1, bytes=40)
                seen.add(target)
                pending.append(target)
    evaluation.consume(operations=len(seen), bytes=32 + 8 * len(seen))
    return frozenset(seen)


def analyze(graph: FiniteGraph, evaluation: Evaluation) -> GraphFacts:
    """Share reachability and reverse reachability between checkers and pruning."""
    graph.validate(evaluation)
    evaluation.consume(operations=len(graph.rows), bytes=32 + 32 * len(graph.rows))
    reverse: list[list[int]] = [[] for _ in graph.rows]
    for source, row in enumerate(graph.rows):
        for target in row:
            evaluation.consume(operations=1, bytes=8)
            reverse[target].append(source)
    reached = _closure(graph.rows, (graph.initial,), evaluation)
    productive = _closure(reverse, graph.finals, evaluation)
    evaluation.consume(bytes=48)
    return GraphFacts(graph, reached, productive)


def _covered(facts: GraphFacts, scope: Scope) -> Assessment:
    if scope is Scope.ALL_CONFIGS and facts.graph.scope is Scope.REACHABLE:
        return Assessment(Verdict.UNKNOWN, "Reachable coverage cannot establish an all-vertex property.")
    return Assessment(Verdict.PROVEN)


def accessible(facts: GraphFacts, scope: Scope, evaluation: Evaluation) -> Assessment:
    for state in range(len(facts.graph.rows)) if scope is Scope.ALL_CONFIGS else facts.reachable:
        evaluation.consume(operations=1)
        if state not in facts.reachable:
            return Assessment(
                Verdict.REFUTED, "A control location is unreachable from the initial configuration.", state
            )
    return _covered(facts, scope)


def coaccessible(facts: GraphFacts, scope: Scope, evaluation: Evaluation) -> Assessment:
    for state in range(len(facts.graph.rows)) if scope is Scope.ALL_CONFIGS else facts.reachable:
        evaluation.consume(operations=1)
        if state not in facts.productive:
            return Assessment(
                Verdict.REFUTED, "A control location has no finite continuation to a final location.", state
            )
    return _covered(facts, scope)


def _cycle(rows: tuple[tuple[int, ...], ...], roots: Iterable[int], evaluation: Evaluation) -> tuple[int, ...] | None:
    """Iterative DFS returns a closed sequence of actual vertices as a cycle witness."""
    evaluation.consume(bytes=96)
    done: set[int] = set()
    active: dict[int, int] = {}
    path: list[int] = []
    stack: list[tuple[int, int]] = []

    def enter(state: int) -> None:
        evaluation.consume(operations=1, states=1, bytes=80)
        active[state] = len(path)
        path.append(state)
        stack.append((state, 0))

    for start in roots:
        evaluation.consume(operations=1)
        if start in done:
            continue
        enter(start)
        while stack:
            evaluation.consume(operations=1)
            state, offset = stack[-1]
            if offset == len(rows[state]):
                evaluation.consume(bytes=16)
                done.add(state)
                del active[state]
                stack.pop()
                path.pop()
                continue
            evaluation.consume(bytes=16)
            stack[-1] = state, offset + 1
            target = rows[state][offset]
            if target in active:
                index = active[target]
                evaluation.consume(operations=len(path) - index, bytes=32 + 24 * (len(path) - index + 1))
                return (*path[index:], target)
            if target not in done:
                enter(target)
    return None


def acyclic(facts: GraphFacts, scope: Scope, evaluation: Evaluation) -> Assessment:
    roots = range(len(facts.graph.rows)) if scope is Scope.ALL_CONFIGS else facts.reachable
    cycle = _cycle(facts.graph.rows, roots, evaluation)
    if cycle is not None:
        return Assessment(Verdict.REFUTED, "A directed cycle exists in the transition graph.", cycle)
    return _covered(facts, scope)


def terminating(facts: GraphFacts, scope: Scope, evaluation: Evaluation) -> Assessment:
    """Finite graph + no epsilon cycle bounds every run on a finite word.

    Reachability uses all enabled edges; only the cycle itself must be silent.
    None means consumption was not supplied, rather than epsilon freedom.
    """
    if facts.graph.epsilon is None:
        return Assessment(Verdict.UNKNOWN, "The graph does not declare input consumption.")
    roots = range(len(facts.graph.rows)) if scope is Scope.ALL_CONFIGS else facts.reachable
    cycle = _cycle(facts.graph.epsilon, roots, evaluation)
    if cycle is not None:
        return Assessment(Verdict.REFUTED, "An epsilon cycle permits an infinite finite-input run.", cycle)
    return _covered(facts, scope)


def install_checkers(
    registry: Checkers,
    analysis: Analysis[GraphFacts],
    *,
    supports: Callable[[Snapshot[object]], bool],
    trusted: bool = False,
    priority: int = 0,
) -> None:
    """Bind an exact finite-run graph whose controls and full configs are one-to-one.

    A producer of control projections or arbitrary config enumerations must not
    use this grant. The host authorizes coverage, final-location meaning and,
    when epsilon rows are supplied, zero/one-symbol consumption per edge.
    """
    for property_, inspect in (
        (Acyclic, acyclic),
        (Accessible, accessible),
        (Coaccessible, coaccessible),
        (Terminating, terminating),
    ):
        for scope in Scope:
            definition = analysis.definition.derive(
                property_.definition, DefinitionKey("naughtynodes.scope", scope.name)
            )
            if registry.contains(definition):
                continue

            def run(
                snapshot: Snapshot[object],
                evaluation: Evaluation,
                *,
                inspect: Callable[[GraphFacts, Scope, Evaluation], Assessment] = inspect,
                scope: Scope = scope,
            ) -> Assessment:
                return inspect(registry.analyze(analysis, snapshot, evaluation), scope, evaluation)

            registry.register(
                Checker(definition, property_.within(scope), analysis.stage, run, supports=supports, priority=priority),
                trusted=trusted,
            )
