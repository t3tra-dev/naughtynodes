"""Budgeted monotone dataflow over an explicitly finite graph, without proof authority."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.storage import observe_immutable


@dataclass(frozen=True, slots=True)
class Lattice[V]:
    bottom: V
    join: Callable[[V, V, Evaluation], V]
    leq: Callable[[V, V, Evaluation], bool]
    widen: Callable[[V, V, Evaluation], V] | None = None


@dataclass(frozen=True, slots=True)
class FlowProblem[N: Hashable, V]:
    nodes: tuple[N, ...]
    successors: Callable[[N, Evaluation], Iterable[N]]
    transfer: Callable[[N, V, Evaluation], V]
    seeds: tuple[tuple[N, V], ...]
    lattice: Lattice[V]


@dataclass(frozen=True, slots=True)
class FlowResult[N: Hashable, V]:
    values: tuple[tuple[N, V], ...]
    reached: frozenset[N]
    updates: int
    converged: bool

    def require_convergence(self) -> FlowResult[N, V]:
        if not self.converged:
            raise ContractError("Dataflow iteration stopped before a fixed point was established.")
        return self


@dataclass(frozen=True, slots=True)
class DependencyProblem[N: Hashable, V]:
    """One lattice value per node; transfer sees ordered dependency values.

    Dependencies may repeat and may be cyclic. They are frozen before solving.
    All nodes are evaluated, including constant transfers with no dependencies.
    Use a DAG fold for exact structural facts that have no monotone lattice.
    """

    nodes: tuple[N, ...]
    dependencies: Callable[[N, Evaluation], Iterable[N]]
    transfer: Callable[[N, tuple[V, ...], Evaluation], V]
    lattice: Lattice[V]
    seeds: tuple[tuple[N, V], ...] = ()


@dataclass(frozen=True, slots=True)
class DependencyResult[N: Hashable, V]:
    values: tuple[tuple[N, V], ...]
    updates: int
    converged: bool

    def require_convergence(self) -> DependencyResult[N, V]:
        if not self.converged:
            raise ContractError("Dependency iteration stopped before a fixed point was established.")
        return self


def solve_dependencies[N: Hashable, V](
    problem: DependencyProblem[N, V],
    evaluation: Evaluation,
    *,
    max_updates: int = 100_000,
    widen_after: int = 3,
) -> DependencyResult[N, V]:
    """Recompute only users of changed facts; do not join operands together."""
    if any(type(n) is not int or n < 0 for n in (max_updates, widen_after)):
        raise ContractError("Dataflow limits must be nonnegative integers.")
    if type(problem.nodes) is not tuple or type(problem.seeds) is not tuple:
        raise ContractError("Dependency nodes and seeds must be immutable tuples.")
    observe_immutable(problem.nodes, evaluation)
    observe_immutable(problem.seeds, evaluation)
    lattice = problem.lattice
    observe_immutable(lattice.bottom, evaluation)
    evaluation.consume(operations=len(problem.nodes), bytes=144 * len(problem.nodes))
    values = dict.fromkeys(problem.nodes, lattice.bottom)
    if len(values) != len(problem.nodes):
        raise ContractError("Dependency nodes must be distinct.")
    users: dict[N, list[N]] = {node: [] for node in problem.nodes}
    dependencies: dict[N, tuple[N, ...]] = {}
    for node in problem.nodes:
        row: list[N] = []
        for dependency in problem.dependencies(node, evaluation):
            evaluation.consume(operations=1, bytes=24)
            if dependency not in values:
                raise ContractError("Dependency references an undeclared node.")
            row.append(dependency)
            users[dependency].append(node)
        dependencies[node] = tuple(row)
    pending = deque(problem.nodes)
    queued = set(problem.nodes)
    changes: dict[N, int] = {}
    outputs: dict[N, V] = {}
    updates = 0

    def leq(left: V, right: V) -> bool:
        evaluation.consume(operations=1)
        answer = lattice.leq(left, right, evaluation)
        if type(answer) is not bool:
            raise ContractError("A lattice order must return a Boolean.")
        return answer

    def merge(node: N, incoming: V) -> bool:
        nonlocal updates
        if node not in values:
            raise ContractError("Dependency seed references an undeclared node.")
        observe_immutable(incoming, evaluation)
        before = values[node]
        evaluation.consume(operations=1)
        following = lattice.join(before, incoming, evaluation)
        observe_immutable(following, evaluation)
        if not leq(before, following) or not leq(incoming, following):
            raise ContractError("Dataflow join must cover both operands.")
        if leq(following, before):
            return True
        count = changes.get(node, 0)
        if lattice.widen is not None and count >= widen_after:
            widened = lattice.widen(before, following, evaluation)
            observe_immutable(widened, evaluation)
            if not leq(following, widened):
                raise ContractError("Dataflow widening must cover the joined value.")
            following = widened
        if updates == max_updates:
            return False
        updates += 1
        changes[node] = count + 1
        values[node] = following
        for user in users[node]:
            evaluation.consume(operations=1)
            if user not in queued:
                evaluation.consume(bytes=16)
                pending.append(user)
                queued.add(user)
        return True

    converged = True
    for node, value in problem.seeds:
        if not merge(node, value):
            converged = False
            break
    while pending and converged:
        evaluation.consume(operations=1)
        node = pending.popleft()
        queued.remove(node)
        inputs = dependencies[node]
        evaluation.consume(operations=len(inputs), bytes=8 * len(inputs))
        output = problem.transfer(node, tuple(values[dependency] for dependency in inputs), evaluation)
        observe_immutable(output, evaluation)
        if node in outputs and not leq(outputs[node], output):
            raise ContractError("Dependency transfer must be monotone over growing inputs.")
        outputs[node] = output
        converged = merge(node, output)
    if not converged:
        evaluation.record(Diagnostic("dataflow-cutoff", "The update limit was reached; facts are incomplete."))
    evaluation.consume(operations=len(values), bytes=24 * len(values))
    return DependencyResult(tuple(values.items()), updates, converged)


def solve[N: Hashable, V](
    problem: FlowProblem[N, V],
    evaluation: Evaluation,
    *,
    max_updates: int = 100_000,
    widen_after: int = 3,
) -> FlowResult[N, V]:
    """Propagate entry facts forward; reverse edges for a backward analysis.

    Missing entry reachability differs from lattice bottom. Successors are frozen
    once per reached node. Join and widening must be upper bounds; observed
    transfer results must grow monotonically. A cutoff is never a proof or a
    converged invariant. Callbacks account for their internal work in Evaluation.
    """
    if any(type(n) is not int or n < 0 for n in (max_updates, widen_after)):
        raise ContractError("Dataflow limits must be nonnegative integers.")
    if type(problem.nodes) is not tuple or type(problem.seeds) is not tuple:
        raise ContractError("Dataflow nodes and seeds must be immutable tuples.")
    observe_immutable(problem.nodes, evaluation)
    observe_immutable(problem.seeds, evaluation)
    lattice = problem.lattice
    observe_immutable(lattice.bottom, evaluation)
    evaluation.consume(operations=len(problem.nodes), bytes=96 * len(problem.nodes))
    values = dict.fromkeys(problem.nodes, lattice.bottom)
    if len(values) != len(problem.nodes):
        raise ContractError("Dataflow nodes must be distinct.")
    reached: set[N] = set()
    queued: set[N] = set()
    pending: deque[N] = deque()
    changes: dict[N, int] = {}
    outputs: dict[N, V] = {}
    edges: dict[N, tuple[N, ...]] = {}
    updates = 0

    def leq(left: V, right: V) -> bool:
        evaluation.consume(operations=1)
        result = lattice.leq(left, right, evaluation)
        if type(result) is not bool:
            raise ContractError("A lattice order must return a Boolean.")
        return result

    def merge(node: N, incoming: V) -> bool:
        nonlocal updates
        if node not in values:
            raise ContractError("Dataflow edge or seed references an undeclared node.")
        observe_immutable(incoming, evaluation)
        before = values[node]
        evaluation.consume(operations=1)
        joined = lattice.join(before, incoming, evaluation)
        observe_immutable(joined, evaluation)
        if not leq(before, joined) or not leq(incoming, joined):
            raise ContractError("Dataflow join must be an upper bound of both operands.")
        count = changes.get(node, 0)
        if lattice.widen is not None and count >= widen_after and not leq(joined, before):
            widened = lattice.widen(before, joined, evaluation)
            observe_immutable(widened, evaluation)
            if not leq(joined, widened):
                raise ContractError("Dataflow widening must cover the joined value.")
            joined = widened
        if node in reached and leq(joined, before):
            return True
        if updates == max_updates:
            return False
        updates += 1
        changes[node] = count + 1
        values[node] = joined
        reached.add(node)
        if node not in queued:
            evaluation.consume(bytes=24)
            pending.append(node)
            queued.add(node)
        return True

    converged = True
    for node, value in problem.seeds:
        if not merge(node, value):
            converged = False
            break
    while pending and converged:
        evaluation.consume(operations=1)
        node = pending.popleft()
        queued.remove(node)
        output = problem.transfer(node, values[node], evaluation)
        observe_immutable(output, evaluation)
        if node in outputs and not leq(outputs[node], output):
            raise ContractError("Dataflow transfer must be monotone over growing inputs.")
        outputs[node] = output
        if node not in edges:
            row: list[N] = []
            for successor in problem.successors(node, evaluation):
                evaluation.consume(operations=1, bytes=16)
                if successor not in values:
                    raise ContractError("Dataflow edge references an undeclared node.")
                row.append(successor)
            edges[node] = tuple(row)
        for successor in edges[node]:
            if not merge(successor, output):
                converged = False
                break
    if not converged:
        evaluation.record(Diagnostic("dataflow-cutoff", "The update limit was reached; facts are incomplete."))
    evaluation.consume(operations=len(values), bytes=32 * len(values) + 8 * len(reached))
    return FlowResult(tuple(values.items()), frozenset(reached), updates, converged)
