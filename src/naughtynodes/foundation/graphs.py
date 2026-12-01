"""Iterative, request-owned graph traversal; nodes carry no prescribed semantics."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation


@dataclass(frozen=True, slots=True)
class DAGResult[N: Hashable, V]:
    roots: tuple[V, ...]
    facts: tuple[tuple[N, V], ...]


def fold_dag[N: Hashable, V](
    roots: tuple[N, ...],
    operands: Callable[[N, Evaluation], Iterable[N]],
    transfer: Callable[[N, tuple[V, ...], Evaluation], V],
    evaluation: Evaluation,
) -> DAGResult[N, V]:
    """Visit each live node once, retaining operand order and repeated uses.

    This is a DAG fold, not a lattice solver. Transfer need not be monotone.
    The traversal never expands shared nodes into their occurrence tree.
    Callbacks account for their own work and output allocations.
    """
    if type(roots) is not tuple:
        raise ContractError("DAG roots must be an immutable tuple.")
    evaluation.consume(bytes=24 * len(roots))
    pending = [(node, False) for node in reversed(roots)]
    active: set[N] = set()
    children: dict[N, tuple[N, ...]] = {}
    values: dict[N, V] = {}
    while pending:
        evaluation.consume(operations=1)
        node, ready = pending.pop()
        if node in values:
            continue
        if ready:
            dependencies = children.pop(node)
            evaluation.consume(operations=len(dependencies), bytes=32 + 8 * len(dependencies))
            values[node] = transfer(node, tuple(values[child] for child in dependencies), evaluation)
            active.remove(node)
            continue
        if node in active:
            raise ContractError("DAG traversal encountered a cycle.")
        inputs: list[N] = []
        for child in operands(node, evaluation):
            evaluation.consume(operations=1, bytes=32)
            inputs.append(child)
        evaluation.consume(bytes=96)
        children[node] = tuple(inputs)
        active.add(node)
        pending.append((node, True))
        pending.extend((child, False) for child in reversed(inputs))
    evaluation.consume(operations=len(values) + len(roots), bytes=24 * len(values) + 8 * len(roots))
    return DAGResult(tuple(values[node] for node in roots), tuple(values.items()))


def strongly_connected_components[N: Hashable](
    nodes: tuple[N, ...], successors: Callable[[N, Evaluation], Iterable[N]], evaluation: Evaluation
) -> tuple[tuple[N, ...], ...]:
    """Deterministic source-to-sink SCC order over an explicitly finite graph."""
    if type(nodes) is not tuple:
        raise ContractError("SCC nodes must be an immutable tuple.")
    evaluation.consume(operations=len(nodes), bytes=96 * len(nodes))
    rows: dict[N, tuple[N, ...]] = {}
    reverse: dict[N, list[N]] = {node: [] for node in nodes}
    if len(reverse) != len(nodes):
        raise ContractError("SCC nodes must be distinct.")
    for node in nodes:
        row: list[N] = []
        for target in successors(node, evaluation):
            evaluation.consume(operations=1, bytes=24)
            if target not in reverse:
                raise ContractError("SCC edge references an undeclared node.")
            row.append(target)
            reverse[target].append(node)
        rows[node] = tuple(row)
    seen: set[N] = set()
    finish: list[N] = []
    for root in nodes:
        pending = [(root, False)]
        while pending:
            evaluation.consume(operations=1)
            node, ready = pending.pop()
            if ready:
                finish.append(node)
            elif node not in seen:
                seen.add(node)
                evaluation.consume(bytes=24 * (1 + len(rows[node])))
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(rows[node]))
    assigned: set[N] = set()
    components: list[tuple[N, ...]] = []
    for root in reversed(finish):
        if root in assigned:
            continue
        component: list[N] = []
        pending = [root]
        assigned.add(root)
        while pending:
            evaluation.consume(operations=1, bytes=8)
            node = pending.pop()
            component.append(node)
            for predecessor in reversed(reverse[node]):
                evaluation.consume(operations=1)
                if predecessor not in assigned:
                    assigned.add(predecessor)
                    pending.append(predecessor)
        components.append(tuple(component))
    return tuple(components)
