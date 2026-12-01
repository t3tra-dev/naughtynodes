"""Output-aware residual quotients of explicit deterministic predicate graphs.

This algorithm view is independent of machine storage and target emitters.
None means rejection; every other hashable output (including False) is observed.
Symbolic providers need not expose this explicitly enumerated view.
"""

from collections.abc import Hashable
from dataclasses import dataclass

from naughtynodes.algebra.predicates import partition
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.machine.labels import LabelGraph, validate_graph


@dataclass(frozen=True, slots=True)
class Quotient[P, O: Hashable]:
    graph: LabelGraph[P]
    outputs: tuple[O | None, ...]
    state_map: tuple[int | None, ...]


def minimize_outputs[P, O: Hashable](
    graph: LabelGraph[P],
    outputs: tuple[O | None, ...],
    evaluation: Evaluation,
    *,
    complete: bool = False,
) -> Quotient[P, O]:
    """Preserve terminal outputs and return old-to-new state correspondence.

    Default output is a partial DFA, removing a rejecting residual. complete=True
    retains the reachable sink. Unreachable/removed states map to None. The
    empty partial machine has one rejecting initial state. Output equality must
    be the caller's intended observation equality; it is not inferred from labels.
    """
    if type(outputs) is not tuple or len(outputs) != len(graph.rows) or type(complete) is not bool:
        raise ContractError("Quotient needs one immutable output per state and a Boolean completion policy.")
    finals = frozenset(i for i, output in enumerate(outputs) if output is not None)
    validate_graph(graph, finals, evaluation)
    if any(graph.epsilon):
        raise PreconditionError("Residual quotient requires epsilon-free deterministic transitions.")
    evaluation.consume(operations=len(outputs), bytes=16 * len(outputs))
    for output in outputs:
        if output is not None:
            hash(output)
    arcs = tuple(arc for row in graph.rows for arc in row)
    cells = partition(graph.algebra, tuple(guard for guard, _ in arcs), evaluation)
    sink = len(graph.rows)
    evaluation.consume(bytes=16 * (sink + 1) * (1 + len(cells)), operations=sink)
    table: list[tuple[int, ...]] = []
    start = 0
    for row in graph.rows:
        targets: list[int] = []
        for cell in cells:
            evaluation.consume(operations=1 + len(cell.labels))
            choices = {arcs[i][1] for i in cell.labels if start <= i < start + len(row)}
            if len(choices) > 1:
                raise PreconditionError("Residual quotient requires deterministic transitions.")
            targets.append(next(iter(choices), sink))
        table.append(tuple(targets))
        start += len(row)
    table.append((sink,) * len(cells))
    observed = (*outputs, None)
    reached = {graph.initial}
    pending = [graph.initial]
    while pending:
        for target in table[pending.pop()]:
            evaluation.consume(operations=1)
            if target not in reached:
                reached.add(target)
                pending.append(target)
    grouped: dict[O | None, int] = {}
    blocks = {q: grouped.setdefault(observed[q], len(grouped)) for q in sorted(reached)}
    while True:
        signatures: dict[tuple[O | None, tuple[int, ...]], int] = {}
        following: dict[int, int] = {}
        for q in blocks:
            evaluation.consume(operations=1 + len(cells), bytes=32 + 8 * len(cells))
            signature = observed[q], tuple(blocks[target] for target in table[q])
            following[q] = signatures.setdefault(signature, len(signatures))
        if following == blocks:
            break
        blocks = following
    live = set(reached)
    if not complete:
        predecessors: dict[int, list[int]] = {q: [] for q in reached}
        for q in reached:
            for target in table[q]:
                evaluation.consume(operations=1, bytes=8)
                predecessors[target].append(q)
        live = set(finals) & reached
        pending = list(live)
        while pending:
            for q in predecessors[pending.pop()]:
                evaluation.consume(operations=1)
                if q not in live:
                    live.add(q)
                    pending.append(q)
        if graph.initial not in live:
            evaluation.consume(states=1)
            return Quotient(
                LabelGraph(graph.algebra, 0, ((),), ((),)),
                (None,),
                tuple(0 if q in reached else None for q in range(len(outputs))),
            )
    representatives = {blocks[q]: q for q in sorted(live, reverse=True)}
    first = blocks[graph.initial]
    indices = {first: 0}
    order = [first]
    rows: list[tuple[tuple[P, int], ...]] = []
    result_outputs: list[O | None] = []
    for block in order:
        q = representatives[block]
        output_row: list[tuple[P, int]] = []
        result_outputs.append(observed[q])
        evaluation.consume(states=1, bytes=24)
        for cell, target in zip(cells, table[q], strict=True):
            evaluation.consume(operations=1)
            if target not in live:
                continue
            target_block = blocks[target]
            if target_block not in indices:
                indices[target_block] = len(indices)
                order.append(target_block)
            evaluation.consume(transitions=1, bytes=24)
            output_row.append((cell.predicate, indices[target_block]))
        rows.append(tuple(output_row))
    return Quotient(
        LabelGraph(graph.algebra, 0, tuple(rows), tuple(() for _ in rows)),
        tuple(result_outputs),
        tuple(indices[blocks[q]] if q in live else None for q in range(len(outputs))),
    )
