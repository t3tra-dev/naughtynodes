"""Emit JSON measurements; compare work counts separately from machine-dependent timings."""

import argparse
import json
from time import perf_counter

from naughtynodes._native import AcceptorDraft, Context, Limits, ProductAcceptor


def measure(states: int, edges_per_state: int, depth: int) -> dict[str, int | float | None]:
    context = Context()
    domain = context.new_domain(edges_per_state)
    started = perf_counter()
    draft = AcceptorDraft(context, domain)
    handles = [draft.state() for _ in range(states)]
    draft.set_initial(handles[0])
    draft.set_final(handles[0])
    for state in handles:
        for label in range(edges_per_state):
            draft.transition(state, draft.symbol(label), state)
    storage = draft.finish()
    built = perf_counter()
    row = storage.expand(0)
    expanded = perf_counter()
    proof = storage.deterministic()
    proven = perf_counter()
    source = storage
    for _ in range(depth):
        source = ProductAcceptor(source, storage)
    planned = perf_counter()
    result = source.run([0] * 100, Limits(operations=10_000_000))
    executed = perf_counter()
    derived = source.deterministic()
    checked = perf_counter()
    return {
        "states": states,
        "edges_per_state": edges_per_state,
        "depth": depth,
        "logical_cardinality": source.cardinality,
        "build_seconds": built - started,
        "row_seconds": expanded - built,
        "leaf_proof_seconds": proven - expanded,
        "plan_seconds": planned - proven,
        "run_seconds": executed - planned,
        "product_proof_seconds": checked - executed,
        "row_operations": row.usage.operations,
        "leaf_proof_operations": proof.usage.operations,
        "run_operations": result.usage.operations,
        "product_proof_operations": derived.usage.operations,
        "expanded_states": result.usage.states,
        "expanded_transitions": result.usage.transitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sizes = (10, 100, 1000) if args.quick else (100, 1000, 10000)
    depths = (0, 64, 600) if args.quick else (0, 64, 600, 5000)
    cases = [(n, fanout, 0) for n in sizes for fanout in (1, 8)]
    cases.extend((2, 1, depth) for depth in depths)
    print(json.dumps([measure(*case) for case in cases], indent=2))


if __name__ == "__main__":
    main()
