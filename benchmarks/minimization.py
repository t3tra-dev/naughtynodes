"""Compare preparation, exact minimizers and surface dispatch; run each case in a fresh process."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from naughtynodes import automata
from naughtynodes._native import DfaMinimization
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation
from naughtynodes.machine.repr import FiniteRelation
from naughtynodes.models import ExistentialAcceptor


def measure(size: int, kind: str) -> dict[str, object]:
    width = 1 if kind == "unary" else 4
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols[int](tuple(range(width)))) as b:
        states = [b.state() for _ in range(size)]
        b.set_initial(states[0])
        b.set_final(states[-1])
        for q, source in enumerate(states):
            for label in range(width):
                target = q + label + 1
                if kind == "dag" and target >= size:
                    continue
                b.transition(source=source, input=b.symbol(label), target=states[target % size])
        source = b.finish()
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation)
    started = perf_counter()
    prepared = DfaMinimization(relation.storage)
    elapsed = perf_counter() - started
    timings: dict[str, object] = {}
    algorithms = {"hopcroft": prepared.hopcroft}
    if prepared.alphabet_size == 1:
        algorithms["unary"] = prepared.unary
    if prepared.is_acyclic:
        algorithms["acyclic"] = prepared.acyclic
    for name, run in algorithms.items():
        started = perf_counter()
        result = run()
        timings[name] = {
            "seconds": perf_counter() - started,
            "operations": result.usage.operations,
            "reported_workspace_bytes": result.usage.bytes,
            "result_states": result.storage.state_count,
        }
    request = Evaluation()
    started = perf_counter()
    request.snapshot(automata.minimize(source))
    selected = [d.message for d in request.diagnostics if d.code == "selected-kernel"][-1]
    surface_seconds = perf_counter() - started
    peak: int | None = None
    if sys.platform != "win32":
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    return {
        "states": size,
        "kind": kind,
        "prepare_seconds": elapsed,
        "prepare_operations": prepared.usage.operations,
        "prepare_reported_bytes": prepared.usage.bytes,
        "algorithms": timings,
        "selected": selected,
        "surface_seconds": surface_seconds,
        "surface_operations": request.usage.operations,
        "process_peak_rss_bytes": peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--size", type=int)
    parser.add_argument("--kind", choices=("unary", "dag", "cyclic"), default="unary")
    args = parser.parse_args()
    if args.size is not None:
        print(json.dumps(measure(args.size, args.kind)))
        return
    rows: list[object] = []
    for size in (32, 256, 2048) if args.quick else (512, 4096, 32768):
        for kind in ("unary", "dag", "cyclic"):
            output = subprocess.run(
                [sys.executable, __file__, "--size", str(size), "--kind", kind],
                capture_output=True,
                text=True,
                check=True,
            )
            rows.append(json.loads(output.stdout))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
