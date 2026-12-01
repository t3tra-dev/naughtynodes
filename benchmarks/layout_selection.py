"""CSR/dense choice, reported resource bytes and independent subprocess RSS high-water marks."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from nn_native_demo.execution import execution

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.cost import Workload
from naughtynodes.models import ExistentialAcceptor


def measure(states: int, width: int, queries: int) -> dict[str, int | float | str | None]:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols(tuple(map(str, range(width))))) as b:
        locations = [b.state() for _ in range(states)]
        b.set_initial(locations[0])
        b.set_final(locations[0])
        for state in locations:
            b.transition(source=state, input=b.symbol("0"), target=state)
        ir = Compiler().lower(b.finish().ir, to=EncodedIR)
    query = execution().plan(ir, workload=Workload(queries=queries))
    request = Evaluation()
    start = perf_counter()
    query.run((0,) * 20, request)
    elapsed = perf_counter() - start
    chosen = [d.message for d in request.diagnostics if d.code == "selected-execution"][-1]
    peak_bytes: int | None = None
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak * (1 if sys.platform == "darwin" else 1024))
    return {
        "states": states,
        "width": width,
        "expected_queries": queries,
        "selected": chosen,
        "first_query_seconds": elapsed,
        "reported_bytes": request.usage.bytes,
        "reported_operations": request.usage.operations,
        "process_peak_rss_bytes": peak_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs=3)
    args = parser.parse_args()
    if args.case:
        print(json.dumps(measure(*args.case)))
        return
    rows: list[object] = []
    for states in (20, 200):
        for width in (4, 64):
            for queries in (1, 1000):
                result = subprocess.run(
                    [sys.executable, __file__, "--case", str(states), str(width), str(queries)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rows.append(json.loads(result.stdout))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
