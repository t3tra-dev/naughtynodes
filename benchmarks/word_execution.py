"""Compare whole-word memoization, incremental steps and automatic selection in separate processes."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.operations import transduction_kernels
from naughtynodes.machine.words import kernels as step_kernels
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.standard import transduction


def measure(mode: str, shape: str, depth: int, width: int, length: int) -> dict[str, object]:
    domain = FiniteSymbols[str](("a",))

    def factor(emits: int | None) -> FunctionalWordTransducer[str, str]:
        with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
            q = b.state()
            b.set_initial(q)
            b.set_final(q)
            if emits is not None:
                b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",) * emits))
            return b.finish()

    leaf = factor(width)
    source = leaf
    for _ in range(depth):
        source = automata.compose(source, source if shape == "shared" else leaf)
    if shape == "reject":
        source = automata.compose(source, factor(None))
    request = Evaluation(ResourceBudget(max_operations=1_000_000, max_bytes=64 * 1024**2))
    start = perf_counter()
    request.snapshot(source)
    setup_seconds = perf_counter() - start
    before = request.usage
    result: tuple[int, ...] | None = None
    failure: str | None = None
    start = perf_counter()
    try:
        word = (0,) * length
        result = (
            transduction().plan(source.ir).run(word, request)
            if mode == "auto"
            else (step_kernels() if mode == "steps" else transduction_kernels()).run(source.ir, word, request)
        )
    except ResourceLimit as error:
        failure = str(error)
    seconds = perf_counter() - start
    peak: int | None = None
    if sys.platform != "win32":
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    return {
        "mode": mode,
        "shape": shape,
        "depth": depth,
        "emission_width": width,
        "input_length": length,
        "status": "completed" if failure is None else "resource-limit",
        "failure": failure,
        "accepted": None if failure else result is not None,
        "output_length": None if result is None else len(result),
        "selection": [d.message for d in request.diagnostics if d.code == "selected-execution"],
        "setup_seconds": setup_seconds,
        "query_seconds": seconds,
        "query_operations": request.usage.operations - before.operations,
        "reported_query_bytes": request.usage.bytes - before.bytes,
        "process_peak_rss_bytes": peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=5)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.case:
        mode, shape, depth, width, length = args.case
        print(json.dumps(measure(mode, shape, int(depth), int(width), int(length))))
        return
    cases = [("reject", 0, 100, 1000), ("shared", 16, 1, 1), ("linear", 4, 1, 100)]
    if not args.quick:
        cases += [("reject", 0, width, length) for width in (1, 10, 100) for length in (1, 100, 10_000)]
        cases += [("shared", depth, 1, length) for depth in (4, 16, 70) for length in (1, 100)]
        cases += [("linear", 4, width, 100) for width in (2, 4)]
    rows: list[object] = []
    for shape, depth, width, length in cases:
        for mode in ("batch", "steps", "auto"):
            result = subprocess.run(
                [sys.executable, __file__, "--case", mode, shape, str(depth), str(width), str(length)],
                capture_output=True,
                text=True,
                check=True,
            )
            rows.append(json.loads(result.stdout))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
