"""Compare weighted config execution and full placement in separate processes."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_weighted_output import config_kernels, lower, lower_view
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.weighted_output import execution_kernels
from naughtynodes.models import WeightedTransducer


def measure(mode: str, period: int, depth: int, length: int, branches: int) -> dict[str, object]:
    domain = FiniteSymbols[str](("a",))

    def factor(size: int) -> WeightedTransducer[str, str]:
        with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
            states = [b.state() for _ in range(size)]
            b.set_initial(states[0])
            for index, state in enumerate(states):
                b.set_final(state)
                for output in range(branches):
                    b.transition(
                        source=state,
                        target=states[(index + 1) % size],
                        input=b.symbol("a"),
                        output=b.word(("a",) * output),
                    )
            return b.finish()

    source = factor(period)
    for index in range(depth - 1):
        source = source.compose(factor(period + index % 2))
    budget = ResourceBudget(max_operations=100_000_000, max_states=4_000_000, max_bytes=512 * 1024**2)
    request = Evaluation(budget)
    started = perf_counter()
    encoded = (
        None
        if mode in ("python", "native-config")
        else (lower_view(source.ir) if mode == "native-view" else lower(source.ir))
    )
    before = request.usage
    result = None
    setup = query = 0.0
    phase = "setup"
    failure: str | None = None
    try:
        request.snapshot(source.ir if encoded is None else encoded)
        setup = perf_counter() - started
        before = request.usage
        phase = "query"
        started = perf_counter()
        result = (
            (config_kernels() if mode == "native-config" else execution_kernels()).run(
                source.ir, (0,) * length, request
            )
            if encoded is None
            else kernels().run(encoded, (0,) * length, request)
        )
        query = perf_counter() - started
    except ResourceLimit as error:
        failure = str(error)
        if phase == "setup":
            setup, before = perf_counter() - started, request.usage
        else:
            query = perf_counter() - started
    peak: int | None = None
    if sys.platform != "win32":
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    return {
        "mode": mode,
        "period": period,
        "depth": depth,
        "input_length": length,
        "branches": branches,
        "status": "completed" if failure is None else "resource-limit",
        "failure_phase": None if failure is None else phase,
        "failure": failure,
        "budget": {"operations": budget.max_operations, "states": budget.max_states, "bytes": budget.max_bytes},
        "setup_seconds": setup,
        "query_seconds": query,
        "setup_operations": before.operations,
        "setup_states": before.states,
        "query_operations": request.usage.operations - before.operations,
        "query_states": request.usage.states - before.states,
        "reported_bytes": request.usage.bytes,
        "process_peak_rss_bytes": peak,
        "result": None if result is None else [[word, hex(weight)] for word, weight in result.entries],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=5)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.case:
        mode, period, depth, length, branches = args.case
        print(json.dumps(measure(mode, int(period), int(depth), int(length), int(branches))))
        return
    cases = [(3, 2, 0, 1), (3, 2, 10, 2), (3, 8, 10, 2)]
    if not args.quick:
        cases += [(23, 2, 100, 2), (3, 32, 30, 2), (3, 2, 50, 3)]
    rows: list[object] = []
    for case in cases:
        for mode in ("python", "native-config", "native-view", "native-table"):
            result = subprocess.run(
                [sys.executable, __file__, "--case", mode, *map(str, case)], capture_output=True, text=True, check=True
            )
            rows.append(json.loads(result.stdout))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
