"""Counter/weight scaling: separate lowering and execution costs, before and after semantic passes."""

import argparse
import json
from time import perf_counter

from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_lowering import lower as encode_weighted
from nn_demo.counting_opt import coalesce

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import acceptance_kernels, weight_kernels
from naughtynodes.foundation import Evaluation
from naughtynodes.machine.config_opt import simplify
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import CounterMachine


def counter(locations: int, expressions: int, length: int) -> list[dict[str, int | float | str]]:
    with CounterMachine.builder(input_domain=FiniteSymbols(("a",))) as b:
        states = [b.state() for _ in range(locations)]
        b.set_initial(states[0])
        b.set_final(states[0])
        for state in states:
            value = b.integer(0)
            for _ in range(expressions):
                value = b.add(value, b.integer(1))
            b.transition(source=state, target=state, guard=b.symbol("a"), update=b.add(b.counter, value))
        # Unused pure work must disappear; live work for other locations is also measured.
        value = b.counter
        for _ in range(expressions):
            value = b.add(value, b.integer(1))
        source = b.finish(accept=b.boolean(True)).ir
    reports: list[dict[str, int | float | str]] = []
    for name, machine in (("original", source), ("simplified", simplify(source))):
        evaluation = Evaluation()
        start = perf_counter()
        encoded = lower(machine, to=EncodedIR)
        evaluation.snapshot(encoded)
        built = perf_counter()
        execution = Evaluation()
        assert acceptance_kernels().run(encoded, (0,) * length, execution)
        ended = perf_counter()
        reports.append(
            dict(
                model="counter",
                variant=name,
                locations=locations,
                expressions=expressions,
                length=length,
                lower_operations=evaluation.usage.operations,
                run_operations=execution.usage.operations,
                run_bytes=execution.usage.bytes,
                lower_seconds=built - start,
                run_seconds=ended - built,
            )
        )
    return reports


def weighted(states: int, labels: int, duplicates: int, length: int) -> list[dict[str, int | float | str]]:
    domain = FiniteSymbols(range(labels))
    source = MachineIR.from_relation(
        CountingRelation(
            domain.type,
            0,
            (1,) * states,
            tuple(
                tuple(WeightedArc(label, state) for label in reversed(range(labels)) for _ in range(duplicates))
                for state in range(states)
            ),
        )
    )
    reports: list[dict[str, int | float | str]] = []
    for name, machine in (("original", source), ("coalesced", coalesce(source))):
        evaluation = Evaluation()
        start = perf_counter()
        encoded = encode_weighted(machine)
        evaluation.snapshot(encoded)
        built = perf_counter()
        execution = Evaluation()
        result = weight_kernels().run(encoded, (0,) * length, execution)
        ended = perf_counter()
        assert result == duplicates**length
        reports.append(
            dict(
                model="natural",
                variant=name,
                states=states,
                labels=labels,
                duplicates=duplicates,
                length=length,
                lower_operations=evaluation.usage.operations,
                run_operations=execution.usage.operations,
                run_bytes=execution.usage.bytes,
                lower_seconds=built - start,
                run_seconds=ended - built,
            )
        )
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    sizes = (1, 16) if args.quick else (1, 16, 128)
    reports: list[dict[str, int | float | str]] = []
    expressions = (8, 32) if args.quick else (8, 32, 128)
    label_counts = (4, 32) if args.quick else (4, 32, 256)
    multiplicities = (1, 4) if args.quick else (1, 4, 16)
    for size in sizes:
        for length in (1, 100):
            for expression_count in expressions:
                reports.extend(counter(size, expression_count, length))
            for labels in label_counts:
                for duplicates in multiplicities:
                    reports.extend(weighted(size, labels, duplicates, length))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
