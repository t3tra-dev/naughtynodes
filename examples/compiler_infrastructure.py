"""Run all five compiler prototypes; optionally save or replay a pipeline input."""

import argparse
from pathlib import Path

from nn_demo.compiler_tools import SYMBOL_FLOW, costed_product, example_input, install, recipe

from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.cost import Workload
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.pipeline import Reproducer
from naughtynodes.standard import acceptance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path)
    files.add_argument("--replay", type=Path)
    options = parser.parse_args()
    installed = install()
    host = installed.host
    print("extensions:", ", ".join(str(key) for key in installed.extensions))
    source = example_input(host)
    request = Evaluation()
    facts = host.compiler.checkers.analyze(SYMBOL_FLOW, request.snapshot(source), request)
    root = request.snapshot(source).body.root.index
    print("symbol flow:", dict(facts.values)[root], "converged:", facts.converged)
    runner = host.runner
    assert host.input_codec is not None
    data = Reproducer.capture(source, recipe(), host.input_codec, Evaluation())
    if options.save is not None:
        options.save.write_text(data.dumps(Evaluation()))
    if options.replay is not None:
        data = Reproducer.loads(options.replay.read_text(), Evaluation())
    encoded = data.replay(runner, host.codecs)
    assert isinstance(encoded, EncodedIR)
    assert accepts(encoded, (0, 0)) and not accepts(encoded, (1,))
    for step in runner.trace:
        print("pipeline:", step.invocation.definition, step.usage.operations, "operations", step.elapsed_ns, "ns")
    runtime = host.compiler.runtime(acceptance)
    machine = ExistentialAcceptor(host.alphabet, host.compiler.lower(source, to=MachineIR), runtime=runtime)
    for queries in (1, 1000):
        plan = costed_product(host, (machine, machine, machine), queries=queries)
        result = plan.build(Evaluation())
        assert result.accepts(("0", "0")) and not result.accepts(("1",))
        choices = [step.strategy.name for step in plan.explain() if step.strategy is not None]
        print("composition:", queries, "queries", choices, "estimated work:", plan.cost.total(Workload(queries)))


if __name__ == "__main__":
    main()
