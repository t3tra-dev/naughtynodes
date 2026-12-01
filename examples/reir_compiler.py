"""Compile, inspect, save and replay a user-defined REIR dialect."""

import argparse
import re
from pathlib import Path
from typing import cast

from nn_reir import IR, PROPERTIES, Builder, emit
from nn_reir.compiler import INPUT, MANIFEST, install, recipe

from naughtynodes.foundation import Evaluation
from naughtynodes.pipeline import InputCodec, Reproducer, TracePolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--save", type=Path)
    paths.add_argument("--replay", type=Path)
    options = parser.parse_args()
    host, evaluation = install().host, Evaluation()
    runner = host.runner(TracePolicy("none"))
    if options.replay is not None:
        data = Reproducer.loads(options.replay.read_text(), evaluation)
    else:
        builder = Builder(host.context, evaluation)
        choices = builder.alternate(builder.literal(b"token alpha"), builder.literal(b"token beta"))
        source = builder.finish(builder.raw("pure.concat", builder.epsilon(), choices))
        data = Reproducer.capture(
            source,
            recipe(factoring=True),
            cast(InputCodec[IR], host.codecs.require(INPUT)),
            evaluation,
            metadata=MANIFEST,
        )
        if options.save is not None:
            options.save.write_text(data.dumps(evaluation))
    result = data.replay(runner, host.codecs, evaluation=evaluation, expected_metadata=MANIFEST)
    assert isinstance(result, IR)
    facts = host.checkers.analyze(PROPERTIES, evaluation.snapshot(result), evaluation)
    source = emit(result, evaluation)
    assert re.fullmatch(source.pattern.encode(), b"token alpha")
    assert re.fullmatch(source.pattern.encode(), b"token beta")
    assert not re.fullmatch(source.pattern.encode(), b"token gamma")
    print("source:", source.pattern)
    print("byte width:", facts.minimum, facts.maximum)
    for step in runner.trace:
        print(step.invocation.definition, dict(step.before_metrics), "->", dict(step.after_metrics))


if __name__ == "__main__":
    main()
