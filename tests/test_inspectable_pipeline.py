"""Real multi-stage pipelines, failure traces and replay in independently installed hosts."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from nn_demo.compiler_tools import REWRITE, example_input, install, recipe

from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.algebraic.repr import STAGE
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.pipeline import InputCodecs, Invocation, Recipe, Reproducer, StepOptions
from naughtynodes.properties import Assessment, Checker, Property, Verdict


def test_pipeline_replay_rebinds_domains_and_records_actual_boundaries() -> None:
    original, restored = install().host, install().host
    source = example_input(original)
    assert original.input_codec is not None
    data = Reproducer.capture(source, recipe(), original.input_codec, Evaluation())
    text = data.dumps(Evaluation())
    runner = restored.runner
    result = Reproducer.loads(text, Evaluation()).replay(runner, restored.codecs)
    assert isinstance(result, EncodedIR) and result.context is restored.alphabet.context
    assert result.context is not original.alphabet.context
    assert accepts(result, ()) and accepts(result, (0, 0)) and not accepts(result, (0, 1))
    assert len(runner.trace) == 4
    for step in runner.trace:
        assert step.before is not None and step.after is not None
        assert step.failure is None and step.elapsed_ns >= 0 and step.usage.operations > 0
    assert any(d.code == "applied-rewrite" for d in runner.trace[0].diagnostics)
    assert len(Evaluation().snapshot(source).body.region.operations) == 3


def test_failed_pipeline_keeps_trace_and_source_and_runner_can_be_reused() -> None:
    host = install().host
    source, runner = example_input(host), host.runner
    before = Evaluation().snapshot(source)
    failing = Recipe((Invocation(REWRITE.definition, StepOptions((("max_rewrites", 0),))),))
    with pytest.raises(ContractError, match="fixed point"):
        runner.run(source, failing, Evaluation())
    assert len(runner.trace) == 1 and runner.trace[0].failure == "ContractError"
    assert runner.trace[0].after is None and Evaluation().snapshot(source) is before
    assert isinstance(runner.run(source, recipe(), Evaluation()), EncodedIR)


def test_pipeline_preflight_rejects_missing_steps_and_disconnected_stages() -> None:
    host = install().host
    source, runner = example_input(host), host.runner
    missing = Recipe((recipe().steps[0], Invocation(DefinitionKey("tests", "absent-pass"))))
    with pytest.raises(MissingImplementation):
        runner.run(source, missing, Evaluation())
    assert runner.trace == ()
    with pytest.raises(ContractError, match="endpoints"):
        runner.run(source, Recipe(tuple(reversed(recipe().steps))), Evaluation())
    assert runner.trace == ()


def test_reproducer_requires_registered_codec_and_matching_domain_and_honors_budget() -> None:
    host = install().host
    source = example_input(host)
    assert host.input_codec is not None
    data = Reproducer.capture(source, recipe(), host.input_codec, Evaluation())
    with pytest.raises(MissingImplementation):
        data.replay(host.runner, InputCodecs())
    assert type(data.payload) is tuple
    with pytest.raises(ContractError, match="symbol definitions"):
        replace(data, payload=(("a", "b"), data.payload[1])).replay(host.runner, host.codecs)
    with pytest.raises(ResourceLimit):
        replace(data, budget=ResourceBudget(max_operations=0)).replay(host.runner, host.codecs)


def test_example_replays_a_saved_pipeline_in_another_process(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    saved = tmp_path / "pipeline.json"
    environment = {**os.environ, "PYTHONPATH": str(root / "examples/extension/src")}
    for mode in ("--save", "--replay"):
        process = subprocess.run(
            [sys.executable, str(root / "examples/compiler_infrastructure.py"), mode, str(saved)],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert process.returncode == 0, process.stderr
        assert "finite-product" in process.stdout and "symbol flow:" in process.stdout


@pytest.mark.parametrize("before", (True, False))
def test_pipeline_checks_prerequisites_before_execution_and_postconditions_before_return(before: bool) -> None:
    host = install().host
    property_ = Property(DefinitionKey("tests.pipeline", "impossible"), bool)
    host.compiler.checkers.register(
        Checker(
            DefinitionKey("tests.pipeline", "refute"),
            property_,
            STAGE,
            lambda _s, _e: Assessment(Verdict.REFUTED, "Not satisfied."),
        ),
        trusted=True,
    )
    calls: list[bool] = []

    def copy(source: AlgebraicIR, _options: StepOptions, _evaluation: Evaluation) -> AlgebraicIR:
        calls.append(True)
        return source

    contract = replace(REWRITE, definition=DefinitionKey("tests.pipeline", "copy"))
    host.pipelines.register(
        contract, copy, requires=(property_,) if before else (), establishes=() if before else (property_,)
    )
    runner = host.runner
    with pytest.raises(ContractError):
        runner.run(example_input(host), Recipe((Invocation(contract.definition),)), Evaluation())
    assert calls == ([] if before else [True])
    assert runner.trace[0].failure is not None
