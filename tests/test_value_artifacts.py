"""Scalar programs are shared on disk; word observation and ownership remain explicit."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifacts import root_record
from tests.test_config_connections import bounded_output
from tests.test_register_transducer import delayed

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.serialization import Codecs, dumps, loads, save
from naughtynodes.encoded.value_output import ValueLayout, kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.config import ConfigField
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.models import RegisterTransducer
from naughtynodes.properties import Checkers, FiniteConfigurations, FiniteControl, Proven, Refuted, Unknown
from naughtynodes.standard import install_checkers, transduction
from naughtynodes.transition import Selection


def artifact_source(selection: Selection) -> RegisterTransducer[str, str]:
    domain = FiniteSymbols[str](("b", "a"))
    last = ConfigField("last", domain.type)
    seen = ConfigField.boolean("seen", domain.context)
    with RegisterTransducer.builder(input_domain=domain, fields=(last, seen, "n"), selection=selection) as b:
        q, reject = b.state(), b.state()
        b.set_initial(q, values=("b", False, 1 << 20_000))
        b.set_final(q, output=b.emit(b.field(last)))
        n = b.field("n")
        current = b.input_value(at_end="a")
        b.transition(
            source=q,
            target=q,
            guard=b.symbol("a"),
            updates={"last": current, "seen": b.boolean(True), "n": b.add(n, b.integer(1 << 20_000))},
            output=b.emit(b.field(last)),
        )
        if selection is Selection.PRIORITY:
            b.transition(
                source=q, target=reject, guard=b.boolean(True), updates={"last": current, "seen": b.field(seen), "n": n}
            )
        return b.finish(accept=b.field(seen))


@pytest.mark.parametrize("selection", (Selection.UNIQUE, Selection.PRIORITY))
def test_value_outputs_roundtrip_across_process_with_same_program_codec(selection: Selection, tmp_path: Path) -> None:
    source = artifact_source(selection)
    target = lower(source.ir)
    raw = dumps(target)
    restored = loads(raw)
    assert restored.context is not target.context
    assert restored.context.domain_values(restored.schema.input) == ("b", "a")
    assert dumps(restored) == raw
    runtime = transduction(checkers=Checkers())
    query = runtime.plan(restored)
    for word in ((), ("a",), ("a", "a"), ("b",), ("a", "b")):
        observed = query.run(tuple(("b", "a").index(s) for s in word), Evaluation())
        expected = source.reference_transduce(word)
        assert observed == (None if expected is None else tuple(("b", "a").index(s) for s in expected))
    path = tmp_path / "values.json"
    save(target, path)
    script = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.foundation import Evaluation
from naughtynodes.standard import transduction
ir = load(sys.argv[1])
query = transduction().plan(ir)
print(json.dumps([ir.context.domain_values(ir.schema.input), ir.schema.selection.name,
                 [query.run(w, Evaluation()) for w in ((), (1,), (1,1), (0,))]]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [
        ["b", "a"],
        f"register-choice.{selection.name.lower()}",
        [None, [0, 1], [0, 1, 1], None],
    ]


def test_loaded_layout_checks_fields_but_does_not_invent_source_provenance() -> None:
    source = bounded_output(FiniteSymbols[str](("a", "b")))
    checks = Checkers(cache_size=0)
    install_checkers(checks)
    encoded = lower(source.ir)
    assert isinstance(checks.evaluate(encoded, FINITE_REACHABLE, Evaluation()), Proven)
    restored = loads(dumps(encoded))
    assert isinstance(checks.evaluate(restored, FiniteControl, Evaluation()), Proven)
    assert isinstance(checks.evaluate(restored, FiniteConfigurations, Evaluation()), Refuted)
    assert isinstance(checks.evaluate(restored, FINITE_REACHABLE, Evaluation()), Unknown)
    empty = loads(dumps(lower(delayed(FiniteSymbols[str](("a", "b")), "a").ir)))
    assert kernels().run(empty, (), Evaluation()) == ()
    assert isinstance(checks.evaluate(empty, FiniteConfigurations, Evaluation()), Proven)


@pytest.mark.parametrize(
    "fault", ("field-kind", "selection", "guard", "emission", "final", "initial", "literal", "instruction")
)
def test_value_artifacts_validate_semantic_and_native_construction(fault: str) -> None:
    raw = dumps(lower(artifact_source(Selection.UNIQUE).ir))
    record = cast(dict[str, object], json.loads(raw))
    model = cast(dict[str, object], root_record(record)["model"])
    table = cast(dict[str, object], root_record(record)["table"])
    program = cast(list[list[object]], table["program"])
    rules = cast(list[list[object]], table["rules"])
    if fault == "field-kind":
        model["fields"] = ["natural", "boolean", "natural"]
    elif fault == "selection":
        model["selection"] = "EXISTENTIAL"
    elif fault == "guard":
        rules[0][2] = next(i for i, op in enumerate(program) if op[0] == "FIELD")
    elif fault == "emission":
        rules[0][4] = [len(program)]
    elif fault == "final":
        table["finals"] = []
    elif fault == "initial":
        cast(list[object], table["fields"])[0] = "0xff"
    elif fault == "literal":
        program[0][3] = "0X00"
    else:
        program[0][0] = "undeclared-op"
    evaluation = Evaluation()
    with pytest.raises((ContractError, MissingImplementation)):
        loads(json.dumps(record).encode(), evaluation=evaluation)
    assert evaluation.usage.operations > 0 and evaluation.usage.bytes > 0


def test_storage_views_are_readonly_and_io_failures_account_for_work() -> None:
    encoded = lower(artifact_source(Selection.PRIORITY).ir)
    payload = Evaluation().snapshot(encoded).body.data
    assert isinstance(payload, ValueLayout)
    raw = dumps(encoded)
    payload.table.rules.clear()
    payload.table.rules[0].updates.clear()
    payload.table.fields.clear()
    payload.table.finals.clear()
    with pytest.raises(AttributeError):
        setattr(payload.table.rules[0], "guard", 999)
    assert dumps(encoded) == raw
    for amount in (0, len(raw), len(raw) + 1_000):
        request = Evaluation(ResourceBudget(max_bytes=amount))
        with pytest.raises(ResourceLimit):
            loads(raw, evaluation=request)
        assert request.usage.bytes <= amount
        if amount:
            assert request.usage.operations > 0
    with pytest.raises(ResourceLimit):
        dumps(encoded, budget=ResourceBudget(max_bytes=0))
    with pytest.raises(MissingImplementation, match="codec"):
        loads(raw, codecs=Codecs())
