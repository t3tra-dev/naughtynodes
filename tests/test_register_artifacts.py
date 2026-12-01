"""Model descriptions and symbol codecs restore semantics independently of native placement."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifacts import root_record

from naughtynodes._native import RegisterTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.serialization import dumps, loads, save
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.models import CounterMachine, RegisterMachine
from naughtynodes.properties import FiniteConfigurations, FiniteControl, Proven, Refuted, check
from naughtynodes.transition import Selection


def model(count: int, selection: Selection) -> CounterMachine[int] | RegisterMachine[int]:
    if count == 1:
        with CounterMachine.builder(input_domain=FiniteSymbols[int]((10, 20)), selection=selection) as b:
            q = b.state()
            b.set_initial(q, counter=1)
            b.set_final(q)
            b.transition(source=q, target=q, guard=b.symbol(10), update=b.subtract(b.integer(3), b.counter))
            return b.finish(accept=b.equal(b.counter, b.integer(2)))
    fields = tuple("xyz"[:count])
    with RegisterMachine.builder(input_domain=FiniteSymbols[int]((10, 20)), fields=fields, selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(1, 2) if count == 2 else (1, 2, 1 << 20000))
        b.set_final(q)
        updates = {name: b.field(name) for name in fields}
        updates.update(x=b.field("y"), y=b.field("x"))
        b.transition(source=q, target=q, guard=b.symbol(10), updates=updates)
        return b.finish(accept=b.both(b.equal(b.field("x"), b.integer(2)), b.equal(b.field("y"), b.integer(1))))


@pytest.mark.parametrize("count", (1, 2, 3))
@pytest.mark.parametrize("selection", list(Selection))
def test_register_models_roundtrip_with_one_codec(count: int, selection: Selection, tmp_path: Path) -> None:
    source = model(count, selection)
    encoded = lower(source, to=EncodedIR)
    data = dumps(encoded)
    imported = loads(data)
    assert imported.context is not encoded.context
    assert imported.context.domain_values(imported.schema.input) == (10, 20)
    assert len(imported.schema.config.parameters) == count
    assert imported.schema.selection == encoded.schema.selection
    assert dumps(imported) == data
    for word in ((), (0,), (0, 0), (1,), (0, 1)):
        assert accepts(imported, word) == source.reference_accepts(tuple((10, 20)[i] for i in word))
    assert isinstance(check(imported, FiniteControl), Proven)
    assert isinstance(check(imported, FiniteConfigurations), Refuted)
    path = tmp_path / "registers.json"
    save(encoded, path)
    script = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.operations import accepts
ir = load(sys.argv[1])
print(json.dumps([len(ir.schema.config.parameters), ir.schema.selection.name,
                 ir.context.domain_values(ir.schema.input), [accepts(ir, w) for w in ((), (0,), (0,0), (1,))]]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [
        count,
        f"register-choice.{selection.name.lower()}",
        [10, 20],
        [False, True, False, False],
    ]


def test_model_schema_payload_and_recursive_definitions_are_checked() -> None:
    data = dumps(lower(model(2, Selection.EXISTENTIAL), to=EncodedIR))
    for field, value in (("fields", ["natural"] * 3), ("selection", "invented")):
        record = cast(dict[str, object], json.loads(data))
        cast(dict[str, object], root_record(record)["model"])[field] = value
        with pytest.raises(ContractError):
            loads(json.dumps(record).encode())
    # Zero fields form a valid model, but cannot reinterpret a two-field artifact.
    record = cast(dict[str, object], json.loads(data))
    cast(dict[str, object], root_record(record)["model"])["fields"] = []
    with pytest.raises(MissingImplementation, match="semantic definitions"):
        loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    definitions = cast(list[list[str]], root_record(record)["definitions"])
    natural = next(key for key in definitions if key[1] == "natural-register")
    natural[1] = "unknown-natural"
    with pytest.raises(MissingImplementation, match="semantic definitions"):
        loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    cast(list[dict[str, object]], record["domains"])[0]["codec"] = ["naughtynodes.symbol-codec", "unknown-scalar"]
    with pytest.raises(MissingImplementation, match="symbol codec"):
        loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    program = cast(list[list[object]], cast(dict[str, object], root_record(record)["table"])["program"])
    field = next(op for op in program if op[0] == "FIELD")
    field[1] = 99
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="field index"):
        loads(json.dumps(record).encode(), evaluation=evaluation)
    assert evaluation.usage.operations > len(data)
    with pytest.raises(ResourceLimit):
        loads(data, budget=ResourceBudget(max_operations=len(data)))


def test_exported_native_arrays_are_copies_and_instruction_members_are_readonly() -> None:
    encoded = lower(model(2, Selection.EXISTENTIAL), to=EncodedIR)
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, RegisterTable)
    copied = table.updates
    copied.clear()
    assert accepts(encoded, (0,))
    with pytest.raises(AttributeError):
        setattr(table.program.instructions[0], "first", 99)
