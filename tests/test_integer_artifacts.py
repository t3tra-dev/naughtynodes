"""Artifact value domains need descriptions, not an enumeration of all represented values."""

import json
import subprocess
import sys
from collections.abc import Hashable
from pathlib import Path
from typing import cast

import pytest
from tests.test_register_transducer import delayed

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.config import ConfigField
from naughtynodes.models import RegisterTransducer


@pytest.mark.parametrize("bounds", ((None, None), (0, None), (-(1 << 150), 1 << 160)))
def test_integer_input_output_roundtrip_without_enumeration(bounds: tuple[int | None, int | None]) -> None:
    domain = IntegerSymbols(minimum=bounds[0], maximum=bounds[1])
    raw = dumps(lower(delayed(domain, 0).ir))
    restored = loads(raw)
    assert restored.context.domain_size(restored.schema.input) is None
    assert IntegerSymbols.from_type(restored.schema.input).encoding.minimum == bounds[0]
    assert IntegerSymbols.from_type(restored.schema.input).encoding.maximum == bounds[1]
    assert dumps(restored) == raw
    assert transduce(restored, (0, 1 << 120)) == (0, 1 << 120)
    if bounds[0] is not None:
        with pytest.raises(ContractError):
            transduce(restored, (bounds[0] - 1,))
    with pytest.raises(ResourceLimit):
        loads(raw, budget=ResourceBudget(max_bytes=0))


def test_independent_integer_field_and_finite_output_survive_an_independent_process(tmp_path: Path) -> None:
    domain = IntegerSymbols()
    stored = IntegerSymbols(minimum=-2, maximum=3, context=domain.context)
    output = FiniteSymbols(("step", "end"), context=domain.context)
    last, fixed = ConfigField("last", domain.type), ConfigField("fixed", stored.type)
    with RegisterTransducer.builder(
        input_domain=domain,
        output_domain=output,
        fields=(last, fixed),
        domains=(cast(InputDomain[Hashable], stored),),
    ) as b:
        q = b.state()
        b.set_initial(q, values=(0, -2))
        b.set_final(q, output=b.emit(b.value(output, "end")))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"last": b.input_value(at_end=0), "fixed": b.field(fixed)},
            output=b.emit(b.value(output, "step")),
        )
        source = b.finish(accept=b.boolean(True))
    raw = dumps(lower(source.ir))
    restored = loads(raw)
    assert transduce(restored, (-(1 << 20000), 1 << 21000)) == (0, 0, 1)
    assert dumps(restored) == raw
    path = tmp_path / "domains.json"
    path.write_bytes(raw)
    code = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.operations import transduce
from naughtynodes.algebra import IntegerSymbols
ir = load(sys.argv[1])
stored = IntegerSymbols.from_type(ir.schema.config.parameters[1]).encoding
print(json.dumps([stored.minimum, stored.maximum, transduce(ir, (-7, 99))]))
"""
    completed = subprocess.run([sys.executable, "-c", code, str(path)], text=True, capture_output=True, check=True)
    assert json.loads(completed.stdout) == [-2, 3, [0, 0, 1]]


@pytest.mark.parametrize("bound", (["text", "0"], ["integer", "0X00"], ["integer", "0x3"]))
def test_domain_descriptors_are_validated_before_publication(bound: object) -> None:
    raw = dumps(lower(delayed(IntegerSymbols(minimum=0, maximum=2), 0).ir))
    record = cast(dict[str, object], json.loads(raw))
    cast(list[dict[str, object]], record["domains"])[0]["minimum"] = bound
    request = Evaluation()
    with pytest.raises((ContractError, MissingImplementation)):
        loads(json.dumps(record).encode(), evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
