import json
from dataclasses import replace
from itertools import product

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_registers import lower
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.config import ConfigField
from naughtynodes.machine.config_opt import simplify
from naughtynodes.models import RegisterMachine
from naughtynodes.properties import FiniteConfigurations, Proven, check


def remembered() -> RegisterMachine[str]:
    domain = FiniteSymbols[str](("a", "b"))
    previous = ConfigField("previous", domain.type)
    seen = ConfigField.boolean("seen", domain.context)
    equal = ConfigField.boolean("equal", domain.context)
    with RegisterMachine.builder(input_domain=domain, fields=(previous, seen, equal)) as b:
        q = b.state()
        b.set_initial(q, values=("a", False, False))
        b.set_final(q)
        event = b.input_value(at_end="b")
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={
                "previous": event,
                "seen": b.boolean(True),
                "equal": b.both(b.field(seen), b.same_symbol(event, b.field(previous))),
            },
        )
        return b.finish(accept=b.field(equal))


def test_input_symbol_memory_and_boolean_fields_share_simultaneous_updates_and_native_lowering() -> None:
    source = remembered()
    optimized = replace(source, ir=simplify(source.ir))
    encoded = lower(optimized.ir)
    restored = loads(dumps(encoded))
    for size in range(6):
        for word in product(("a", "b"), repeat=size):
            expected = size >= 2 and word[-1] == word[-2]
            assert source.reference_accepts(word) is expected
            assert optimized.accepts(word) is expected
            assert accepts(restored, tuple(("a", "b").index(s) for s in word)) is expected
    assert isinstance(check(source, FiniteConfigurations), Proven)
    assert isinstance(check(encoded, FiniteConfigurations), Proven)
    assert Evaluation().snapshot(restored).body.schema.config.parameters[0] == restored.schema.input


def test_typed_fields_reject_domain_confusion_and_wrong_initial_or_update_types() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    previous = ConfigField("previous", domain.type)
    with RegisterMachine.builder(input_domain=domain, fields=(previous,)) as b:
        q = b.state()
        with pytest.raises(ContractError):
            b.set_initial(q, values=(0,))
        b.set_initial(q, values=("a",))
        with pytest.raises(ContractError):
            b.field("previous")
        with pytest.raises(ContractError):
            b.transition(source=q, target=q, guard=b.boolean(True), updates={"previous": b.integer(0)})
        foreign = FiniteSymbols[str](("a", "b", "c"), context=domain.context)
        with pytest.raises(ContractError):
            b.field(ConfigField("previous", foreign.type))


def test_typed_artifact_rejects_rebinding_program_fields_to_incompatible_types() -> None:
    artifact = json.loads(dumps(lower(remembered().ir)))
    # Changing a field read to integer interpretation changes the meaning, so construction must reject it.
    read = next(op for op in artifact["storages"][0]["table"]["program"] if op[0] == "SYMBOL_FIELD")
    read[0] = "FIELD"
    with pytest.raises(ContractError):
        loads(json.dumps(artifact).encode())
