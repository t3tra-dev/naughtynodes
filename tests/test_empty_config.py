"""The empty field product is a config with only its control location."""

from dataclasses import replace
from itertools import product

import pytest

from naughtynodes._native import RegisterTable, ScalarInstruction, ScalarOpcode, ScalarProgram
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.encoded.lowering.from_register_output import lower as lower_output
from naughtynodes.encoded.lowering.from_registers import lower
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.native import to_integer
from naughtynodes.foundation.semantics import Pending
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.machine.config_opt import normalize, simplify
from naughtynodes.machine.operations import accepts
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.unfold import unfold, unfold_output
from naughtynodes.models import FunctionalWordTransducer, RegisterMachine, RegisterTransducer
from naughtynodes.properties import FiniteConfigurations, FiniteControl, Proven, check
from naughtynodes.semantics.config import config_type
from naughtynodes.transition import Consumption, Selection


@pytest.mark.parametrize("selection", tuple(Selection))
def test_empty_updates_keep_control_flow_consumption_and_terminal_acceptance(selection: Selection) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with RegisterMachine.builder(input_domain=domain, fields=(), selection=selection) as b:
        start, even, odd = b.state(), b.state(), b.state()
        b.set_initial(start, values=())
        b.set_final(even)
        b.transition(source=start, target=even, guard=b.boolean(True), updates={}, consumption=Consumption.EPSILON)
        b.transition(source=even, target=odd, guard=b.symbol("a"), updates={})
        b.transition(source=odd, target=even, guard=b.symbol("a"), updates={})
        source = b.finish(accept=b.at_end())
    assert source.ir.schema.config.parameters == ()
    encoded = lower(source.ir)
    restored = loads(dumps(encoded))
    expanded = unfold(source.ir)
    for target in (source, encoded, restored, expanded):
        for property_ in (FiniteControl, FiniteConfigurations, FINITE_REACHABLE):
            assert isinstance(check(target, property_), Proven)
    for size in range(4):
        for word in product(domain.symbols, repeat=size):
            expected = len(word) % 2 == 0 and "b" not in word
            indices = tuple(domain.index(s) for s in word)
            assert source.reference_accepts(word) == source.accepts(word) == expected
            assert encoded_accepts(encoded, indices) == encoded_accepts(restored, indices) == expected
            assert accepts(expanded, indices, Evaluation()) == expected
    # No synthetic field or update is introduced by either adapter.
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, RegisterTable)
    assert table.field_count == 0 and not table.updates
    for transform in (simplify, normalize):
        result = replace(source, ir=transform(source.ir))
        assert result.accepts(("a", "a")) and not result.accepts(("a",))


@pytest.mark.parametrize("finite_input", (False, True))
def test_input_and_output_expressions_work_without_registers(finite_input: bool) -> None:
    domain = FiniteSymbols[int]((-5, 0, 2)) if finite_input else IntegerSymbols()
    with RegisterTransducer.builder(input_domain=domain, fields=()) as b:
        even, odd = b.state(), b.state()
        b.set_initial(even, values=())
        b.set_final(even)
        current = b.input_value(at_end=0)
        for start, target in ((even, odd), (odd, even)):
            b.transition(source=start, target=target, guard=b.boolean(True), updates={}, output=b.emit(current))
        source = b.finish(accept=b.at_end())
    encoded = lower_output(source.ir)
    restored = loads(dumps(encoded))
    for target in (source, encoded, restored):
        for property_ in (FiniteControl, FiniteConfigurations, FINITE_REACHABLE):
            assert isinstance(check(target, property_), Proven)
    assert source.transduce(()) == ()
    assert source.reference_transduce((2,)) is source.transduce((2,)) is None
    assert source.reference_transduce((-5, 2)) == source.transduce((-5, 2)) == (-5, 2)
    # Encoded executes internal values; the surface decodes semantic symbols.
    inputs = (0, 2) if finite_input else (-5, 2)
    assert transduce(encoded, inputs) == transduce(restored, inputs) == inputs
    combined = source.compose(source)
    assert combined.transduce((-5, 2)) == (-5, 2)
    stream = combined.stream()
    assert isinstance(stream.feed((-5,)), Pending)
    assert stream.feed((2,), final=True) == (-5, 2)
    if finite_input:
        expanded = FunctionalWordTransducer(domain, domain, unfold_output(source.ir))
        assert expanded.transduce((-5, 2)) == (-5, 2)
        assert expanded.transduce((2,)) is None
    for transform in (simplify, normalize):
        transformed = replace(source, ir=transform(source.ir))
        assert transformed.transduce((-5, 2)) == (-5, 2)


def test_zero_field_contracts_still_validate_arity_names_and_native_field_reads() -> None:
    domain = FiniteSymbols[str](("a",))
    for fields in (("",), ("x", "x")):
        with pytest.raises(ContractError, match="names"):
            RegisterMachine.builder(input_domain=domain, fields=fields)
    with RegisterMachine.builder(input_domain=domain, fields=()) as b:
        state = b.state()
        with pytest.raises(ContractError):
            b.set_initial(state, values=(0,))
        b.set_initial(state, values=())
        with pytest.raises(ContractError, match="Unknown config field"):
            b.field("missing")
        with pytest.raises(ContractError, match="every config field"):
            b.transition(source=state, target=state, guard=b.boolean(True), updates={"extra": b.integer(0)})
        b.set_final(state)
        source = b.finish(accept=b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    with pytest.raises(ContractError):
        replace(relation.program, initial=replace(relation.program.initial, values=(0,)))
    with pytest.raises(ContractError):
        config_type(domain.type, -1)
    with pytest.raises(ContractError):
        config_type(domain.type, 0, (domain.type,))
    target = lower(source.ir)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(target)
    assert not target.reference.cached
    table = Evaluation().snapshot(target).body.data
    assert isinstance(table, RegisterTable)
    with pytest.raises(ValueError, match="field index"):
        ScalarProgram(
            (), (ScalarInstruction(ScalarOpcode.FIELD, 0, 0, to_integer(0, Evaluation())),), table.program.domains
        )
