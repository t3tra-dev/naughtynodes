"""The counter adapter preserves the full config semantics, without enumerating configs."""

from dataclasses import dataclass, replace
from itertools import product
from random import Random
from typing import cast

import pytest
from tests.test_counter import balanced

from naughtynodes._native import (
    Integer,
    RegisterSelection,
    RegisterTable,
    ScalarDomain,
    ScalarInstruction,
    ScalarOpcode,
    ScalarProgram,
)
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_machine import lower as finite_lower
from naughtynodes.encoded.lowering.from_registers import CONTRACT
from naughtynodes.encoded.operations import acceptance_kernels, accepts
from naughtynodes.encoded.registers import LAYOUT as LAYOUT
from naughtynodes.encoded.registers import STORAGE as STORAGE
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit, Undefined
from naughtynodes.foundation.evaluation import explain
from naughtynodes.foundation.native import from_integer, to_integer
from naughtynodes.foundation.semantics import compare_observations
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import CounterMachine
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, register_schema
from naughtynodes.transition import Consumption, MachineSchema, Selection


def test_counter_lowering_is_lazy_and_compares_observations() -> None:
    machine = balanced()
    encoded = lower(machine, to=EncodedIR)
    assert encoded.layout == LAYOUT and not encoded.reference.cached
    description = explain(encoded)
    assert description[-1].candidates
    assert any(step.definition == CONTRACT.definition for step in description)
    assert encoded.observation is not None and machine.ir.observation is not None
    binding = CONTRACT.semantic_mapping.bind(machine.ir.observation, encoded.observation)
    samples = tuple(word for size in range(7) for word in product(range(2), repeat=size))
    comparison = compare_observations(
        binding,
        samples,
        lambda word: machine.reference_accepts(tuple("+-"[i] for i in cast(tuple[int, ...], word))),
        lambda word: accepts(encoded, cast(tuple[int, ...], word)),
        source_result=BOOLEAN_RESULT,
    )
    assert comparison.checked == len(samples) and comparison.mismatch is None
    body = Evaluation().snapshot(encoded).body
    assert isinstance(body.data, RegisterTable)
    assert body.data.location_count == 1 and body.data.transition_count == 2
    assert body.storage.residents[0].bytes == body.data.byte_count
    assert accepts(encoded, (0,) * 200 + (1,) * 200)
    with pytest.raises(MissingImplementation):
        finite_lower(machine.ir)


def test_counter_arithmetic_preserves_signed_intermediates_and_large_integers() -> None:
    random = Random(42)
    for bits in (0, 1, 31, 32, 33, 63, 64, 65, 127, 256, 1024, 16000):
        for _ in range(4):
            initial = random.getrandbits(bits)
            subtract = random.getrandbits(bits) * random.choice((-1, 1))
            add = random.getrandbits(bits) * random.choice((-1, 1))
            expected = initial - subtract + add
            with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
                q = b.state()
                b.set_initial(q, counter=initial)
                b.set_final(q)
                value = b.add(b.subtract(b.counter, b.integer(subtract)), b.integer(add))
                guard = b.either(b.symbol("a"), b.both(b.at_end(), b.negate(b.boolean(True))))
                b.transition(source=q, target=q, guard=guard, update=value)
                check = b.both(b.equal(b.counter, b.integer(expected)), b.less(b.integer(-1), b.counter))
                machine = b.finish(accept=b.both(b.at_end(), check))
            encoded = lower(machine, to=EncodedIR)
            if expected < 0:
                with pytest.raises(Undefined, match="negative"):
                    machine.reference_accepts("a")
                with pytest.raises(Undefined, match="negative"):
                    accepts(encoded, (0,))
            else:
                assert machine.reference_accepts("a") and accepts(encoded, (0,))
            assert from_integer(to_integer(subtract, Evaluation())) == subtract


def test_counter_program_is_iterative_and_registers_are_not_control_locations() -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        value, one = b.counter, b.integer(1)
        for _ in range(1500):
            value = b.add(value, one)
        b.transition(source=q, target=q, guard=b.boolean(True), update=value)
        machine = b.finish(accept=b.equal(b.counter, b.integer(1500)))
    encoded = lower(machine, to=EncodedIR)
    assert accepts(encoded, (0,))
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, RegisterTable) and table.instruction_count > 1500 and table.location_count == 1


@pytest.mark.parametrize("selection", list(Selection))
def test_selection_order_epsilon_consumption_and_terminal_precedence(selection: Selection) -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",)), selection=selection) as b:
        start, dead, final = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        truth, end = b.boolean(True), b.at_end()
        b.transition(source=start, target=dead, guard=truth, update=b.counter)
        # Interleave another source; grouping must preserve the order within start's row.
        b.transition(source=final, target=dead, guard=end, update=b.integer(-1), consumption=Consumption.EPSILON)
        b.transition(source=start, target=final, guard=truth, update=b.counter)
        machine = b.finish(accept=truth)
    encoded = lower(machine, to=EncodedIR)
    if selection is Selection.UNIQUE:
        evaluation = Evaluation()
        with pytest.raises(ContractError, match="overlapping"):
            acceptance_kernels().run(encoded, (0,), evaluation)
        assert evaluation.usage.operations > 0
    else:
        assert accepts(encoded, (0,)) is (selection is Selection.EXISTENTIAL)
        assert accepts(encoded, (0,)) == machine.reference_accepts("a")
    assert not accepts(encoded, ())  # ONE rules are disabled at EOF.


def divergent() -> CounterMachine[str]:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](())) as b:
        q = b.state()
        b.set_initial(q)
        b.transition(
            source=q,
            target=q,
            guard=b.at_end(),
            update=b.add(b.counter, b.integer(1)),
            consumption=Consumption.EPSILON,
        )
        return b.finish(accept=b.boolean(False))


def test_priority_skips_consuming_rules_at_end_and_takes_enabled_epsilon_rule() -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",)), selection=Selection.PRIORITY) as b:
        start, dead, final = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        truth = b.boolean(True)
        b.transition(source=start, target=dead, guard=truth, update=b.counter)
        b.transition(
            source=start,
            target=final,
            guard=truth,
            update=b.add(b.counter, b.integer(1)),
            consumption=Consumption.EPSILON,
        )
        machine = b.finish(accept=b.equal(b.counter, b.integer(1)))
    encoded = lower(machine, to=EncodedIR)
    assert accepts(encoded, ()) and machine.reference_accepts(())
    assert not accepts(encoded, (0,)) and not machine.reference_accepts("a")


@pytest.mark.parametrize("resource", ["operations", "states", "transitions", "bytes"])
def test_native_counter_budget_failures_preserve_partial_consumption(resource: str) -> None:
    encoded = lower(divergent(), to=EncodedIR)
    resident = Evaluation().snapshot(encoded).body.storage
    assert resident is not None
    budgets = {
        "operations": ResourceBudget(max_operations=50),
        "states": ResourceBudget(max_states=10),
        "transitions": ResourceBudget(max_transitions=10),
        "bytes": ResourceBudget(max_bytes=resident.residents[0].bytes + 1000),
    }
    evaluation = Evaluation(budgets[resource])
    with pytest.raises(ResourceLimit):
        acceptance_kernels().run(encoded, (), evaluation)
    assert evaluation.usage.operations > 0
    assert evaluation.usage.bytes > resident.residents[0].bytes
    assert getattr(evaluation.usage, resource) <= getattr(budgets[resource], "max_" + resource)


def test_epsilon_config_cycles_terminate_and_late_negative_updates_report_usage() -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](())) as b:
        q = b.state()
        b.set_initial(q)
        b.transition(source=q, target=q, guard=b.at_end(), update=b.counter, consumption=Consumption.EPSILON)
        machine = b.finish(accept=b.boolean(False))
    encoded = lower(machine, to=EncodedIR)
    assert not accepts(encoded, (), budget=ResourceBudget(max_states=10))
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q, counter=2)
        b.transition(source=q, target=q, guard=b.boolean(True), update=b.subtract(b.counter, b.integer(1)))
        machine = b.finish(accept=b.boolean(False))
    encoded = lower(machine, to=EncodedIR)
    Evaluation().snapshot(encoded)
    evaluation = Evaluation()
    with pytest.raises(Undefined, match="negative"):
        acceptance_kernels().run(encoded, (0, 0, 0), evaluation)
    assert evaluation.usage.transitions == 3  # One resident rule plus two completed updates.
    assert evaluation.usage.operations > 10


def test_failed_counter_lowering_is_retryable_and_cached_storage_is_budgeted() -> None:
    encoded = lower(balanced(), to=EncodedIR)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(encoded)
    assert not encoded.reference.cached
    snapshot = Evaluation().snapshot(encoded)
    assert encoded.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(encoded)
    assert Evaluation().snapshot(encoded) is snapshot
    assert accepts(encoded, (0, 1))


def test_unsupported_counter_representation_fails_only_when_requested() -> None:
    @dataclass(frozen=True)
    class Other:
        schema: MachineSchema

    domain = FiniteSymbols[str](("a",))
    source = MachineIR.from_relation(Other(register_schema(domain.type, 1, Selection.EXISTENTIAL)))
    encoded = lower(source, to=EncodedIR)
    assert not encoded.reference.cached
    with pytest.raises(MissingImplementation, match="representation"):
        Evaluation().snapshot(encoded)
    assert not encoded.reference.cached


def test_native_counter_construction_checks_register_types_domains_and_ownership() -> None:
    domain = FiniteSymbols[str](("a",))
    zero = Integer(False, ())
    integer = ScalarInstruction(ScalarOpcode.FIELD, 0, 0, zero)
    truth = ScalarInstruction(ScalarOpcode.BOOLEAN, 1, 0, zero)

    def make(program: list[ScalarInstruction], *, terminal: int = 1, guard: int = 1, update: int = 0) -> RegisterTable:
        return RegisterTable(
            domain.context.native,
            domain.type.identity,
            0,
            (zero,),
            RegisterSelection.EXISTENTIAL,
            ScalarProgram((0,), program, (ScalarDomain(zero, zero),)),
            terminal,
            (0, 1),
            (0,),
            (guard,),
            (update,),
            (1,),
            (1,),
        )

    for bad in (
        ScalarInstruction(ScalarOpcode.ADD, 1, 0, zero),  # Boolean arithmetic.
        ScalarInstruction(ScalarOpcode.NOT, 0, 0, zero),
        ScalarInstruction(ScalarOpcode.ADD, 2, 0, zero),  # Forward register reference.
        ScalarInstruction(ScalarOpcode.INPUT_VALUE, 0, 0, Integer(False, (1,))),
        ScalarInstruction(ScalarOpcode.BOOLEAN, 2, 0, zero),
    ):
        with pytest.raises(ValueError):
            make([integer, truth, bad])
    for terminal, guard, update in ((0, 1, 0), (1, 0, 0), (1, 1, 1)):
        with pytest.raises(ValueError):
            make([integer, truth], terminal=terminal, guard=guard, update=update)
    program = [integer, truth]
    table = make(program)
    program.clear()  # The native table owns its program.
    assert table.run((0,)).accepted
    schema = register_schema(domain.type, 1, Selection.EXISTENTIAL)
    STORAGE.publish((schema, None), table, trusted_native=True)
    with pytest.raises(ContractError):
        STORAGE.publish((register_schema(domain.type, 1, Selection.PRIORITY), None), table, trusted_native=True)
    other = FiniteSymbols[str](("a",), context=domain.context)
    with pytest.raises(ContractError):
        STORAGE.publish((register_schema(other.type, 1, Selection.EXISTENTIAL), None), table, trusted_native=True)
    with pytest.raises(ContractError):
        STORAGE.publish((schema, None), table)

    def unmeasured(_table: RegisterTable) -> tuple[()]:
        return ()

    replacement = replace(STORAGE, measure=unmeasured)
    owner = replacement.publish((schema, None), table, trusted_native=True)
    with pytest.raises(MissingImplementation):
        acceptance_kernels().run(EncodedIR.from_body(EncodedBody(owner)), (), Evaluation())


@pytest.mark.parametrize("word", [(True,), (-1,), (2,), (1 << 64,)])
def test_counter_encoded_execution_rejects_invalid_symbols(word: tuple[int, ...]) -> None:
    with pytest.raises(ContractError, match="domain"):
        accepts(lower(balanced(), to=EncodedIR), word)
