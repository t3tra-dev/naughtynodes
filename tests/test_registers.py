"""Shared config atoms preserve simultaneous updates, scope, and native failures."""

from dataclasses import replace

import pytest

from naughtynodes import compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit, Undefined
from naughtynodes.machine.config_opt import simplify
from naughtynodes.models import RegisterMachine
from naughtynodes.properties import FiniteConfigurations, FiniteControl, Proven, Refuted, check
from naughtynodes.transition import Selection


@pytest.mark.parametrize("selection", list(Selection))
def test_swap_reads_one_old_config_and_shares_simplification(selection: Selection) -> None:
    domain = FiniteSymbols[str](("s", "i"))
    with RegisterMachine.builder(input_domain=domain, fields=("x", "y"), selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(1, 2))
        b.set_final(q)
        x, y = b.field("x"), b.field("y")
        b.transition(source=q, target=q, guard=b.symbol("s"), updates={"x": y, "y": x})
        b.transition(
            source=q, target=q, guard=b.symbol("i"), updates={"x": b.add(x, b.add(b.integer(0), b.integer(1))), "y": y}
        )
        machine = b.finish(accept=b.both(b.equal(x, b.integer(2)), b.equal(y, b.integer(1))))
    optimized = replace(machine, ir=simplify(machine.ir))
    assert not optimized.ir.reference.cached
    for word, expected in (((), False), (("s",), True), (("s", "s"), False), (("i",), False), (("s", "i"), False)):
        assert machine.reference_accepts(word) is expected
        assert machine.accepts(word) is expected
        assert optimized.accepts(word) is expected
    encoded = compiler.lower(optimized, to=EncodedIR)
    assert Evaluation().snapshot(encoded).body.schema == machine.ir.schema
    assert isinstance(check(machine, FiniteControl), Proven)
    assert isinstance(check(encoded, FiniteConfigurations), Refuted)


def test_field_scope_types_and_update_arity_are_checked_before_publication() -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x", "y")) as b:
        q = b.state()
        b.set_initial(q, values=(0, 0))
        with pytest.raises(ContractError, match="every config field"):
            b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.integer(0)})
        with RegisterMachine.builder(input_domain=domain, fields=("x", "y")) as foreign:
            with pytest.raises(ContractError):
                b.transition(
                    source=q, target=q, guard=b.boolean(True), updates={"x": foreign.field("x"), "y": b.field("y")}
                )
        with pytest.raises(ContractError, match="Unknown config field"):
            b.field("z")


def test_register_failures_charge_completed_native_work() -> None:
    with RegisterMachine.builder(input_domain=FiniteSymbols[str](("a",)), fields=("x", "y")) as b:
        q = b.state()
        b.set_initial(q, values=(10, 0))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"x": b.subtract(b.field("x"), b.integer(1)), "y": b.field("y")},
        )
        machine = b.finish(accept=b.boolean(True))
    evaluation = Evaluation()
    with pytest.raises(Undefined, match="negative"):
        machine.accepts(("a",) * 11, evaluation=evaluation)
    assert evaluation.usage.operations > 100
    assert machine.accepts(("a",) * 10)
    with pytest.raises(ResourceLimit):
        machine.accepts(("a",) * 10, budget=ResourceBudget(max_operations=10))


def test_native_register_program_checks_field_indices_and_simultaneous_update_arity() -> None:
    from naughtynodes._native import (
        Integer,
        RegisterSelection,
        RegisterTable,
        ScalarDomain,
        ScalarInstruction,
        ScalarOpcode,
        ScalarProgram,
    )

    domain = FiniteSymbols[str](("a",))
    zero = Integer(False, ())

    def make(field: int = 0, updates: tuple[int, ...] = (0, 0)) -> RegisterTable:
        instructions = [
            ScalarInstruction(ScalarOpcode.FIELD, field, 0, zero),
            ScalarInstruction(ScalarOpcode.BOOLEAN, 1, 0, zero),
        ]
        return RegisterTable(
            domain.context.native,
            domain.type.identity,
            0,
            (zero, zero),
            RegisterSelection.EXISTENTIAL,
            ScalarProgram((0, 0), instructions, (ScalarDomain(zero, zero),)),
            1,
            (0, 1),
            (0,),
            (1,),
            updates,
            (1,),
            (1,),
        )

    assert make().run((0,)).accepted
    for field, updates in ((2, (0, 0)), (0, (0,)), (0, (0, 1)), (0, (0, 2))):
        with pytest.raises(ValueError):
            make(field, updates)
    with pytest.raises(ValueError, match="overflow"):
        RegisterTable.storage_size(1, (1 << 32) - 1, 1, 0, (1 << 32) - 1)
