"""Pure old-config expressions, consumption, and selection have separate contracts."""

from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.models import CounterMachine
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.transition import Consumption, Selection


def balanced() -> CounterMachine[str]:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("+", "-"))) as b:
        state = b.state()
        b.set_initial(state)
        b.set_final(state)
        zero, one = b.integer(0), b.integer(1)
        b.transition(source=state, target=state, guard=b.symbol("+"), update=b.add(b.counter, one))
        b.transition(
            source=state,
            target=state,
            guard=b.both(b.symbol("-"), b.less(zero, b.counter)),
            update=b.subtract(b.counter, one),
        )
        return b.finish(accept=b.equal(b.counter, zero))


def test_counter_tracks_full_config_and_old_value_updates() -> None:
    machine = balanced()
    assert machine.accepts("") and machine.accepts("++--+-")
    assert not machine.accepts("-+") and not machine.accepts("++-")
    body = Evaluation().snapshot(machine).body
    assert body.schema.config.python_type is RegisterConfig
    assert isinstance(body.relation, RegisterRelation)
    assert body.relation.program.locations == 1
    assert machine.accepts("+" * 200 + "-" * 200)


@pytest.mark.parametrize("selection,expected", [(Selection.EXISTENTIAL, True), (Selection.PRIORITY, False)])
def test_selection_does_not_collapse_to_a_set(selection: Selection, expected: bool) -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",)), selection=selection) as b:
        start, dead, final = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        for target in (dead, final):
            b.transition(source=start, target=target, guard=b.boolean(True), update=b.counter)
        machine = b.finish(accept=b.boolean(True))
    assert machine.accepts("a") is expected


def test_unique_selection_rejects_overlap_and_epsilon_growth_is_budgeted() -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",)), selection=Selection.UNIQUE) as b:
        q = b.state()
        b.set_initial(q)
        for _ in range(2):
            b.transition(source=q, target=q, guard=b.boolean(True), update=b.counter)
        machine = b.finish(accept=b.boolean(True))
    with pytest.raises(ContractError, match="overlapping"):
        machine.accepts("a")
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q)
        b.transition(
            source=q,
            target=q,
            guard=b.at_end(),
            update=b.add(b.counter, b.integer(1)),
            consumption=Consumption.EPSILON,
        )
        divergent = b.finish(accept=b.boolean(False))
    with pytest.raises(ResourceLimit):
        divergent.accepts("", budget=ResourceBudget(max_states=30))


def test_counter_rejects_foreign_values_locations_and_wrong_types() -> None:
    domain = FiniteSymbols[str](("a",))
    with CounterMachine.builder(input_domain=domain) as a, CounterMachine.builder(input_domain=domain) as b:
        q, foreign = a.state(), b.state()
        with pytest.raises(ConstructionError):
            a.set_initial(foreign)
        a.set_initial(q)
        with pytest.raises(ConstructionError):
            a.add(a.counter, b.counter)
        with pytest.raises(ContractError):
            a.transition(source=q, target=q, guard=cast(Value[bool], a.counter), update=a.counter)
        machine = a.finish(accept=a.boolean(True))
        with pytest.raises(ConstructionError):
            a.state()
    assert not machine.accepts("")


def test_surface_acceptance_selects_lowered_native_kernel_and_reuses_the_plan() -> None:
    machine = balanced()
    evaluation = Evaluation()
    assert machine.accepts("++--", evaluation=evaluation)
    assert machine.reference_accepts("++--")
    assert any(item.code == "selected-execution" for item in evaluation.diagnostics)
    assert any(item.code == "selected-kernel" and "register-accepts" in item.message for item in evaluation.diagnostics)
    # A cached lowering still observes its resident storage under a new request.
    with pytest.raises(ResourceLimit):
        machine.accepts("", budget=ResourceBudget(max_bytes=0))
    assert machine.accepts("+-")
