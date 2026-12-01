"""Native finite acceptance handles nondeterminism, epsilon closure, and per-request budgets."""

from dataclasses import dataclass

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, Ref, ResourceBudget
from naughtynodes.foundation.ir import Transaction
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


def test_nondeterminism_and_epsilon_closure_before_and_after_input(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, branch, consumed, final, dead = (b.state() for _ in range(5))
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=branch)
        b.transition(source=branch, input=None, target=start)
        b.transition(source=branch, input=b.symbol("0"), target=dead)
        b.transition(source=branch, input=b.symbol("0"), target=consumed)
        b.transition(source=consumed, input=None, target=final)
        b.transition(source=consumed, input=b.symbol("1"), target=consumed)
        machine = b.finish()
    assert not machine.accepts(())
    assert machine.accepts(("0",))
    assert machine.accepts(("0", "1", "1"))
    assert not machine.accepts(("1",))
    assert not machine.accepts(("0", "0"))


def test_native_work_budget_is_enforced_on_every_execution(acceptor: ExistentialAcceptor[str]) -> None:
    relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(relation, FiniteRelation)
    native = relation.storage.run((0, 1))
    assert native.accepted
    assert native.usage.operations > 1
    with pytest.raises(ResourceLimit, match="operations"):
        acceptor.accepts(("0", "1"), budget=ResourceBudget(max_operations=native.usage.operations))
    request = Evaluation()
    assert acceptor.accepts(("0", "1"), evaluation=request)
    # Input conversion, route discovery and dispatch share the native work budget.
    assert request.usage.operations > native.usage.operations
    for _ in range(2):
        assert acceptor.accepts(("0", "1"), budget=ResourceBudget(max_operations=request.usage.operations))
        with pytest.raises(ResourceLimit, match="operations"):
            acceptor.accepts(("0", "1"), budget=ResourceBudget(max_operations=native.usage.operations))
    with pytest.raises(ResourceLimit, match="operations"):
        acceptor.accepts((), budget=ResourceBudget(max_operations=0))
    with pytest.raises(ResourceLimit, match="states"):
        acceptor.accepts((), budget=ResourceBudget(max_states=0))
    with pytest.raises(ContractError, match="outside"):
        acceptor.accepts(("missing",))
    with pytest.raises(ValueError, match="outside"):
        relation.storage.run((2,))
    assert acceptor.accepts(())


def test_empty_alphabet_and_epsilon_cycle() -> None:
    alphabet = FiniteSymbols[str]([])
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=final)
        b.transition(source=final, input=None, target=start)
        machine = b.finish()
    assert machine.accepts(())
    with pytest.raises(ContractError, match="outside"):
        machine.accepts(("0",))


def test_execution_does_not_assume_general_relations_are_enumerable(alphabet: FiniteSymbols[str]) -> None:
    @dataclass(frozen=True)
    class OpaqueRelation:
        schema: MachineSchema

    schema = acceptor_schema(alphabet.type)
    body = MachineBody(schema, OpaqueRelation(schema))
    snapshot = Transaction[MachineBody](alphabet.context, STAGE, lambda _: None).commit(body)
    ir = MachineIR(Ref.ready(alphabet.context, STAGE, snapshot, lambda _: None), schema)
    with pytest.raises(MissingImplementation, match="No kernel capabilities"):
        ExistentialAcceptor(alphabet, ir).accepts(())
