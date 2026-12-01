"""Representation-owned Boolean builders preserve every edge or reject unsupported graphs."""

from dataclasses import replace
from itertools import product

import pytest
from nn_demo.symbolic import INTERVAL_BUILDER, INTERVAL_ENUMERATION, SymbolicBuilder

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine.labels import FINITE_BUILDER, FINITE_ENUMERATION
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor


def epsilon_cycle() -> ExistentialAcceptor[str]:
    domain = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, target=r, input=None)
        b.transition(source=r, target=q, input=None)
        b.transition(source=r, target=r, input=b.symbol("a"))
        return b.finish()


def test_finite_graph_roundtrip_preserves_epsilon_cycles_and_acceptance() -> None:
    source = epsilon_cycle()
    assert isinstance(source.input_domain, FiniteSymbols)
    request = Evaluation()
    provider = FINITE_ENUMERATION.require(request.snapshot(source))
    builder = FINITE_BUILDER.require(request.snapshot(source))
    graph, finals = provider.read(request)
    target = builder.publish(graph, finals, request)
    result = ExistentialAcceptor(source.input_domain, MachineIR.from_relation(target.body.relation))
    assert isinstance(automata.equivalent(source, result), automata.Equivalent)
    for size in range(4):
        for word in product(source.input_domain.symbols, repeat=size):
            assert result.accepts(word) == source.accepts(word)


def test_graph_construction_checks_references_and_keeps_interrupted_work() -> None:
    source = epsilon_cycle()
    provider = FINITE_ENUMERATION.require(Evaluation().snapshot(source))
    builder = FINITE_BUILDER.require(Evaluation().snapshot(source))
    graph, finals = provider.read(Evaluation())
    for invalid in (
        replace(graph, epsilon=((2,), ())),
        replace(graph, epsilon=((True,), ())),
        replace(graph, epsilon=((),)),
        replace(graph, initial=-1),
    ):
        with pytest.raises(ContractError):
            builder.publish(invalid, finals, Evaluation())
    with pytest.raises(ContractError):
        builder.publish(graph, frozenset({2}), Evaluation())
    request = Evaluation(ResourceBudget(max_transitions=1))
    with pytest.raises(ResourceLimit):
        builder.publish(graph, finals, request)
    assert request.usage.states == 2 and request.usage.transitions == 1 and request.usage.bytes > 0
    assert source.accepts(())
    result = builder.publish(graph, finals, Evaluation())
    assert ExistentialAcceptor(source.input_domain, MachineIR.from_relation(result.body.relation)).accepts(())


def test_interval_builder_rejects_epsilon_instead_of_changing_the_language() -> None:
    with SymbolicBuilder(Context()) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()
    provider = INTERVAL_ENUMERATION.require(Evaluation().snapshot(source))
    builder = INTERVAL_BUILDER.require(Evaluation().snapshot(source))
    graph, finals = provider.read(Evaluation())
    with pytest.raises(PreconditionError, match="epsilon-free"):
        builder.publish(replace(graph, epsilon=((0,),)), finals, Evaluation())
    result = builder.publish(graph, finals, Evaluation())
    assert replace(source, ir=MachineIR.from_relation(result.body.relation)).accepts(())
