"""Small, explicit fixtures for the construction and extension contracts."""

import pytest

from naughtynodes._native import AcceptorStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Assessment, Checker, Checkers, Deterministic, Verdict


@pytest.fixture
def alphabet() -> FiniteSymbols[str]:
    return FiniteSymbols(["0", "1"], context=Context())


@pytest.fixture
def acceptor(alphabet: FiniteSymbols[str]) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
        state = builder.state()
        builder.set_initial(state)
        builder.set_final(state)
        builder.transition(source=state, input=builder.symbol("0"), target=state)
        builder.transition(source=state, input=builder.symbol("1"), target=state)
        return builder.finish()


@pytest.fixture
def checkers() -> Checkers:
    # A test extension, not a production determinism implementation.
    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        body = snapshot.body
        assert isinstance(body, MachineBody)
        assert isinstance(body.relation, FiniteRelation)
        storage = body.relation.storage
        assert isinstance(storage, AcceptorStorage)
        for state in range(storage.state_count):
            labels: set[int] = set()
            for transition in storage.transitions(state):
                if transition.input is None or transition.input in labels:
                    return Assessment(Verdict.REFUTED, "Ambiguous or epsilon transition.")
                labels.add(transition.input)
        return Assessment(Verdict.PROVEN)

    registry = Checkers()
    registry.register(Checker(DefinitionKey("tests", "deterministic"), Deterministic, STAGE, inspect), trusted=True)
    return registry
