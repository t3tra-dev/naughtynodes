"""Observation conditions belong to a particular input, including property scope and parameters."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Premise,
    Property,
    Proven,
    Scope,
    Unknown,
    Verdict,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True)
class Relation:
    schema: MachineSchema
    allowed: bool


P = Property(DefinitionKey("tests.inputs", "condition"), bool, parameters=(("bound", 2),))
Q = Property(DefinitionKey("tests.inputs", "structural"), int)
MAPPING = replace(SemanticMapping.preserve(LANGUAGE), requires=frozenset({P.definition}))


def subjects() -> tuple[MachineIR, MachineIR, Checkers]:
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    good, bad = (MachineIR.from_relation(Relation(schema, value)) for value in (True, False))
    checks = Checkers()

    def inspect(snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        assert isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Relation)
        return Assessment(Verdict.PROVEN if snapshot.body.relation.allowed else Verdict.REFUTED)

    checks.register(Checker(DefinitionKey("tests.inputs", "p"), P, STAGE, inspect), trusted=True)
    checks.register(
        Checker(DefinitionKey("tests.inputs", "q"), Q, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
    )
    return good, bad, checks


def test_mapping_prerequisites_are_local_and_failure_gates_validation() -> None:
    with pytest.raises(ContractError, match="same input"):
        Premise(STAGE, (Q,), MAPPING)
    good, bad, checks = subjects()
    calls: list[bool] = []
    rule = Derivation(
        DefinitionKey("tests.inputs", "derive"),
        Q,
        STAGE,
        (Premise(STAGE, (Q, P), MAPPING), Premise(STAGE, (Q,))),
        lambda _s, _t, _e: calls.append(True) is None,
    )
    checks.register_derivation(rule, trusted=True)
    assert isinstance(checks.derive(rule.definition, (bad, good), good, Evaluation()), Unknown)
    assert not calls
    assert isinstance(checks.derive(rule.definition, (good, bad), good, Evaluation()), Proven)
    assert calls == [True]


@pytest.mark.parametrize("other", [P.within(Scope.REACHABLE), replace(P, parameters=(("bound", 3),))])
def test_premise_checks_the_exact_property(other: Property[bool]) -> None:
    good, _bad, checks = subjects()
    calls: list[bool] = []
    rule = Derivation(
        DefinitionKey("tests.inputs", "exact"),
        Q,
        STAGE,
        (Premise(STAGE, (other,), MAPPING),),
        lambda _s, _t, _e: calls.append(True) is None,
    )
    checks.register_derivation(rule, trusted=True)
    assert isinstance(checks.evaluate(good, P, Evaluation()), Proven)
    assert isinstance(checks.derive(rule.definition, (good,), good, Evaluation()), Unknown)
    assert not calls


def test_repeated_mapping_checks_each_input() -> None:
    good, bad, checks = subjects()
    calls: list[bool] = []
    rule = Derivation(
        DefinitionKey("tests.inputs", "repeated"),
        Q,
        STAGE,
        (Premise(STAGE, (P,), MAPPING),),
        lambda _s, _t, _e: calls.append(True) is None,
        repeated=True,
    )
    checks.register_derivation(rule, trusted=True)
    assert isinstance(checks.derive(rule.definition, (good, bad), good, Evaluation()), Unknown)
    assert not calls
    assert isinstance(checks.derive(rule.definition, (good, good), good, Evaluation()), Proven)
