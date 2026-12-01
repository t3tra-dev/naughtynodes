"""Infinite recurrence, transient acceptance, product phase and nominal query boundaries."""

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.buchi import BuchiRelation
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import BuchiMachine, ExistentialAcceptor
from naughtynodes.properties import Checkers, FiniteConfigurations, Proven
from naughtynodes.semantics.omega import UltimatelyPeriodic
from naughtynodes.standard import install_checkers


def recurring_a() -> BuchiMachine[str]:
    domain = FiniteSymbols[str](("a", "b"))
    relation = BuchiRelation(
        domain.type,
        0,
        frozenset({1}),
        (
            (frozenset({1}), frozenset({0})),
            (frozenset({1}), frozenset({0})),
        ),
    )
    return BuchiMachine(domain, MachineIR.from_relation(relation))


@pytest.mark.parametrize("prefix", ((), ("a",), ("b", "a", "b")))
@pytest.mark.parametrize("period", (("a",), ("b",), ("a", "b"), ("b", "b", "a")))
def test_buchi_observes_infinite_visits_not_a_finite_endpoint(prefix: tuple[str, ...], period: tuple[str, ...]) -> None:
    source = recurring_a()
    assert source.accepts(UltimatelyPeriodic(prefix, period)) == ("a" in period)
    assert source.accepts(UltimatelyPeriodic(prefix + period, period + period)) == ("a" in period)


def test_a_dead_end_is_not_an_accepting_infinite_run() -> None:
    domain = FiniteSymbols[str](("a",))
    relation = BuchiRelation(domain.type, 0, frozenset({0}), ((frozenset(),),))
    source = BuchiMachine(domain, MachineIR.from_relation(relation))
    assert not source.accepts(UltimatelyPeriodic((), ("a",)))


def test_period_position_is_part_of_the_recurrence_product() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    empty = frozenset[int]()
    relation = BuchiRelation(
        domain.type,
        0,
        frozenset({0}),
        (
            (frozenset({1}), empty),
            (empty, frozenset({0})),
        ),
    )
    source = BuchiMachine(domain, MachineIR.from_relation(relation))
    assert source.accepts(UltimatelyPeriodic((), ("a", "b")))
    assert not source.accepts(UltimatelyPeriodic((), ("a", "b", "a")))


def test_nondeterministic_recurrent_run_and_nonrecursive_search() -> None:
    domain = FiniteSymbols[str](("a",))
    count = 1200
    rows = tuple((frozenset({(i + 1) % count, count}),) for i in range(count)) + ((frozenset({count}),),)
    relation = BuchiRelation(domain.type, 0, frozenset({count - 1}), rows)
    source = BuchiMachine(domain, MachineIR.from_relation(relation))
    assert source.accepts(UltimatelyPeriodic((), ("a",)))


def test_buchi_query_cannot_be_reinterpreted_as_finite_language() -> None:
    source = recurring_a()
    with pytest.raises(ContractError):
        ExistentialAcceptor(source.input_domain, source.ir)
    with pytest.raises(ContractError):
        UltimatelyPeriodic((), ())
    with pytest.raises(ContractError):
        source.accepts(UltimatelyPeriodic(("b",), ("invalid",)))
    checks = Checkers()
    install_checkers(checks)
    assert isinstance(checks.evaluate(source.ir, FiniteConfigurations, Evaluation()), Proven)
    request = Evaluation(ResourceBudget(max_states=0))
    with pytest.raises(ResourceLimit):
        source.accepts(UltimatelyPeriodic((), ("a",)), evaluation=request)
    assert request.usage.operations > 0


def test_bad_period_uses_the_same_position_in_surface_and_kernel_diagnostics() -> None:
    source = recurring_a()
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, BuchiRelation)
    with pytest.raises(ContractError) as surface:
        source.accepts(UltimatelyPeriodic(("a", "b"), ("b", "invalid")))
    with pytest.raises(ContractError) as internal:
        relation.accepts(UltimatelyPeriodic((0, 1), (1, 3)), Evaluation())
    for failure in (surface, internal):
        assert failure.value.diagnostic.code == "input-domain"
        assert dict(failure.value.diagnostic.details)["position"] == "3"
