"""Static type preservation and the runtime boundaries that justify it."""

from collections.abc import Generator
from dataclasses import dataclass
from typing import assert_type

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Request
from naughtynodes.foundation.ir import Attributes, attribute
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.models import ExistentialAcceptor, RegisterMachine
from naughtynodes.properties import (
    CheckResult,
    Determinism,
    Deterministic,
    Evidence,
    Proven,
    Refuted,
    check,
)


def test_request_delegation_retains_heterogeneous_result_types_and_shares_work() -> None:
    calls: list[str] = []

    def count(_evaluation: Evaluation) -> Generator[Request[object], object, int]:
        yield from ()
        calls.append("count")
        return 7

    def word(_evaluation: Evaluation) -> Generator[Request[object], object, tuple[str, ...]]:
        yield from ()
        calls.append("word")
        return ("x", "y")

    integer, symbols = Request(object(), count), Request(object(), word)

    def use(_evaluation: Evaluation) -> Generator[Request[object], object, str]:
        n = yield from integer
        s = yield from symbols
        assert_type(n, int)
        assert_type(s, tuple[str, ...])
        assert (yield from integer) == n
        return "".join(s) * n

    result = Evaluation().resolve(Request(object(), use))
    assert_type(result, str)
    assert result == "xy" * 7 and calls == ["count", "word"]


def test_typed_request_delegation_remains_nonrecursive_and_budgeted() -> None:
    owner = object()

    def task(depth: int) -> Request[int]:
        def run(_evaluation: Evaluation) -> Generator[Request[object], object, int]:
            if depth == 0:
                return 0
            previous = yield from task(depth - 1)
            assert_type(previous, int)
            return previous + 1

        return Request((owner, depth), run)

    assert Evaluation().resolve(task(1_500)) == 1_500
    request = Evaluation(ResourceBudget(max_operations=20))
    with pytest.raises(ResourceLimit):
        request.resolve(task(100))
    assert request.usage.operations > 0
    assert Evaluation().resolve(task(100)) == 100


def test_attributes_preserve_exact_kinds_and_inferred_types() -> None:
    attrs: Attributes = (("integer", 3), ("flag", True), ("name", "x"))
    assert_type(attribute(attrs, 0, int), int)
    assert_type(attribute(attrs, 1, bool), bool)
    assert_type(attribute(attrs, 2, str), str)
    assert attribute(attrs, 0, int) == 3
    with pytest.raises(ContractError, match="exactly int"):
        attribute(attrs, 1, int)
    with pytest.raises(ContractError, match="exactly str"):
        attribute(attrs, 0, str)


def test_property_results_are_covariant_without_losing_exact_verification(acceptor: ExistentialAcceptor[str]) -> None:
    result = check(acceptor, Deterministic)
    assert_type(result, CheckResult[Determinism])
    assert isinstance(result, Proven)
    evidence: Evidence[object] = result.evidence
    assert evidence is result.evidence
    snapshot = Evaluation().snapshot(acceptor)
    evidence.verify(snapshot, Deterministic)
    refuted = Refuted(Deterministic, "test refutation", subject=snapshot.identity, observation=acceptor.ir.observation)

    def combine[P](positive: Proven[P], negative: Refuted[P]) -> tuple[CheckResult[object], ...]:
        return positive, negative

    assert combine(result, refuted) == (result, refuted)


def test_register_transformations_preserve_the_concrete_self_type() -> None:
    @dataclass(frozen=True, slots=True)
    class Named(RegisterRelation):
        label: str = "extension"

    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=()) as builder:
        start = builder.state()
        builder.set_initial(start, values=())
        builder.set_final(start)
        machine = builder.finish(accept=builder.boolean(True))
    relation = Evaluation().snapshot(machine).body.relation
    assert isinstance(relation, RegisterRelation)
    named = Named(relation.program, relation.finals, relation.terminal, relation.selection)
    pruned = named.prune_rules(Evaluation())
    rebuilt = named.with_program(named.program, named.observation_roots)
    assert_type(pruned, Named)
    assert_type(rebuilt, Named)
    assert pruned.label == rebuilt.label == "extension"
