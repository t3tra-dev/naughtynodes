"""Unbounded stack configs participate in the existing owned Boolean cursor composition."""

from itertools import product

import pytest
from tests.test_stack_machine import brackets

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.labels import FINITE_ENUMERATION, FINITE_SOURCE, open_boolean
from naughtynodes.machine.repr import MachineIR
from naughtynodes.machine.stack import StackCursor, StackRelation, StackRule
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Checkers, FiniteConfigurations, FiniteControl, Proven, Scope, Unknown
from naughtynodes.semantics.stack import StackConfig, StackUpdate
from naughtynodes.standard import acceptance


def even_length(domain: FiniteSymbols[str]) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        even, odd = b.state(), b.state()
        b.set_initial(even)
        b.set_final(even)
        for source, target in ((even, odd), (odd, even)):
            for symbol in domain.symbols:
                b.transition(source=source, target=target, input=b.symbol(symbol))
        return b.finish()


def test_stack_and_finite_products_share_demand_execution_in_either_order() -> None:
    source = brackets()
    runtime = acceptance(checkers=Checkers())
    source = ExistentialAcceptor(source.input_domain, source.ir, runtime=runtime)
    assert isinstance(source.input_domain, FiniteSymbols)
    finite = even_length(source.input_domain)
    pairs = (automata.product(source, finite), automata.product(finite, source), automata.product(source, source))
    assert all(not p.ir.reference.cached and p.runtime is runtime for p in pairs)
    for size in range(6):
        for word in product(source.input_domain.symbols, repeat=size):
            expected = source.accepts(word) and finite.accepts(word)
            assert all(p.accepts(word) == expected for p in pairs)
    request = Evaluation(ResourceBudget(max_states=100))
    assert pairs[0].accepts(("(", ")"), evaluation=request)
    assert request.usage.states < 100
    assert isinstance(runtime.checkers.evaluate(pairs[0], FiniteControl, Evaluation()), Proven)
    # The factor's finite control is not evidence that its full stack space is finite.
    assert isinstance(runtime.checkers.evaluate(source, FiniteConfigurations, Evaluation()), Unknown)
    assert FINITE_ENUMERATION.resolve(Evaluation().snapshot(source)) is None
    with pytest.raises(ContractError) as failure:
        pairs[0].accepts((")", "invalid"))
    assert dict(failure.value.diagnostic.details)["position"] == "1"


def test_two_independent_unbounded_stacks_compose_without_a_finite_space_claim() -> None:
    domain = FiniteSymbols[str](("a", "b", "c", "d"))
    alphabet = FiniteSymbols[str](("x",), context=domain.context)
    empty, top = Word(alphabet.type, ()), Word(alphabet.type, (0,))

    def factor(push: int, pop: int) -> ExistentialAcceptor[str]:
        relation = StackRelation(
            domain.type,
            alphabet.type,
            1,
            StackConfig(0, empty),
            frozenset({0}),
            tuple(
                StackRule(0, label, 0, StackUpdate(top if label == pop else empty, top if label == push else empty))
                for label in range(4)
            ),
        )
        return ExistentialAcceptor(domain, MachineIR.from_relation(relation))

    left, right = factor(0, 1), factor(2, 3)
    combined = automata.product(left, right)
    for word in ((), ("a", "c", "b", "d"), ("a", "c", "d"), ("b", "c", "d"), ("c", "a", "d", "b")):
        assert combined.accepts(word) == (left.accepts(word) and right.accepts(word))
    checks = acceptance().checkers
    limited = Evaluation(ResourceBudget(max_operations=1500))
    finite = checks.evaluate(combined, FiniteConfigurations.within(Scope.REACHABLE), limited)
    assert isinstance(finite, Unknown)
    assert limited.usage.operations > 0
    assert combined.accepts(("a", "c", "b", "d"))


def test_stack_handles_are_request_local_and_close_releases_config_storage() -> None:
    source = brackets()
    snapshot = Evaluation().snapshot(source)
    provider = FINITE_SOURCE.require(snapshot)
    assert provider.total
    first = open_boolean(provider, Evaluation())
    second = open_boolean(provider, Evaluation())
    assert isinstance(first, StackCursor) and isinstance(second, StackCursor)
    row = first.successors(first.initial)
    assert len(row) == 1 and first.configs[row[0][1]].stack.indices == (0,)
    assert first.configs[0].location == first.configs[row[0][1]].location == 0
    with pytest.raises(ContractError, match="handle"):
        second.accepting(row[0][1])
    first.close()
    first.close()
    assert not first.configs and not first.rows and not first.indices
    with pytest.raises(ContractError, match="closed"):
        first.successors(0)
    assert second.accepting(0)
    second.close()


def test_stack_product_closes_all_opened_cursors_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    source = brackets()
    combined = automata.product(source, source)
    request = Evaluation()
    request.snapshot(combined)
    closed: list[StackCursor] = []
    close = StackCursor.close

    def track(cursor: StackCursor) -> None:
        close(cursor)
        closed.append(cursor)

    monkeypatch.setattr(StackCursor, "close", track)
    with request.allowance(ResourceBudget(max_states=8)), pytest.raises(ResourceLimit):
        combined.accepts(("(",) * 20, evaluation=request)
    assert closed and all(not c.configs and not c.rows and not c.indices for c in closed)
    assert request.usage.states > 0
    assert combined.accepts(("(", ")"))
