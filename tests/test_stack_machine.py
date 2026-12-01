"""Unbounded typed config values, demand execution and verified finite expansion."""

from dataclasses import replace
from itertools import product

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine.opt import determinize, minimize
from naughtynodes.machine.repr import MachineIR
from naughtynodes.machine.stack import StackRelation, StackRule, unfold
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Checkers, FiniteConfigurations, FiniteControl, Proven, Scope, Unknown
from naughtynodes.semantics.stack import StackConfig, StackUpdate
from naughtynodes.standard import install_checkers


def brackets(*, bounded: bool = False) -> ExistentialAcceptor[str]:
    inputs = FiniteSymbols[str](("(", ")"))
    stack = FiniteSymbols[str](("open",), context=inputs.context)
    empty, top = Word(stack.type, ()), Word(stack.type, (0,))
    relation = StackRelation(
        inputs.type,
        stack.type,
        2 if bounded else 1,
        StackConfig(0, empty),
        frozenset({0}),
        (
            StackRule(0, 0, 1 if bounded else 0, StackUpdate(empty, top)),
            StackRule(1 if bounded else 0, 1, 0, StackUpdate(top, empty)),
        ),
    )
    return ExistentialAcceptor(inputs, MachineIR.from_relation(relation))


def balanced(word: tuple[str, ...]) -> bool:
    depth = 0
    for symbol in word:
        depth += 1 if symbol == "(" else -1
        if depth < 0:
            return False
    return depth == 0


def test_stack_values_are_not_finite_control_handles() -> None:
    machine = brackets()
    for count in range(7):
        for word in product(("(", ")"), repeat=count):
            assert machine.accepts(word) == balanced(word)
    assert machine.accepts(("(",) * 400 + (")",) * 400)
    checks = Checkers()
    install_checkers(checks)
    assert isinstance(checks.evaluate(machine, FiniteControl, Evaluation()), Proven)
    for scope in (Scope.ALL_CONFIGS, Scope.REACHABLE):
        assert isinstance(checks.evaluate(machine, FiniteConfigurations.within(scope), Evaluation()), Unknown)


def test_stack_prefix_guard_and_pure_replacement() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    old = Word(domain.type, (0, 1, 0))
    update = StackUpdate(Word(domain.type, (0, 1)), Word(domain.type, (1,)))
    assert update.apply(old, Evaluation()) == Word(domain.type, (1, 0))
    assert old.indices == (0, 1, 0)
    assert update.apply(Word(domain.type, (1, 0)), Evaluation()) is None
    assert update.apply(Word(domain.type, (0,)), Evaluation()) is None
    other = FiniteSymbols[str](("b", "a"), context=domain.context)
    with pytest.raises(ContractError):
        update.apply(Word(other.type, (0, 1)), Evaluation())


@pytest.mark.parametrize("alternate", (False, True))
def test_stack_interpretation_binds_construction_queries_and_finite_expansion(alternate: bool) -> None:
    inputs = FiniteSymbols[str](("pop",))
    alphabet = FiniteSymbols[str](("a", "b"), context=inputs.context)
    other = replace(alphabet.encoding, interpretation=DefinitionKey("tests.stack", "swapped-symbols"))
    encoding, wrong = (other, alphabet.encoding) if alternate else (alphabet.encoding, other)
    top, empty = Word(alphabet.type, (0,), encoding=encoding), Word(alphabet.type, (), encoding=encoding)
    initial = StackConfig(0, top)
    relation = StackRelation(
        inputs.type, alphabet.type, 1, initial, frozenset({0}), (StackRule(0, 0, 0, StackUpdate(top, empty)),)
    )
    assert relation.encoding == encoding
    bad = Word(alphabet.type, (0,), encoding=wrong)
    with pytest.raises(ContractError, match="representation"):
        replace(relation, initial=StackConfig(0, bad))
    with pytest.raises(ContractError, match="representation"):
        replace(relation, rules=(StackRule(0, 0, 0, StackUpdate(bad, Word(alphabet.type, (), encoding=wrong))),))
    foreign = StackConfig(0, bad)
    with pytest.raises(ContractError, match="representation"):
        relation.accepting(foreign)
    with pytest.raises(ContractError, match="representation"):
        relation.step(foreign, 0, Evaluation())
    machine = ExistentialAcceptor(inputs, MachineIR.from_relation(relation))
    explicit = ExistentialAcceptor(inputs, unfold(machine.ir, max_depth=1))
    for word in ((), ("pop",), ("pop", "pop")):
        assert machine.accepts(word) == explicit.accepts(word) == (len(word) == 1)
    (successor,) = relation.step(initial, 0, Evaluation())
    assert successor.stack.encoding == encoding and successor.stack.indices == ()


def test_stack_binding_includes_value_bounds_even_for_empty_words() -> None:
    inputs = FiniteSymbols[str](("a",))
    alphabet = FiniteSymbols[str](("x", "y"), context=inputs.context)
    empty = Word(alphabet.type, ())
    restricted = Word(alphabet.type, (), encoding=replace(alphabet.encoding, minimum=1))
    with pytest.raises(ContractError, match="representation"):
        StackRelation(
            inputs.type,
            alphabet.type,
            1,
            StackConfig(0, empty),
            frozenset({0}),
            (StackRule(0, 0, 0, StackUpdate(restricted, restricted)),),
        )


def test_bounded_expansion_connects_existing_finite_optimizations() -> None:
    source = brackets(bounded=True)
    checks = Checkers()
    install_checkers(checks)
    planned = unfold(source.ir, max_depth=1, checkers=checks)
    machine = ExistentialAcceptor(source.input_domain, minimize(determinize(planned, checkers=checks), checkers=checks))
    for count in range(6):
        for word in product(("(", ")"), repeat=count):
            assert machine.accepts(word) == source.accepts(word)
    assert isinstance(checks.evaluate(planned, FiniteConfigurations, Evaluation()), Proven)
    assert isinstance(checks.evaluate(source, FiniteConfigurations, Evaluation()), Unknown)


def test_unfolding_checks_the_bound_instead_of_discarding_paths() -> None:
    source = brackets()
    planned = unfold(source.ir, max_depth=2)
    request = Evaluation()
    with pytest.raises(PreconditionError, match="exceeds"):
        request.snapshot(planned)
    assert request.usage.states > 0 and request.usage.bytes > 0
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(planned)


def test_stack_allocation_and_failure_work_share_the_request() -> None:
    source = brackets()
    request = Evaluation()
    request.snapshot(source)
    with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
        source.accepts(("(", ")"), evaluation=request)
    with pytest.raises(ContractError):
        source.accepts((")", "invalid"))
    failed = Evaluation(ResourceBudget(max_operations=600))
    with pytest.raises(ResourceLimit):
        failed.snapshot(unfold(source.ir, max_depth=100))
    assert failed.usage.operations > 0


def test_stack_rejection_does_not_hide_an_invalid_input_suffix() -> None:
    source = brackets()
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, StackRelation)
    request = Evaluation()
    with pytest.raises(ContractError) as failure:
        relation.accepts((1, 1, 9), request)
    assert failure.value.diagnostic.code == "input-domain"
    assert dict(failure.value.diagnostic.details)["position"] == "2"
    assert request.usage.operations >= 3
