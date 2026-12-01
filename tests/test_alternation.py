"""Positive formulas preserve simultaneous obligations through finite-language transformations."""

from dataclasses import dataclass
from itertools import product

import pytest

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.alternating import AlternatingRelation, acceptance_kernels, install_checkers, to_nfa
from naughtynodes.machine.opt import determinize, minimize
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor, LanguageRecognizer
from naughtynodes.properties import Checkers, Deterministic, FiniteConfigurations, FiniteControl, Proven, Unknown
from naughtynodes.semantics.alternation import Branches
from naughtynodes.standard import acceptance
from naughtynodes.standard import install_checkers as install_standard_checkers


def one(state: int) -> Branches:
    return Branches((frozenset({state}),))


def test_alternating_construction_rejects_inherited_formula_semantics() -> None:
    @dataclass(frozen=True, slots=True)
    class RejectBranches(Branches):
        def evaluate(self, values: tuple[bool, ...], evaluation: Evaluation) -> bool:
            return False

    domain = FiniteSymbols[str](("a",))
    # The override rejects where its standard OR/AND representation accepts.
    # Publication must fail before either execution or obligation expansion.
    formula = RejectBranches((frozenset({0}),))
    with pytest.raises(ContractError, match="exact.*Branches"):
        AlternatingRelation(domain.type, 0, frozenset({0}), ((formula,),))


def test_relation_subclasses_require_their_own_execution_analysis_and_transformations() -> None:
    @dataclass(frozen=True, slots=True)
    class RejectRelation(AlternatingRelation):
        def accepts(self, word: tuple[int, ...], evaluation: Evaluation) -> bool:
            evaluation.consume(operations=1)
            return False

    domain = FiniteSymbols[str](("a",))
    relation = RejectRelation(domain.type, 0, frozenset({0}), ((one(0),),))
    source = MachineIR.from_relation(relation)
    checks = Checkers()
    install_checkers(checks)
    for claim in (FiniteControl, FiniteConfigurations):
        assert isinstance(checks.evaluate(source, claim, Evaluation()), Unknown)
    kernels = acceptance_kernels()
    with pytest.raises(MissingImplementation):
        kernels.run(source, (0,), Evaluation())
    transformed = to_nfa(source, checkers=checks)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(transformed)
    assert not transformed.reference.cached

    # MachineIR remains extensible; execution is selected by an explicit
    # registration, rather than inherited from the standard relation's shape.
    kernels.register(
        Kernel(
            DefinitionKey("tests.alternating", "explicit-relation"),
            lambda s: type(s.body.relation) is RejectRelation,
            lambda _s, word, e: relation.accepts(word, e),
        )
    )
    assert not kernels.run(source, (0,), Evaluation())


def both_letters() -> LanguageRecognizer[str]:
    domain = FiniteSymbols[str](("#", "a", "b"))
    false = Branches(())
    relation = AlternatingRelation(
        domain.type,
        0,
        frozenset({3}),
        (
            (Branches((frozenset({1, 2}),)), false, false),
            (false, one(3), one(1)),
            (false, one(2), one(3)),
            (false, one(3), one(3)),
        ),
    )
    return LanguageRecognizer(domain, MachineIR.from_relation(relation))


def test_conjunction_is_not_existential_successor_enumeration() -> None:
    source = both_letters()
    for count in range(5):
        for word in product(("a", "b"), repeat=count):
            assert source.accepts(("#", *word)) == ("a" in word and "b" in word)
    assert not source.accepts(()) and not source.accepts(("a", "b"))
    checks = Checkers()
    install_standard_checkers(checks)
    assert isinstance(checks.evaluate(source, FiniteConfigurations, Evaluation()), Proven)
    assert isinstance(checks.evaluate(source, Deterministic, Evaluation()), Unknown)


def test_alternating_to_nfa_preserves_and_then_determinization_works() -> None:
    source = both_letters()
    assert isinstance(source.input_domain, FiniteSymbols)
    result = ExistentialAcceptor(source.input_domain, minimize(determinize(to_nfa(source.ir))))
    for count in range(5):
        for word in product(source.input_domain.symbols, repeat=count):
            assert result.accepts(word) == source.accepts(word)


@pytest.mark.parametrize("explicit", (False, True))
def test_registered_obligation_expansion_prepares_a_finite_algorithm(explicit: bool) -> None:
    source = both_letters()
    runtime = acceptance(checkers=Checkers()) if explicit else None
    configured = LanguageRecognizer(source.input_domain, source.ir, runtime=runtime)
    planned = automata.determinize(configured)
    assert not planned.ir.reference.cached
    request = Evaluation()
    assert planned.accepts(("#", "a", "b"), evaluation=request)
    assert not planned.accepts(("#", "a"))
    assert any(d.code == "selected-preparation" and "expand-obligations" in d.message for d in request.diagnostics)


def test_default_preparations_survive_minimization_and_composition() -> None:
    source = both_letters()
    minimal = automata.minimize(source)
    left, right = automata.determinize(source), automata.determinize(source)
    joined = automata.product(left, right)
    direct_product = automata.product(source, source)
    for word, expected in (((), False), (("#", "a"), False), (("#", "a", "b"), True)):
        assert minimal.accepts(word) == joined.accepts(word) == direct_product.accepts(word) == expected


def test_distinct_explicit_registries_are_not_silently_merged() -> None:
    source = both_letters()
    left = LanguageRecognizer(source.input_domain, source.ir, runtime=acceptance(checkers=Checkers()))
    right = LanguageRecognizer(source.input_domain, source.ir, runtime=acceptance(checkers=Checkers()))
    with pytest.raises(ContractError, match="shared execution registry"):
        automata.product(left, right)


@pytest.mark.parametrize("value", (False, True))
def test_empty_boolean_branches_preserve_their_identities(value: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    formula = Branches((frozenset(),)) if value else Branches(())
    source = MachineIR.from_relation(AlternatingRelation(domain.type, 0, frozenset(), ((formula,),)))
    direct, expanded = LanguageRecognizer(domain, source), ExistentialAcceptor(domain, to_nfa(source))
    assert not direct.accepts(()) and not expanded.accepts(())
    for count in (1, 2, 5):
        assert direct.accepts(("a",) * count) == value
        assert expanded.accepts(("a",) * count) == value


def test_formula_references_and_expansion_resources_are_checked() -> None:
    source = both_letters()
    with pytest.raises(ContractError):
        AlternatingRelation(source.input_domain.type, 0, frozenset(), ((one(5), one(0), one(0)),))
    request = Evaluation()
    request.snapshot(source)
    with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
        request.snapshot(to_nfa(source.ir))
    assert source.accepts(("#", "a", "b"))
