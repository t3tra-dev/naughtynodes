"""Model refinements are semantic declarations; only bound Evidence makes a concrete view."""

from collections.abc import Hashable
from dataclasses import FrozenInstanceError, dataclass, replace
from typing import assert_type, cast

import pytest

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine.alternating import AlternatingRelation, to_nfa
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.models import (
    DFA,
    NFA,
    CompleteDFA,
    ExistentialAcceptor,
    FiniteAcceptor,
    LanguageRecognizer,
    RegisterMachine,
)
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Complete,
    Deterministic,
    EpsilonFree,
    Evidence,
    FiniteAlphabet,
    FiniteConfigurations,
    FiniteControl,
    Property,
    Proven,
    Refuted,
    Scope,
    check,
)
from naughtynodes.semantics.alternation import Branches
from naughtynodes.standard import acceptance
from naughtynodes.transition import Selection


class DeterministicFirst[S: Hashable](ExistentialAcceptor[S], requires=(Deterministic,)):
    pass


class IndependentDFA[S: Hashable](DeterministicFirst[S], requires=(FiniteConfigurations, Deterministic, EpsilonFree)):
    pass


def facts(source: LanguageRecognizer[str], *claims: Property[object]) -> tuple[Evidence[object], ...]:
    results = tuple(check(source, claim) for claim in claims)
    assert all(isinstance(result, Proven) for result in results)
    return tuple(result.evidence for result in results if isinstance(result, Proven))


def test_refinement_compares_atoms_without_nominal_ancestry() -> None:
    assert NFA is FiniteAcceptor
    assert DFA not in IndependentDFA.__mro__ and IndependentDFA not in DFA.__mro__
    assert IndependentDFA.requires == DFA.requires == frozenset({FiniteConfigurations, Deterministic, EpsilonFree})
    declarations = (LanguageRecognizer, ExistentialAcceptor, NFA, DFA, IndependentDFA, CompleteDFA)
    for left in declarations:
        for right in declarations:
            assert issubclass(left, right) == left.refines(right)
    assert DFA.refines(IndependentDFA) and IndependentDFA.refines(DFA)
    assert CompleteDFA.refines(NFA) and not NFA.refines(CompleteDFA)
    assert not ExistentialAcceptor.refines(NFA)
    assert not issubclass(str, ExistentialAcceptor) and not issubclass(LanguageRecognizer, ExistentialAcceptor)
    assert ExistentialAcceptor.refines(object) and issubclass(ExistentialAcceptor, object)


def test_scope_parameters_and_semantic_family_are_separate_atoms() -> None:
    class Reachable[S: Hashable](ExistentialAcceptor[S], requires=(FiniteConfigurations.within(Scope.REACHABLE),)):
        pass

    class FiniteLanguage[S: Hashable](LanguageRecognizer[S], requires=(FiniteConfigurations,)):
        pass

    class FiniteLocations[S: Hashable](ExistentialAcceptor[S], requires=(FiniteControl,)):
        pass

    class Bounded[S: Hashable](
        ExistentialAcceptor[S], requires=(replace(FiniteConfigurations, parameters=(("bound", 3),)),)
    ):
        pass

    for declaration in (Reachable, FiniteLocations, Bounded):
        assert not declaration.refines(NFA) and not NFA.refines(declaration)
    assert not DFA.refines(Reachable)  # Scope implications belong to explicit evidence derivation.
    assert not FiniteLanguage.refines(NFA)
    assert NFA.refines(FiniteLanguage)


def test_declarations_are_immutable_and_dataclass_recreation_keeps_local_atoms() -> None:
    @dataclass(frozen=True, slots=True)
    class Declared[S: Hashable](ExistentialAcceptor[S], requires=(Deterministic, FiniteConfigurations, EpsilonFree)):
        pass

    assert Declared.refines(DFA) and DFA.refines(Declared)
    for name in ("requires", "__model__"):
        with pytest.raises(TypeError, match="immutable"):
            setattr(Declared, name, frozenset())
        with pytest.raises(TypeError, match="immutable"):
            delattr(Declared, name)
    with pytest.raises(ContractError, match="Property"):

        class Invalid(ExistentialAcceptor[str], requires=(cast(Property[object], object()),)):
            pass

        del Invalid


def test_views_keep_one_ir_and_reuse_proofs_without_checker_calls(acceptor: ExistentialAcceptor[str]) -> None:
    registry = Checkers(cache_size=0)

    def should_not_run(_snapshot: object, _evaluation: Evaluation) -> Assessment:
        pytest.fail("Binding and comparing models must not run a Checker.")

    registry.register(
        Checker(DefinitionKey("tests.views", "never"), Deterministic, STAGE, should_not_run), trusted=True
    )
    host = Compiler(checkers=registry)
    source = replace(acceptor, runtime=host.runtime(acceptance))
    proven = facts(source, FiniteConfigurations, Deterministic, EpsilonFree, Complete)
    request = Evaluation()
    complete = CompleteDFA[str].view(source, proofs=proven, evaluation=request)
    assert_type(complete, CompleteDFA[str])
    independent = IndependentDFA[str].view(complete, evaluation=request)
    assert_type(independent, IndependentDFA[str])
    nfa = NFA[str].view(independent, evaluation=request)
    assert_type(nfa, FiniteAcceptor[str])
    again = CompleteDFA[str].view(nfa, evaluation=request)
    for view in (complete, independent, nfa, again):
        assert view.ir is source.ir and view.input_domain is source.input_domain and view.runtime is source.runtime
        assert view.proofs == proven
        assert request.snapshot(view) is request.snapshot(source)
    assert isinstance(independent, DFA) and isinstance(complete, IndependentDFA)
    assert not isinstance(source, DFA) and not isinstance(nfa, CompleteDFA)
    assert not request.diagnostics  # Verification did not run analysis or adopt global facts.
    assert complete.accepts(("0", "1"), evaluation=request)
    assert automata.minimize(independent).accepts(("0", "1"))
    assert isinstance(host.lower(complete, to=EncodedIR), EncodedIR)
    assert request.usage.operations > 0 and request.usage.bytes > 0


def test_view_needs_every_exact_proof_and_rejects_construction_bypasses(acceptor: ExistentialAcceptor[str]) -> None:
    finite, deterministic, epsilon = facts(acceptor, FiniteConfigurations, Deterministic, EpsilonFree)
    for proofs in (
        (),
        (finite,),
        (deterministic,),
        (finite, deterministic),
        (finite, epsilon),
        (deterministic, epsilon),
    ):
        with pytest.raises(ContractError, match="needs evidence"):
            DFA[str].view(acceptor, proofs=proofs)
    for declaration in (FiniteAcceptor[str], DFA[str], IndependentDFA[str], CompleteDFA[str]):
        with pytest.raises(ContractError, match="needs evidence"):
            declaration(acceptor.input_domain, acceptor.ir)
    assert isinstance(acceptor.input_domain, FiniteSymbols)
    with pytest.raises(ContractError, match="view"):
        DFA.builder(input_domain=acceptor.input_domain)
    wrong = facts(acceptor, FiniteConfigurations.within(Scope.REACHABLE))
    with pytest.raises(ContractError, match="needs evidence"):
        DFA[str].view(acceptor, proofs=(deterministic, epsilon, *wrong))
    with pytest.raises(ContractError, match="issued Evidence"):
        NFA[str].view(acceptor, proofs=(cast(Evidence[object], object()),))


def test_extra_proofs_are_verified_before_deduplication_and_rebinding(acceptor: ExistentialAcceptor[str]) -> None:
    proven = facts(acceptor, FiniteConfigurations, Deterministic, EpsilonFree)
    view = DFA[str].view(acceptor, proofs=(*proven, *proven))
    assert view.proofs == proven
    other = ExistentialAcceptor(
        acceptor.input_domain, MachineIR.from_relation(Evaluation().snapshot(acceptor).body.relation)
    )
    with pytest.raises(ContractError, match="this snapshot"):
        DFA[str].view(other, proofs=proven)
    with pytest.raises(ContractError, match="this snapshot"):
        NFA[str].view(view, proofs=facts(other, FiniteConfigurations))
    with pytest.raises(ContractError, match="this snapshot"):
        replace(view, ir=other.ir)
    with pytest.raises(FrozenInstanceError):
        setattr(view, "ir", other.ir)


def test_view_budget_counts_verification_and_leaves_the_source_intact(acceptor: ExistentialAcceptor[str]) -> None:
    proven = facts(acceptor, FiniteConfigurations, Deterministic, EpsilonFree)
    request = Evaluation()
    request.snapshot(acceptor)
    before = request.usage.operations
    with request.allowance(ResourceBudget(max_bytes=64)), pytest.raises(ResourceLimit):
        DFA[str].view(acceptor, proofs=proven, evaluation=request)
    assert request.usage.operations > before
    assert not acceptor.proofs
    assert DFA[str].view(acceptor, proofs=proven).accepts(("0",))


def test_base_view_keeps_lazy_ir_without_implying_finiteness(acceptor: ExistentialAcceptor[str]) -> None:
    pending = automata.determinize(acceptor)
    assert not pending.ir.reference.cached
    request = Evaluation(ResourceBudget(max_operations=0, max_states=0, max_bytes=0))
    view = ExistentialAcceptor[str].view(pending, evaluation=request)
    assert view.ir is pending.ir and not view.ir.reference.cached and not view.proofs
    assert not isinstance(view, NFA)


def test_nfa_includes_dfa_and_epsilon_without_requiring_actual_nondeterminism() -> None:
    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=final)
        source = b.finish()
    view = NFA[str].view(source, proofs=facts(source, FiniteConfigurations))
    assert view.accepts(()) and not view.accepts(("a",))
    result = check(view, Deterministic)
    assert not isinstance(result, Proven)


def test_generalized_nfa_does_not_imply_a_finite_alphabet() -> None:
    domain = IntegerSymbols()
    with RegisterMachine.builder(input_domain=domain, fields=(), selection=Selection.EXISTENTIAL) as b:
        q = b.state()
        b.set_initial(q, values=())
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={})
        register = b.finish(accept=b.at_end())
    source = ExistentialAcceptor(domain, register.ir)
    view = NFA[int].check(source).require()
    assert view.ir is source.ir and view.input_domain is domain
    assert view.accepts(()) and view.accepts((-1, 10**100))
    assert isinstance(check(view, FiniteConfigurations), Proven)
    assert isinstance(check(view, FiniteAlphabet), Refuted)

    class FiniteAlphabetNFA[S: Hashable](NFA[S], requires=(FiniteAlphabet,)):
        pass

    report = FiniteAlphabetNFA[int].check(view)
    assert any(isinstance(outcome, Refuted) and outcome.property == FiniteAlphabet for outcome in report.outcomes)
    with pytest.raises(PreconditionError, match="finite-alphabet"):
        report.require()


def test_partial_dfa_rejects_missing_transitions_without_silently_completing(
    acceptor: ExistentialAcceptor[str],
) -> None:
    assert isinstance(acceptor.input_domain, FiniteSymbols)
    with ExistentialAcceptor.builder(input_domain=acceptor.input_domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("0"), target=q)
        source = b.finish()
    view = DFA[str].check(source).require()
    assert view.ir is source.ir
    assert view.accepts(()) and view.accepts(("0", "0"))
    assert not view.accepts(("1",)) and not view.accepts(("0", "1"))
    report = CompleteDFA[str].check(view)
    assert any(isinstance(outcome, Refuted) and outcome.property == Complete for outcome in report.outcomes)
    with pytest.raises(PreconditionError, match="complete"):
        report.require()

    class ClassicalDFA[S: Hashable](CompleteDFA[S], requires=(FiniteAlphabet,)):
        pass

    complete = ClassicalDFA[str].check(acceptor).require()
    assert complete.ir is acceptor.ir
    assert complete.accepts(("0", "1"))


def test_alternation_is_not_an_nfa_until_its_branching_is_transformed() -> None:
    domain = FiniteSymbols[str](("a",))
    formula = Branches((frozenset(),))
    source = LanguageRecognizer(
        domain, MachineIR.from_relation(AlternatingRelation(domain.type, 0, frozenset(), ((formula,),)))
    )
    assert source.accepts(("a",))
    with pytest.raises(ContractError, match="existential"):
        ExistentialAcceptor(domain, source.ir)
    with pytest.raises(ContractError, match="existential"):
        NFA[str].view(source, proofs=facts(source, FiniteConfigurations))
    converted = ExistentialAcceptor(domain, to_nfa(source.ir))
    nfa = NFA[str].view(converted, proofs=facts(converted, FiniteConfigurations))
    assert nfa.accepts(("a",)) == source.accepts(("a",))


@pytest.mark.parametrize("selection", tuple(Selection))
def test_configuration_type_does_not_decide_the_acceptance_semantics(selection: Selection) -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x",), selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        source = b.finish(accept=b.boolean(True))
    recognizer = LanguageRecognizer(domain, source.ir)
    assert recognizer.accepts(())
    if selection is Selection.EXISTENTIAL:
        assert ExistentialAcceptor[str].view(recognizer).accepts(())
    else:
        with pytest.raises(ContractError, match="existential"):
            ExistentialAcceptor[str].view(recognizer)
