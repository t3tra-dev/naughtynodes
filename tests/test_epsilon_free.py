"""One property composes across models, graph capabilities, products and lowering."""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import assert_type

import pytest
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_epsilon import ELIMINATE
from nn_demo.counting_lowering import install as install_counting
from nn_demo.counting_lowering import lower as encode_counting
from nn_demo.symbolic import INTERVAL_LABELS, SymbolicBuilder
from tests.test_counter import balanced

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.algorithms import Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.analysis import install_checkers as install_encoded_checkers
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.encoded.operations import weight
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract, Subject
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.labels import (
    FINITE_SOURCE,
    LabelGraph,
    LabelSource,
    finite_labels,
    install_label_checkers,
    install_product,
)
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.opt import determinize, minimize, trim
from naughtynodes.machine.repr import STAGE, TRANSITIONS, MachineBody, MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor, FiniteAcceptor
from naughtynodes.properties import (
    Checkers,
    Deterministic,
    EpsilonFree,
    FiniteConfigurations,
    Proven,
    Refuted,
    Scope,
    Transformation,
    Unknown,
    UnknownCause,
)
from naughtynodes.semantics.acceptance import LANGUAGE


class EpsilonFreeNFA[S: Hashable](FiniteAcceptor[S], requires=(EpsilonFree,)):
    pass


def machine(
    domain: FiniteSymbols[str], *, epsilon: bool = False, reachable: bool = False, count: int = 3
) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        states = tuple(b.state() for _ in range(count))
        b.set_initial(states[0])
        b.set_final(states[0])
        b.transition(source=states[0], input=b.symbol("a"), target=states[0])
        b.transition(source=states[0], input=b.symbol("a"), target=states[1])
        if reachable:
            b.transition(source=states[1], input=b.symbol("a"), target=states[-1])
        if epsilon:
            b.transition(source=states[-1], input=None, target=states[-1])
        return b.finish()


@dataclass(frozen=True)
class Labels[P]:
    value: LabelGraph[P]

    def graph(self, evaluation: Evaluation) -> LabelGraph[P]:
        evaluation.consume(operations=1)
        return self.value


def graph_checks[P](snapshot: Snapshot[object], graph: LabelGraph[P]) -> Checkers:
    def resolve(candidate: Snapshot[object]) -> LabelSource[P] | None:
        return Labels(graph) if candidate is snapshot else None

    checks = Checkers(cache_size=0)
    install_label_checkers(checks, Capability(DefinitionKey("tests.epsilon", "graph"), resolve), trusted=True)
    return checks


def test_property_composes_without_requiring_determinism() -> None:
    domain = FiniteSymbols[str](("a",))
    source = machine(domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    finite = host.checkers.evaluate(source, FiniteConfigurations, request)
    epsilon = host.checkers.evaluate(source, EpsilonFree, request)
    assert isinstance(finite, Proven) and isinstance(epsilon, Proven)
    assert isinstance(host.checkers.evaluate(source, Deterministic, request), Refuted)
    view = EpsilonFreeNFA[str].view(source, proofs=(finite.evidence, epsilon.evidence), evaluation=request)
    assert_type(view, EpsilonFreeNFA[str])
    assert view.ir is source.ir and view.accepts(()) and view.accepts(("a",))
    assert EpsilonFreeNFA.refines(FiniteAcceptor) and not EpsilonFreeNFA.refines(DFA)
    with pytest.raises(ContractError, match="needs evidence"):
        DFA[str].view(view)
    with pytest.raises(ContractError, match="needs evidence"):
        EpsilonFreeNFA[str].view(source, proofs=(finite.evidence,))
    other = machine(domain)  # Same language, different snapshot.
    with pytest.raises(ContractError, match="this snapshot"):
        EpsilonFreeNFA[str].view(other, proofs=view.proofs)
    assert DFA.refines(EpsilonFreeNFA) and issubclass(DFA, EpsilonFreeNFA)


@pytest.mark.parametrize("reachable", (False, True))
@pytest.mark.parametrize("encoded", (False, True))
def test_scope_distinguishes_unreachable_epsilon_edges(reachable: bool, encoded: bool) -> None:
    source = machine(FiniteSymbols[str](("a",)), epsilon=True, reachable=reachable)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    target = lower(source.ir, checkers=host.checkers) if encoded else source.ir
    all_configs = host.checkers.evaluate(target, EpsilonFree, request)
    reached = host.checkers.evaluate(target, EpsilonFree.within(Scope.REACHABLE), request)
    assert isinstance(all_configs, Refuted) and all_configs.counterexample == (2, 2)
    all_configs.verify(request.snapshot(target), EpsilonFree)
    if reachable:
        assert isinstance(reached, Refuted) and reached.counterexample == (2, 2)
    else:
        assert isinstance(reached, Proven)
        with pytest.raises(ContractError):
            reached.evidence.verify(request.snapshot(target), EpsilonFree)


def test_finite_and_interval_graphs_need_no_partition_or_finite_alphabet() -> None:
    finite = machine(FiniteSymbols[str](("a",)))
    with SymbolicBuilder(finite.context) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(-(1 << 60), 1 << 60), target=q)
        interval = b.finish()
    assert interval.context.domain_size(interval.ir.schema.input) is None

    def verify[P](subject: Subject[object], graph: LabelGraph[P]) -> None:
        snapshot = Evaluation().snapshot(subject)
        graph = replace(graph, algebra=replace(graph.algebra, intersection=None, difference=None, is_empty=None))
        checks = graph_checks(snapshot, graph)
        for scope in Scope:
            result = checks.evaluate(subject, EpsilonFree.within(scope), Evaluation())
            assert isinstance(result, Proven)

    request = Evaluation()
    finite_snapshot = request.snapshot(finite)
    labels = finite_labels(finite_snapshot)
    assert labels is not None
    verify(finite, labels.graph(request))
    interval_snapshot = request.snapshot(interval)
    verify(interval, INTERVAL_LABELS.require(interval_snapshot).graph(request))


def test_reachable_analysis_uses_emptiness_and_does_not_visit_empty_edges() -> None:
    source = machine(FiniteSymbols[str](("a",)), epsilon=True)
    request = Evaluation()
    snapshot = request.snapshot(source)
    labels = finite_labels(snapshot)
    assert labels is not None
    graph = labels.graph(request)
    # This empty guard adds no effective transition to the stored relation.
    graph = replace(
        graph,
        rows=(graph.rows[0] + ((FinitePredicate(graph.algebra.domain, frozenset()), 2),), *graph.rows[1:]),
        algebra=replace(graph.algebra, intersection=None, difference=None),
    )
    checks = graph_checks(snapshot, graph)
    claim = EpsilonFree.within(Scope.REACHABLE)
    assert isinstance(checks.evaluate(source, EpsilonFree, request), Refuted)
    assert isinstance(checks.evaluate(source, claim, request), Proven)
    undecidable = graph_checks(snapshot, replace(graph, algebra=replace(graph.algebra, is_empty=None)))
    assert isinstance(undecidable.evaluate(source, claim, Evaluation()), Unknown)


def test_reachable_coverage_does_not_establish_all_config_property() -> None:
    source = machine(FiniteSymbols[str](("a",)))
    snapshot = Evaluation().snapshot(source)
    labels = finite_labels(snapshot)
    assert labels is not None
    graph = labels.graph(Evaluation())
    graph = replace(graph, rows=graph.rows[:2], epsilon=graph.epsilon[:2], scope=Scope.REACHABLE)
    checks = graph_checks(snapshot, graph)
    assert isinstance(checks.evaluate(source, EpsilonFree, Evaluation()), Unknown)
    assert isinstance(checks.evaluate(source, EpsilonFree.within(Scope.REACHABLE), Evaluation()), Proven)


def test_failure_accounts_for_work_and_never_issues_evidence() -> None:
    source = machine(FiniteSymbols[str](("a",)), count=100)
    snapshot = Evaluation().snapshot(source)
    labels = finite_labels(snapshot)
    assert labels is not None
    checks = graph_checks(snapshot, labels.graph(Evaluation()))
    request = Evaluation()
    request.snapshot(source)
    before = request.usage.operations
    with request.allowance(ResourceBudget(max_operations=20)):
        result = checks.evaluate(source, EpsilonFree, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations > before
    assert checks.known(snapshot, EpsilonFree, request) is None
    assert isinstance(checks.evaluate(source, EpsilonFree, Evaluation()), Proven)
    assert isinstance(Compiler().checkers.evaluate(balanced(), EpsilonFree, Evaluation()), Unknown)


@pytest.mark.parametrize("scope", tuple(Scope))
def test_native_edge_witness_does_not_construct_the_alphabet_universe(scope: Scope) -> None:
    source = machine(FiniteSymbols[str](("a", *(str(i) for i in range(10_000)))), epsilon=True, reachable=True)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    request.snapshot(source)
    with request.allowance(ResourceBudget(max_operations=100, max_bytes=2_000)):
        result = host.checkers.evaluate(source, EpsilonFree.within(scope), request)
    assert isinstance(result, Refuted) and result.counterexample == (2, 2)


@pytest.mark.parametrize("native", (False, True))
def test_product_derives_same_scope_without_enumerating_cartesian_states(native: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    left, right = machine(domain, count=23), machine(domain, count=29)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for source in (left, right):
        for scope in Scope:
            assert isinstance(host.checkers.evaluate(source, EpsilonFree.within(scope), request), Proven)
    kernels = None
    if not native:
        kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
        install_product(kernels, FINITE_SOURCE)
    combined = product(left.ir, right.ir, kernels=kernels, checkers=host.checkers)
    with request.allowance(ResourceBudget(max_states=10)):
        for scope in Scope:
            proof = host.checkers.evaluate(combined, EpsilonFree.within(scope), request)
            assert isinstance(proof, Proven)
            assert proof.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)


def test_csr_lowering_transports_evidence_and_an_independent_checker_reinspects_the_layout() -> None:
    source = machine(FiniteSymbols[str](("a",)))
    host, request = Compiler(checkers=Checkers(cache_size=0)), Evaluation()
    for scope in Scope:
        assert isinstance(host.checkers.evaluate(source, EpsilonFree.within(scope), request), Proven)
    encoded = lower(source.ir, checkers=host.checkers)
    target = request.snapshot(encoded)
    for scope in Scope:
        claim = EpsilonFree.within(scope)
        proof = host.checkers.known(target, claim, request)
        assert proof is not None and proof.evidence.premises == (request.snapshot(source).identity,)
        with pytest.raises(ContractError):
            proof.evidence.verify(request.snapshot(source), claim)
    checks = Checkers()
    install_encoded_checkers(checks)
    direct = checks.evaluate(encoded, EpsilonFree, Evaluation())
    assert isinstance(direct, Proven) and not direct.evidence.premises


def test_reachable_product_evidence_is_not_promoted_to_all_configs() -> None:
    domain = FiniteSymbols[str](("a",))
    left, right = machine(domain, epsilon=True), machine(domain, epsilon=True)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    claim = EpsilonFree.within(Scope.REACHABLE)
    for source in (left, right):
        assert isinstance(host.checkers.evaluate(source, claim, request), Proven)
    combined = product(left.ir, right.ir, checkers=host.checkers)
    proof = host.checkers.evaluate(combined, claim, request)
    assert isinstance(proof, Proven)
    assert proof.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)
    assert isinstance(host.checkers.evaluate(combined, EpsilonFree, request), Unknown)


def test_boolean_preparation_establishes_epsilon_freedom_after_execution() -> None:
    source = machine(FiniteSymbols[str](("a",)), epsilon=True, reachable=True)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, EpsilonFree, request), Refuted)
    prepared = host.planner.satisfy(source.ir, MachineIR, (EpsilonFree,), host.checkers, request)
    proof = host.checkers.evaluate(prepared, EpsilonFree, request)
    assert isinstance(proof, Proven)
    proof.evidence.verify(request.snapshot(prepared), EpsilonFree)
    assert prepared is not source.ir


def test_known_boolean_determinism_derives_epsilon_freedom_on_the_exact_snapshot() -> None:
    source = machine(FiniteSymbols[str](("a",)))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    deterministic = determinize(source.ir, checkers=host.checkers)
    assert isinstance(host.checkers.evaluate(deterministic, Deterministic, request), Proven)
    proof = host.checkers.evaluate(deterministic, EpsilonFree, request)
    assert isinstance(proof, Proven) and proof.evidence.premises == (request.snapshot(deterministic).identity,)
    with pytest.raises(ContractError):
        proof.evidence.verify(request.snapshot(source), EpsilonFree)


def test_standard_boolean_transforms_explicitly_preserve_input_evidence() -> None:
    source = machine(FiniteSymbols[str](("a",)))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, EpsilonFree, request), Proven)
    for optimized in (
        determinize(source.ir, checkers=host.checkers),
        minimize(source.ir, checkers=host.checkers, planner=host.planner),
        trim(source.ir, checkers=host.checkers),
    ):
        request.snapshot(optimized)
        # Completed trusted preservation is independent of this analysis registry.
        assert isinstance(Checkers().evaluate(optimized, EpsilonFree, Evaluation()), Proven)


def test_language_preservation_does_not_preserve_epsilon_freedom() -> None:
    domain = FiniteSymbols[str](("a",))
    source, changed = machine(domain), machine(domain, epsilon=True)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, EpsilonFree, request), Proven)
    contract = OptimizationContract(
        DefinitionKey("tests.epsilon", "add-unreachable-epsilon"),
        (STAGE,),
        STAGE,
        effects=frozenset({TRANSITIONS}),
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )

    def execute(_snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(changed)

    after = host.checkers.apply(Transformation(contract, execute), source.ir, request, lambda _: None, trusted=True)
    assert host.checkers.known(after, EpsilonFree, request) is None
    result = host.checkers.evaluate(changed, EpsilonFree, request)
    assert isinstance(result, Refuted)
    assert all(source.accepts(("a",) * n) == changed.accepts(("a",) * n) for n in range(5))


def test_weighted_lowering_selects_epsilon_repair_and_skips_it_when_unneeded() -> None:
    domain = FiniteSymbols[str](("a",))
    host = Compiler(checkers=Checkers())
    install_counting(host)
    for epsilon in (False, True):
        relation = CountingRelation(
            domain.type,
            0,
            (1, 3),
            ((WeightedArc(None if epsilon else 0, 1, 2),), ()),
        )
        source = MachineIR.from_relation(relation)
        request = Evaluation()
        encoded = host.lower(source, to=EncodedIR, evaluation=request)
        assert not encoded.reference.cached
        for word in ((), (0,), (0, 0)):
            assert weight(encoded, word, evaluation=request) == relation.weight(word, Evaluation())
        repaired = any(
            d.code == "selected-preparation" and d.message == str(ELIMINATE.definition) for d in request.diagnostics
        )
        assert repaired is epsilon
        assert isinstance(host.checkers.evaluate(encoded, EpsilonFree, request), Proven)
        if epsilon:
            direct = encode_counting(source, checkers=host.checkers)
            with pytest.raises(PreconditionError):
                Evaluation().snapshot(direct)
            assert not direct.reference.cached
