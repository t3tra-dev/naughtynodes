"""Graph properties compose without conflating controls, configs or accepted languages."""

from collections.abc import Hashable
from dataclasses import replace
from typing import assert_type

import pytest
from nn_demo.symbolic import Intervals, SymbolicBuilder
from nn_demo.symbolic import checkers as interval_checkers
from tests.test_counter import balanced
from tests.test_epsilon_free import graph_checks

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.analysis import install_checkers as install_encoded_checkers
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.ir import Attributes
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.graph_analysis import FiniteGraph, GraphFacts, acyclic, analyze, install_checkers
from naughtynodes.machine.analysis import FINITE_TOPOLOGY, Equivalent, equivalent
from naughtynodes.machine.labels import FINITE_SOURCE, finite_labels, install_product
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.opt import TRIM_USEFUL, finite_table, trim, trim_useful
from naughtynodes.machine.repr import FINITE_TABLE, STAGE, TRANSITIONS, FiniteRelation, MachineBody, MachineIR
from naughtynodes.machine.rewriting import MachineRewriter
from naughtynodes.models import ExistentialAcceptor, FiniteAcceptor
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Analysis,
    Checkers,
    Coaccessible,
    EpsilonFree,
    FiniteConfigurations,
    Proven,
    Refuted,
    Scope,
    Transformation,
    Unknown,
    UnknownCause,
    Verdict,
)
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.transition import Transition

GRAPH_PROPERTIES = (Acyclic, Accessible, Coaccessible)


class AcyclicAcceptor[S: Hashable](FiniteAcceptor[S], requires=(Acyclic,)):
    pass


class UsefulDAG[S: Hashable](AcyclicAcceptor[S], requires=(Accessible, Coaccessible)):
    pass


class SameAtoms[S: Hashable](FiniteAcceptor[S], requires=(Coaccessible, Acyclic, Accessible)):
    pass


def machine(
    rows: tuple[tuple[tuple[str | None, int], ...], ...],
    finals: frozenset[int],
    domain: FiniteSymbols[str] | None = None,
) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols[str](("a", "b")) if domain is None else domain) as b:
        states = tuple(b.state() for _ in rows)
        b.set_initial(states[0])
        for state in finals:
            b.set_final(states[state])
        for state, row in enumerate(rows):
            for label, target in row:
                b.transition(
                    source=states[state], input=None if label is None else b.symbol(label), target=states[target]
                )
        return b.finish()


def useful_example() -> ExistentialAcceptor[str]:
    # The only accepted word is "ab"; 3 is a reachable dead cycle and 4 is unreachable.
    return machine(((("a", 1), ("b", 3)), (("b", 2),), (), (("a", 3),), ((None, 4),)), frozenset({2}))


@pytest.mark.parametrize("encoded", (False, True))
def test_all_and_reachable_scopes_report_exact_graph_witnesses(encoded: bool) -> None:
    source = machine(((("a", 1),), (), ((None, 2),)), frozenset({1}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    subject = lower(source.ir, checkers=host.checkers) if encoded else source.ir
    snapshot = request.snapshot(subject)
    for property_ in GRAPH_PROPERTIES:
        result = host.checkers.evaluate(subject, property_, request)
        assert isinstance(result, Refuted)
        assert result.counterexample == ((2, 2) if property_ == Acyclic else 2)
        result.verify(snapshot, property_)
        reached = host.checkers.evaluate(subject, property_.within(Scope.REACHABLE), request)
        assert isinstance(reached, Proven)
        with pytest.raises(ContractError):
            reached.evidence.verify(snapshot, property_)


@pytest.mark.parametrize("label", (None, "a"))
def test_both_epsilon_and_consuming_cycles_count(label: str | None) -> None:
    source = machine(((("a", 1),), ((label, 1),)), frozenset({0}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, Accessible, request), Proven)
    for scope in Scope:
        cycle = host.checkers.evaluate(source, Acyclic.within(scope), request)
        dead = host.checkers.evaluate(source, Coaccessible.within(scope), request)
        assert isinstance(cycle, Refuted) and cycle.counterexample == (1, 1)
        assert isinstance(dead, Refuted) and dead.counterexample == 1
    if label is not None:
        assert isinstance(host.checkers.evaluate(source, EpsilonFree, request), Proven)


def test_interval_graphs_share_analysis_without_enumerating_the_alphabet() -> None:
    with SymbolicBuilder(Context()) as b:
        initial, final = b.state(), b.state()
        b.set_initial(initial)
        b.set_final(final)
        b.transition(source=initial, input=b.guard(-(1 << 60), 1 << 60), target=final)
        b.transition(source=final, input=Intervals(b.domain, ()), target=initial)
        source = b.finish()
    checks, request = interval_checkers(trusted=True), Evaluation()
    assert source.context.domain_size(source.ir.schema.input) is None
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(checks.evaluate(source, property_, request), Proven)


def test_config_graph_capability_does_not_claim_control_location_properties() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    request = Evaluation()
    snapshot = request.snapshot(source)
    labels = finite_labels(snapshot)
    assert labels is not None
    graph = labels.graph(request)
    graph = replace(graph, algebra=replace(graph.algebra, intersection=None, difference=None))
    checks = graph_checks(snapshot, graph)
    assert isinstance(checks.evaluate(source, Acyclic, request), Proven)
    for property_ in (Accessible, Coaccessible):
        assert isinstance(checks.evaluate(source, property_, request), Unknown)
    # Without emptiness, a stored label cannot be assumed to enable a transition.
    no_empty = graph_checks(snapshot, replace(graph, algebra=replace(graph.algebra, is_empty=None)))
    assert isinstance(no_empty.evaluate(source, Acyclic, Evaluation()), Unknown)
    counter = balanced()
    checks = Compiler(checkers=Checkers()).checkers
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(checks.evaluate(counter, property_, Evaluation()), Unknown)


def test_reachable_graph_coverage_cannot_be_promoted_to_all_config_evidence() -> None:
    source = machine(((("a", 1),), (), ((None, 2),)), frozenset({1}))

    def compute(_snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> GraphFacts:
        return analyze(FiniteGraph(0, ((1,), ()), frozenset({1}), Scope.REACHABLE), evaluation)

    checks = Checkers()
    install_checkers(
        checks,
        Analysis(DefinitionKey("tests.graph", "reachable"), STAGE, compute),
        supports=lambda _: True,
        trusted=True,
    )
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(checks.evaluate(source, property_, Evaluation()), Unknown)
        assert isinstance(checks.evaluate(source, property_.within(Scope.REACHABLE), Evaluation()), Proven)


@pytest.mark.parametrize("cycle", (False, True))
def test_deep_graph_analysis_is_iterative(cycle: bool) -> None:
    count = 2500
    rows = (*((i + 1,) for i in range(count - 1)), (0,) if cycle else ())
    request = Evaluation()
    facts = analyze(FiniteGraph(0, rows, frozenset({count - 1})), request)
    result = acyclic(facts, Scope.ALL_CONFIGS, request)
    assert result.verdict is (Verdict.REFUTED if cycle else Verdict.PROVEN)
    assert len(facts.reachable) == len(facts.productive) == count
    assert request.usage.operations >= count and request.usage.bytes >= count


@pytest.mark.parametrize(
    "graph",
    (
        FiniteGraph(0, ((1,),), frozenset()),
        FiniteGraph(0, ((),), frozenset({1})),
        FiniteGraph(1, ((),), frozenset()),
        FiniteGraph(0, ((True,),), frozenset()),
    ),
)
def test_graph_analysis_rejects_invalid_references_before_issuing_facts(graph: FiniteGraph) -> None:
    with pytest.raises(ContractError):
        analyze(graph, Evaluation())


@pytest.mark.parametrize("encoded", (False, True))
@pytest.mark.parametrize("budget", (ResourceBudget(max_bytes=0), ResourceBudget(max_operations=30)))
def test_failed_analysis_keeps_usage_and_never_caches_a_proof(encoded: bool, budget: ResourceBudget) -> None:
    source = machine(tuple((("a", i + 1),) for i in range(60)) + ((),), frozenset({60}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    subject = lower(source.ir, checkers=host.checkers) if encoded else source.ir
    snapshot = request.snapshot(subject)
    before = request.usage
    with request.allowance(budget):
        result = host.checkers.evaluate(subject, Acyclic, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    if budget.max_bytes == 0:
        assert request.usage == before  # The first allocation is rejected before any graph work.
    else:
        assert request.usage.operations > before.operations
    assert host.checkers.known(snapshot, Acyclic, request) is None
    assert isinstance(host.checkers.evaluate(subject, Acyclic, Evaluation()), Proven)


def test_topology_is_shared_by_the_three_checkers_and_pruning(monkeypatch: pytest.MonkeyPatch) -> None:
    source = useful_example()
    checks, request = Compiler(checkers=Checkers()).checkers, Evaluation()
    original = FiniteRelation.successors
    visited: list[int] = []

    def count(relation: FiniteRelation, state: int, evaluation: Evaluation) -> tuple[Transition, ...]:
        visited.append(state)
        return original(relation, state, evaluation)

    monkeypatch.setattr(FiniteRelation, "successors", count)
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(checks.evaluate(source, property_, request), Refuted)
    assert visited == list(range(5))
    facts = checks.analyze(FINITE_TOPOLOGY, request.snapshot(source), request)
    assert facts.reachable == frozenset({0, 1, 2, 3}) and facts.productive == frozenset({0, 1, 2})
    prepared = trim_useful(source.ir, checkers=checks)
    request.snapshot(prepared)
    # Only the transaction's source copy reads the rows again; no duplicate graph analysis.
    assert visited == list(range(5)) * 2


@pytest.mark.parametrize("native", (False, True))
def test_acyclic_product_derives_from_same_scope_without_cartesian_enumeration(native: bool) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    left = machine(tuple((("a", i + 1),) for i in range(22)) + ((),), frozenset({22}), domain)
    right = machine(tuple((("a", i + 1),) for i in range(28)) + ((),), frozenset({28}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for subject in (left, right):
        for scope in Scope:
            assert isinstance(host.checkers.evaluate(subject, Acyclic.within(scope), request), Proven)
    kernels = None
    if not native:
        kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
        install_product(kernels, FINITE_SOURCE)
    combined = product(left.ir, right.ir, kernels=kernels, checkers=host.checkers)
    with request.allowance(ResourceBudget(max_states=10)):
        for scope in Scope:
            proof = host.checkers.evaluate(combined, Acyclic.within(scope), request)
            assert isinstance(proof, Proven)
            assert proof.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)


def test_product_does_not_inherit_accessibility_or_coaccessibility() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    left = machine(((("a", 1),), ()), frozenset({1}), domain)
    right = machine(((("b", 1),), ()), frozenset({1}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for subject in (left, right):
        for property_ in (Accessible, Coaccessible):
            assert isinstance(host.checkers.evaluate(subject, property_, request), Proven)
    combined = product(left.ir, right.ir, checkers=host.checkers)
    for property_ in (Accessible, Coaccessible):
        assert isinstance(host.checkers.evaluate(combined, property_, request), Unknown)
    table = finite_table(combined, checkers=host.checkers)
    assert isinstance(host.checkers.evaluate(table, Coaccessible, request), Refuted)


def test_product_does_not_promote_reachable_acyclicity_to_all_configs() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    rows = ((("a", 1),), (), ((None, 2),))
    left, right = machine(rows, frozenset({1}), domain), machine(rows, frozenset({1}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    reached = Acyclic.within(Scope.REACHABLE)
    for subject in (left, right):
        assert isinstance(host.checkers.evaluate(subject, reached, request), Proven)
    combined = product(left.ir, right.ir, checkers=host.checkers)
    result = host.checkers.evaluate(combined, reached, request)
    assert isinstance(result, Proven)
    assert result.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)
    assert isinstance(host.checkers.evaluate(combined, Acyclic, request), Unknown)


def test_trim_and_useful_trim_preserve_language_but_have_distinct_postconditions() -> None:
    source = useful_example()
    host, request = Compiler(checkers=Checkers()), Evaluation()
    reached = trim(source.ir, checkers=host.checkers)
    useful = trim_useful(source.ir, checkers=host.checkers)
    assert not reached.reference.cached and not useful.reference.cached
    assert isinstance(equivalent(source.ir, reached), Equivalent)
    assert isinstance(equivalent(source.ir, useful), Equivalent)
    assert FINITE_TABLE.require(request.snapshot(reached)).state_count == 4
    assert FINITE_TABLE.require(request.snapshot(useful)).state_count == 3
    assert isinstance(host.checkers.evaluate(reached, Accessible, request), Proven)
    for property_ in (Acyclic, Coaccessible):
        assert isinstance(host.checkers.evaluate(reached, property_, request), Refuted)
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(host.checkers.evaluate(useful, property_, request), Proven)


def test_pruning_preserves_exact_scoped_facts_without_relying_on_an_analysis_cache() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    host, request = Compiler(checkers=Checkers(cache_size=0)), Evaluation()
    for property_ in GRAPH_PROPERTIES:
        for scope in Scope:
            assert isinstance(host.checkers.evaluate(source, property_.within(scope), request), Proven)
    for transform in (trim, trim_useful, finite_table):
        prepared = transform(source.ir, checkers=host.checkers)
        request.snapshot(prepared)
        for property_ in GRAPH_PROPERTIES:
            for scope in Scope:
                proof = Checkers().evaluate(prepared, property_.within(scope), Evaluation())
                assert isinstance(proof, Proven)


def test_empty_language_cannot_publish_a_coaccessible_initial_location() -> None:
    source = machine(((("a", 0),), ()), frozenset())
    host, request = Compiler(checkers=Checkers()), Evaluation()
    original = request.snapshot(source)
    failed = trim_useful(source.ir, checkers=host.checkers)
    with pytest.raises(PreconditionError, match="empty accepted language"):
        request.snapshot(failed)
    assert not failed.reference.cached and request.snapshot(source) is original
    reached = trim(source.ir, checkers=host.checkers)
    assert isinstance(host.checkers.evaluate(reached, Accessible, request), Proven)
    assert isinstance(host.checkers.evaluate(reached, Coaccessible, request), Refuted)
    with pytest.raises(PreconditionError):
        host.planner.satisfy(source.ir, MachineIR, (Coaccessible,), host.checkers, request)


def test_planner_prepares_useful_graph_then_csr_transports_exact_evidence() -> None:
    source = useful_example()
    host, request = Compiler(checkers=Checkers()), Evaluation()
    prepared = host.planner.satisfy(source.ir, MachineIR, GRAPH_PROPERTIES, host.checkers, request)
    assert any(
        d.code == "selected-preparation" and d.message == str(TRIM_USEFUL.definition) for d in request.diagnostics
    )
    for property_ in GRAPH_PROPERTIES:
        for scope in Scope:
            assert isinstance(host.checkers.evaluate(prepared, property_.within(scope), request), Proven)
    encoded = lower(prepared, checkers=host.checkers)
    target = request.snapshot(encoded)
    for property_ in GRAPH_PROPERTIES:
        for scope in Scope:
            claim = property_.within(scope)
            proof = host.checkers.known(target, claim, request)
            assert proof is not None and proof.evidence.premises == (request.snapshot(prepared).identity,)
            with pytest.raises(ContractError):
                proof.evidence.verify(request.snapshot(source), claim)
    fresh = Checkers()
    install_encoded_checkers(fresh)
    for property_ in GRAPH_PROPERTIES:
        result = fresh.evaluate(encoded, property_, Evaluation())
        assert isinstance(result, Proven) and not result.evidence.premises


def test_composed_models_share_ir_and_require_the_exact_atoms() -> None:
    source = machine(((("a", 1),), ()), frozenset({1}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    results = tuple(host.checkers.evaluate(source, p, request) for p in (FiniteConfigurations, *GRAPH_PROPERTIES))
    assert all(isinstance(result, Proven) for result in results)
    proofs = tuple(result.evidence for result in results if isinstance(result, Proven))
    view = UsefulDAG[str].view(source, proofs=proofs, evaluation=request)
    assert_type(view, UsefulDAG[str])
    assert view.ir is source.ir and view.accepts("a") and not view.accepts("")
    assert UsefulDAG.refines(AcyclicAcceptor) and not AcyclicAcceptor.refines(UsefulDAG)
    assert SameAtoms.refines(UsefulDAG) and UsefulDAG.refines(SameAtoms)
    with pytest.raises(ContractError, match="needs evidence"):
        UsefulDAG[str].view(source, proofs=proofs[:2])
    other = machine(((("a", 1),), ()), frozenset({1}))
    with pytest.raises(ContractError, match="this snapshot"):
        UsefulDAG[str].view(other, proofs=proofs)
    assert issubclass(UsefulDAG, SameAtoms) and issubclass(SameAtoms, UsefulDAG)


def test_language_preservation_alone_does_not_preserve_graph_properties() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    source = machine(((("a", 1),), ()), frozenset({1}), domain)
    changed = machine(((("a", 1),), (), ((None, 2),)), frozenset({1}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for property_ in GRAPH_PROPERTIES:
        assert isinstance(host.checkers.evaluate(source, property_, request), Proven)
    contract = OptimizationContract(
        DefinitionKey("tests.graph", "add-unreachable-cycle"),
        (STAGE,),
        STAGE,
        effects=frozenset({TRANSITIONS}),
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )

    def execute(_snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(changed)

    after = host.checkers.apply(Transformation(contract, execute), source.ir, request, lambda _: None, trusted=True)
    for property_ in GRAPH_PROPERTIES:
        assert host.checkers.known(after, property_, request) is None
        assert isinstance(host.checkers.evaluate(changed, property_, request), Refuted)
    assert isinstance(equivalent(source.ir, changed.ir), Equivalent)


def test_induced_subgraph_rewriter_checks_handles_before_editing_and_discards_on_budget_failure() -> None:
    source = useful_example()
    request = Evaluation()
    original = request.snapshot(source)
    with MachineRewriter(source.ir, request) as a, MachineRewriter(source.ir, request) as b:
        with pytest.raises(ConstructionError, match="foreign"):
            a.retain_locations((a.location(0), b.location(1)))
        with pytest.raises(ConstructionError, match="initial"):
            a.retain_locations((a.location(1),))
        assert FINITE_TABLE.require(request.snapshot(a.commit())).state_count == 5
    draft = MachineRewriter(source.ir, request)
    retained = tuple(draft.location(i) for i in range(3))
    before = request.usage.bytes
    with request.allowance(ResourceBudget(max_bytes=80)), pytest.raises(ResourceLimit):
        draft.retain_locations(retained)
    assert request.usage.bytes > before
    with pytest.raises(ConstructionError, match="closed"):
        draft.commit()
    assert request.snapshot(source) is original
