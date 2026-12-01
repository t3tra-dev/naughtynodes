"""Alphabet finiteness, finite-input termination and sequential realizability are distinct atoms."""

from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import assert_type

import pytest
from nn_demo.symbolic import SymbolicBuilder
from nn_demo.symbolic import checkers as symbolic_checks
from tests.test_graph_properties import machine
from tests.test_output_properties import branching
from tests.test_stack_machine import brackets
from tests.test_word_configs import RepeatWords, finite_identity, repeat_provider, word_runtime

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.graph_analysis import FiniteGraph, analyze, terminating
from naughtynodes.machine.operations import product
from naughtynodes.machine.output_analysis import OutputSource
from naughtynodes.machine.output_analysis import install as install_output
from naughtynodes.machine.repr import STAGE, TRANSITIONS, MachineBody, MachineIR
from naughtynodes.machine.words import compose as compose_steps
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer, RegisterMachine, WeightedTransducer
from naughtynodes.properties import (
    Acyclic,
    Assessment,
    Checker,
    Checkers,
    FiniteAlphabet,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Proven,
    Refuted,
    Scope,
    Sequential,
    Terminating,
    Transformation,
    Unambiguous,
    Unknown,
    UnknownCause,
    Verdict,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import subsequential_schema
from naughtynodes.standard import transduction
from naughtynodes.transition import MachineSchema
from naughtynodes.word_analysis import OutputArc, OutputGraph, sequential


class FiniteInput[S: Hashable](ExistentialAcceptor[S], requires=(FiniteAlphabet,)):
    pass


class Halting[S: Hashable](ExistentialAcceptor[S], requires=(Terminating,)):
    pass


class FunctionalWords[I: Hashable, O: Hashable](FunctionalWordTransducer[I, O], requires=(Functional,)):
    pass


class SequentialWords[I: Hashable, O: Hashable](FunctionalWords[I, O], requires=(Sequential,)):
    pass


class FunctionalWeights[I: Hashable, O: Hashable](WeightedTransducer[I, O], requires=(Functional,)):
    pass


class UniqueWeights[I: Hashable, O: Hashable](FunctionalWeights[I, O], requires=(Unambiguous,)):
    pass


def integer_machine(domain: IntegerSymbols) -> RegisterMachine[int]:
    with RegisterMachine.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"n": b.field("n")})
        return b.finish(accept=b.boolean(True))


@pytest.mark.parametrize("size", (0, 1, 100))
def test_finite_alphabet_uses_the_whole_domain_without_semantic_enumeration(size: int) -> None:
    context = Context()
    domain = context.domain_type(size, str)

    @dataclass(frozen=True)
    class Opaque:
        schema: MachineSchema

    source = MachineIR.from_relation(Opaque(acceptor_schema(domain)))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert context.domain_values(domain) is None
    assert isinstance(host.checkers.evaluate(source, FiniteAlphabet, request), Proven)
    assert isinstance(host.checkers.evaluate(source, FiniteConfigurations, request), Unknown)
    assert isinstance(host.checkers.evaluate(source, Terminating, request), Unknown)


@pytest.mark.parametrize("bounds,finite", (((0, 1 << 100), True), ((0, None), False), ((None, None), False)))
def test_nominal_integer_domains_decide_finiteness_without_enumerating(
    bounds: tuple[int | None, int | None], finite: bool
) -> None:
    domain = IntegerSymbols(minimum=bounds[0], maximum=bounds[1])
    source = integer_machine(domain)
    assert domain.context.domain_size(domain.type) is None
    result = Compiler(checkers=Checkers()).checkers.evaluate(source, FiniteAlphabet, Evaluation())
    assert isinstance(result, Proven if finite else Refuted)


def test_opaque_alphabet_is_unknown_and_int64_owner_can_supply_a_checker() -> None:
    context = Context()

    @dataclass(frozen=True)
    class Opaque:
        schema: MachineSchema

    domain = context.intern_type(DefinitionKey("tests.alphabet", "opaque-int"), int)
    opaque = MachineIR.from_relation(Opaque(acceptor_schema(domain)))
    checks = Compiler(checkers=Checkers()).checkers
    assert isinstance(checks.evaluate(opaque, FiniteAlphabet, Evaluation()), Unknown)
    with SymbolicBuilder(context) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.guard(-2, 2), target=q)
        symbolic = b.finish()
    assert isinstance(checks.evaluate(symbolic, FiniteAlphabet, Evaluation()), Unknown)
    symbolic_checks(registry=checks, trusted=True)
    proof = checks.evaluate(symbolic, FiniteAlphabet, Evaluation())
    assert isinstance(proof, Proven)
    assert symbolic.context.domain_size(symbolic.ir.schema.input) is None


def test_finite_alphabet_model_view_does_not_require_finite_configurations() -> None:
    source = brackets()
    host, request = Compiler(checkers=Checkers()), Evaluation()
    proof = host.checkers.evaluate(source, FiniteAlphabet, request)
    assert isinstance(proof, Proven)
    view = FiniteInput[str].view(source, proofs=(proof.evidence,), evaluation=request)
    assert_type(view, FiniteInput[str])
    assert view.ir is source.ir and view.accepts("(())")
    assert isinstance(host.checkers.evaluate(view, FiniteConfigurations, request), Unknown)


@pytest.mark.parametrize("encoded", (False, True))
def test_consuming_cycles_terminate_but_epsilon_cycles_do_not(encoded: bool) -> None:
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for label, expected in (("a", Proven), (None, Refuted)):
        source = machine((((label, 0),),), frozenset({0}))
        target = lower(source.ir, checkers=host.checkers) if encoded else source.ir
        result = host.checkers.evaluate(target, Terminating, request)
        assert isinstance(result, expected)
        assert isinstance(host.checkers.evaluate(target, Acyclic, request), Refuted)
        # The finite Boolean interpreter terminates even when the relation admits infinite runs.
        assert source.accepts(())
        if isinstance(result, Refuted):
            assert result.counterexample == (0, 0)


@pytest.mark.parametrize("reachable", (False, True))
def test_termination_scope_uses_consuming_reachability_to_find_silent_cycles(reachable: bool) -> None:
    rows = ((("a", 1),), (), ((None, 2),))
    if reachable:
        rows = ((("a", 1),), (("a", 2),), ((None, 2),))
    source = machine(rows, frozenset({1}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, Terminating, request), Refuted)
    scoped = Terminating.within(Scope.REACHABLE)
    result = host.checkers.evaluate(source, scoped, request)
    assert isinstance(result, Refuted if reachable else Proven)
    if isinstance(result, Proven):
        with pytest.raises(ContractError):
            result.evidence.verify(request.snapshot(source), Terminating)


def test_finite_epsilon_chains_terminate_and_missing_consumption_is_unknown() -> None:
    count = 2000
    rows = tuple((i + 1,) for i in range(count - 1)) + ((),)
    graph = FiniteGraph(0, rows, frozenset(), epsilon=rows)
    request = Evaluation()
    assert terminating(analyze(graph, request), Scope.ALL_CONFIGS, request).verdict is Verdict.PROVEN
    missing = analyze(replace(graph, epsilon=None), Evaluation())
    assert terminating(missing, Scope.ALL_CONFIGS, Evaluation()).verdict is Verdict.UNKNOWN
    with pytest.raises(ContractError, match="epsilon edge"):
        analyze(FiniteGraph(0, ((),), frozenset(), epsilon=((0,),)), Evaluation())


def test_real_time_unbounded_stack_terminates_without_a_finite_config_claim() -> None:
    source = brackets()
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for scope in Scope:
        assert isinstance(host.checkers.evaluate(source, Terminating.within(scope), request), Proven)
        assert isinstance(host.checkers.evaluate(source, FiniteConfigurations.within(scope), request), Unknown)
    result = host.checkers.evaluate(source, Terminating, request)
    assert isinstance(result, Proven)
    view = Halting[str].view(source, proofs=(result.evidence,), evaluation=request)
    assert view.ir is source.ir and view.accepts("(" * 100 + ")" * 100)


def test_termination_can_be_prepared_but_language_preservation_does_not_transfer_it() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    source = machine(((("a", 0),),), frozenset({0}), domain)
    changed = machine(((("a", 0), (None, 0)),), frozenset({0}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    assert isinstance(host.checkers.evaluate(source, Terminating, request), Proven)
    contract = OptimizationContract(
        DefinitionKey("tests.termination", "silent-loop"),
        (STAGE,),
        STAGE,
        effects=frozenset({TRANSITIONS}),
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )

    def execute(_s: Snapshot[MachineBody], e: Evaluation) -> Snapshot[MachineBody]:
        return e.snapshot(changed)

    after = host.checkers.apply(Transformation(contract, execute), source.ir, request, lambda _: None, trusted=True)
    assert host.checkers.known(after, Terminating, request) is None
    assert isinstance(host.checkers.evaluate(changed, Terminating, request), Refuted)
    repaired = host.planner.satisfy(changed.ir, MachineIR, (Terminating,), host.checkers, request)
    assert isinstance(host.checkers.evaluate(repaired, Terminating, request), Proven)
    encoded = lower(repaired, checkers=host.checkers)
    target = request.snapshot(encoded)
    proof = host.checkers.known(target, Terminating, request)
    assert proof is not None and proof.evidence.premises == (request.snapshot(repaired).identity,)


def test_partial_graph_analysis_does_not_issue_a_termination_proof() -> None:
    source = machine(tuple((("a", i + 1),) for i in range(100)) + ((),), frozenset({100}))
    host, request = Compiler(checkers=Checkers()), Evaluation()
    snapshot = request.snapshot(source)
    before = request.usage
    with request.allowance(ResourceBudget(max_operations=40)):
        result = host.checkers.evaluate(source, Terminating, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations > before.operations
    assert host.checkers.known(snapshot, Terminating, request) is None
    assert isinstance(host.checkers.evaluate(source, Terminating, Evaluation()), Proven)


def test_product_derives_termination_without_materializing_its_config_space() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    left = machine(tuple((("a", state),) for state in range(23)), frozenset({0}), domain)
    right = machine(tuple((("a", state),) for state in range(29)), frozenset({0}), domain)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    for source in (left, right):
        for scope in Scope:
            assert isinstance(host.checkers.evaluate(source, Terminating.within(scope), request), Proven)
    combined = product(left.ir, right.ir, checkers=host.checkers)
    with request.allowance(ResourceBudget(max_states=10)):
        for scope in Scope:
            result = host.checkers.evaluate(combined, Terminating.within(scope), request)
            assert isinstance(result, Proven)
            assert result.evidence.premises == (request.snapshot(left).identity, request.snapshot(right).identity)


def test_sequential_views_compose_lower_and_reload_with_the_same_observation() -> None:
    host, request = Compiler(checkers=Checkers(cache_size=0)), Evaluation()
    runtime = host.runtime(transduction)
    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain, runtime=runtime) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("b",)))
        b.transition(source=q, input=b.symbol("a"), output=b.word(("a",)), target=q)
        source = b.finish()
    functional = host.checkers.evaluate(source, Functional, request)
    proof = host.checkers.evaluate(source, Sequential, request)
    assert isinstance(functional, Proven) and isinstance(proof, Proven)
    view = SequentialWords[str, str].view(source, proofs=(functional.evidence, proof.evidence), evaluation=request)
    assert_type(view, SequentialWords[str, str])
    assert view.ir is source.ir and SequentialWords.refines(FunctionalWords)
    with pytest.raises(ContractError, match="needs evidence"):
        SequentialWords[str, str].view(source, proofs=(proof.evidence,))
    with pytest.raises(ContractError, match="first"):
        SequentialWords.builder(input_domain=domain, output_domain=domain)
    other = finite_identity(domain)
    with pytest.raises(ContractError, match="this snapshot"):
        SequentialWords[str, str].view(other, proofs=view.proofs)
    # Compose with the exact same runtime so proofs and extension grants reach the deferred plan.
    following = FunctionalWordTransducer(domain, domain, other.ir, runtime=runtime)
    composed = automata.compose(view, following)
    assert not composed.ir.reference.cached
    result = host.checkers.evaluate(composed, Sequential, request)
    assert isinstance(result, Proven)
    assert composed.transduce((), evaluation=request) == ("b",)
    assert composed.transduce(("a",), evaluation=request) == ("a", "b")
    assert composed.transduce(("b",), evaluation=request) is None
    assert isinstance(automata.equivalent(view, source, evaluation=request), automata.Equivalent)
    assert isinstance(
        automata.equivalent(view, source, budget=ResourceBudget(max_bytes=0)), automata.EquivalenceUnknown
    )
    steps = compose_steps(view.ir, following.ir, checkers=host.checkers)
    result = host.checkers.evaluate(steps, Sequential, request)
    assert isinstance(result, Proven) and len(result.evidence.premises) == 2
    for target in (
        lower(source.ir, checkers=host.checkers),
        host.lower(composed, to=EncodedIR, evaluation=request),
        host.lower(steps, to=EncodedIR, evaluation=request),
    ):
        for subject in (target, loads(dumps(target))):
            checks = Compiler(checkers=Checkers()).checkers
            assert isinstance(checks.evaluate(subject, Sequential, Evaluation()), Proven)
            assert isinstance(checks.evaluate(subject, Terminating, Evaluation()), Proven)
    assert issubclass(SequentialWords, FunctionalWords)
    assert not FunctionalWordTransducer.refines(ExistentialAcceptor) and not WeightedTransducer.refines(
        FunctionalWordTransducer
    )


def test_opaque_word_provider_and_finite_control_do_not_imply_sequentiality() -> None:
    domain = IntegerSymbols()
    source = FunctionalWordTransducer(
        domain,
        domain,
        MachineIR.from_relation(RepeatWords(domain, 2)),
        runtime=word_runtime(Capability(DefinitionKey("tests.properties", "repeat"), repeat_provider)),
    )
    assert source.transduce((5,)) == (5, 5)
    checks = Compiler(checkers=Checkers()).checkers
    checks.register(
        Checker(
            DefinitionKey("tests.properties", "control"),
            FiniteControl,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    assert isinstance(checks.evaluate(source, FiniteControl, Evaluation()), Proven)
    assert isinstance(checks.evaluate(source, Sequential, Evaluation()), Unknown)
    assert isinstance(checks.evaluate(source, Terminating, Evaluation()), Unknown)


@dataclass(frozen=True)
class WordRelation:
    schema: MachineSchema
    graph: OutputGraph

    def read(self, evaluation: Evaluation) -> OutputGraph:
        evaluation.consume(operations=1)
        return self.graph


def word_relation(*, conflicts: bool = False) -> tuple[MachineIR, Checkers]:
    domain = FiniteSymbols[str](("a", "b"))
    graph = OutputGraph(
        domain.type,
        domain.type,
        0,
        ((OutputArc(0, (0,), 1), OutputArc(0, (1,) if conflicts else (0,), 1)), ()),
        ((), ((), ())),
    )
    # Several runs may realize one partial function; its schema does not assert determinism.
    schema = replace(subsequential_schema(domain.type, domain.type), selection=DefinitionKey("tests", "choice"))
    source = MachineIR.from_relation(WordRelation(schema, graph))

    def resolve(snapshot: Snapshot[object]) -> OutputSource | None:
        return (
            snapshot.body.relation
            if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, WordRelation)
            else None
        )

    checks = Compiler(checkers=Checkers()).checkers
    install_output(checks, Capability(DefinitionKey("tests.properties", "words"), resolve), trusted=True)
    return source, checks


def test_sequential_realization_does_not_assert_current_path_unambiguity() -> None:
    source, checks = word_relation()
    request = Evaluation()
    assert isinstance(checks.evaluate(source, Sequential, request), Proven)
    assert isinstance(checks.evaluate(source, Functional, request), Proven)
    assert isinstance(checks.evaluate(source, Unambiguous, request), Refuted)
    conflicting, other = word_relation(conflicts=True)
    assert isinstance(other.evaluate(conflicting, Functional, Evaluation()), Refuted)
    assert isinstance(other.evaluate(conflicting, Sequential, Evaluation()), Unknown)


def test_sequential_construction_uses_observed_outputs_and_does_not_publish_partial_proofs() -> None:
    source, checks = word_relation()
    request = Evaluation()
    snapshot = request.snapshot(source)
    before = request.usage
    with request.allowance(ResourceBudget(max_operations=10)):
        limited = checks.evaluate(source, Sequential, request)
    assert isinstance(limited, Unknown) and limited.cause is UnknownCause.RESOURCE_LIMIT
    assert request.usage.operations > before.operations
    assert checks.known(snapshot, Sequential, request) is None
    assert isinstance(checks.evaluate(source, Sequential, Evaluation()), Proven)
    relation = snapshot.body.relation
    assert isinstance(relation, WordRelation)
    observation = source.observation
    assert observation is not None
    # A finite emitted-word graph does not describe a separately observed output domain.
    other_domain = FiniteSymbols[str](("different",), context=source.context)
    from naughtynodes.algebra.output_monoids import word_type

    mapped = replace(relation.schema, observation=replace(observation, result=word_type(other_domain.type)))
    other = MachineIR.from_relation(WordRelation(mapped, relation.graph))
    assert isinstance(checks.evaluate(other, Sequential, Evaluation()), Unknown)


def test_failing_sequential_construction_does_not_refute_an_equivalent_realization() -> None:
    domain = FiniteSymbols[str](("a",))
    # Different states can be equivalent; this small construction deliberately does not minimize.
    graph = OutputGraph(
        domain.type, domain.type, 0, ((OutputArc(0, (), 1), OutputArc(0, (), 2)), (), ()), ((), ((),), ((),))
    )
    assert sequential(graph, Evaluation()).verdict is Verdict.UNKNOWN
    request = Evaluation(ResourceBudget(max_bytes=0))
    with pytest.raises(ResourceLimit):
        sequential(graph, request)


def test_functional_weighted_views_preserve_weights_and_do_not_invent_unique_paths() -> None:
    source = branching(different=False)
    host, request = Compiler(checkers=Checkers()), Evaluation()
    result = host.checkers.evaluate(source, Functional, request)
    assert isinstance(result, Proven)
    view = FunctionalWeights[str, str].view(source, proofs=(result.evidence,), evaluation=request)
    assert_type(view, FunctionalWeights[str, str])
    assert view.ir is source.ir and view.transduce(("a",)) == source.transduce(("a",))
    assert isinstance(host.checkers.evaluate(view, Unambiguous, request), Refuted)
    assert isinstance(host.checkers.evaluate(view, Sequential, request), Unknown)  # No weight-erasing observation.
    with pytest.raises(ContractError, match="needs evidence"):
        UniqueWeights[str, str].view(view)
    assert not FunctionalWeights.refines(FunctionalWords)
    assert not issubclass(FunctionalWords, FunctionalWeights)
