"""Boolean observations compare across config representations using verified finite preparations."""

from dataclasses import dataclass, replace

import pytest
from tests.test_config_bounds import bounded

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import AdaptedInput, InputCorrespondence, SemanticMapping
from naughtynodes.machine import unfold
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.machine.repr import FINITE_ACCEPTOR, STAGE, MachineBody, MachineIR
from naughtynodes.models import CounterMachine, ExistentialAcceptor, RegisterMachine
from naughtynodes.properties import Assessment, Checker, Proven, Verdict
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.standard import acceptance
from naughtynodes.transition import MachineSchema, Selection


@pytest.mark.parametrize("selection", list(Selection))
def test_acceptance_observation_allows_distinct_config_types_and_selection(selection: Selection) -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x", "y"), selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(0, 1))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("y"), "y": b.field("x")})
        source = b.finish(accept=b.equal(b.field("x"), b.integer(1)))
    table = ExistentialAcceptor(domain, unfold.unfold(source.ir))
    assert table.ir.schema != source.ir.schema and table.ir.observation == source.ir.observation
    request = Evaluation()
    assert isinstance(automata.equivalent(source, table, evaluation=request), automata.Equivalent)
    assert any(d.code == "selected-preparation" for d in request.diagnostics) == (selection is Selection.UNIQUE)


def test_counter_difference_is_bound_to_originals_and_replays_in_their_input_domain() -> None:
    source = bounded(4)
    domain = source.input_domain
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, input=b.symbol("a"))
        other = b.finish()
    result = automata.equivalent(source, other)
    assert isinstance(result, automata.Inequivalent)
    result.verify(Evaluation().snapshot(source), Evaluation().snapshot(other))
    word = result.counterexample.decode(Evaluation())
    assert word == ("a",) * 5
    assert source.accepts(word) == result.left_accepts is False
    assert other.accepts(word) == result.right_accepts is True
    with pytest.raises(ContractError):
        result.verify(
            Evaluation().snapshot(ExistentialAcceptor(domain, unfold.unfold(source.ir))), Evaluation().snapshot(other)
        )
    with pytest.raises(ContractError):
        result.verify(Evaluation().snapshot(other), Evaluation().snapshot(source))


@dataclass(frozen=True, slots=True)
class WrappedCounter:
    source: MachineIR

    @property
    def schema(self) -> MachineSchema:
        return self.source.schema


@dataclass(frozen=True, slots=True)
class WrappedIR(MachineIR):
    pass


def test_finiteness_needs_construction_and_facade_retains_registered_external_preparation() -> None:
    source = bounded(3)
    runtime = acceptance()
    inner = MachineIR.from_relation(WrappedCounter(source.ir))
    external = CounterMachine(source.input_domain, WrappedIR(inner.reference, inner.schema), runtime=runtime)
    target = ExistentialAcceptor(source.input_domain, unfold.unfold(source.ir))
    runtime.checkers.register(
        Checker(
            DefinitionKey("tests.boolean", "finite-wrapper"),
            FINITE_REACHABLE,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
            supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, WrappedCounter),
        ),
        trusted=True,
    )
    assert isinstance(runtime.checkers.evaluate(external, FINITE_REACHABLE, Evaluation()), Proven)
    assert isinstance(automata.equivalent(external, target), automata.EquivalenceUnknown)
    contract = OptimizationContract(
        DefinitionKey("tests.boolean", "unwrap-finite"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )

    def prepare(ir: MachineIR) -> MachineIR:
        def execute(request: Evaluation) -> Snapshot[MachineBody]:
            relation = request.snapshot(ir).body.relation
            assert isinstance(relation, WrappedCounter)
            return request.snapshot(unfold.unfold(relation.source, checkers=runtime.checkers))

        return MachineIR(
            Ref.deferred(Call(ir.context, contract, (ir.reference,), execute, lambda _: None)),
            acceptor_schema(ir.schema.input),
        )

    runtime.planner.register_preparation(
        contract, prepare, provides=(FINITE_ACCEPTOR,), supports=lambda s: isinstance(s, WrappedIR)
    )
    request = Evaluation()
    assert isinstance(automata.equivalent(external, target, evaluation=request), automata.Equivalent)
    assert any(d.code == "selected-preparation" and d.message == str(contract.definition) for d in request.diagnostics)


def test_infinite_and_interrupted_enumeration_remain_unknown() -> None:
    source = bounded(None)
    assert isinstance(automata.equivalent(source, source), automata.EquivalenceUnknown)
    source = bounded(100)
    other = ExistentialAcceptor(source.input_domain, unfold.unfold(source.ir))
    request = Evaluation(ResourceBudget(max_states=10))
    assert isinstance(automata.equivalent(source, other, evaluation=request), automata.EquivalenceUnknown)
    assert 0 < request.usage.states <= 10
    assert isinstance(automata.equivalent(source, other), automata.Equivalent)
    with pytest.raises(ContractError, match="context|observations"):
        automata.equivalent(source, bounded(100))


def test_nonidentity_preparation_is_excluded_before_execution() -> None:
    runtime = acceptance()
    from naughtynodes.machine.registers import RegisterRelation

    base = bounded(2)
    relation = Evaluation().snapshot(base).body.relation
    assert isinstance(relation, RegisterRelation)
    # Exercise the preparation search with a model outside the direct cursor contract.
    source = replace(
        base,
        ir=MachineIR.from_relation(replace(relation, selection=Selection.UNIQUE)),
        selection=Selection.UNIQUE,
        runtime=runtime,
    )
    target = ExistentialAcceptor(source.input_domain, unfold.unfold(source.ir))
    domain = FiniteSymbols[str](("a",), context=source.context)
    mapping = DefinitionKey("tests.boolean", "renumber")
    contract = OptimizationContract(
        DefinitionKey("tests.boolean", "different-input"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), input_map=mapping),
    )
    calls: list[str] = []

    def transform(ir: MachineIR) -> MachineIR:
        schema = acceptor_schema(domain.type)

        def execute(_e: Evaluation) -> Snapshot[MachineBody]:
            calls.append("executed")
            raise AssertionError("An incompatible preparation must be rejected before execution.")

        return MachineIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda _: None,
                    observation=schema.observation,
                    input_mapping=InputCorrespondence(
                        mapping,
                        source.input_domain.type,
                        domain.type,
                        lambda v, _e: AdaptedInput(v),
                        accepts=INDEX_WORD_INPUT,
                        produces=INDEX_WORD_INPUT,
                    ),
                )
            ),
            schema,
        )

    runtime.planner.register_preparation(
        contract, transform, provides=(FINITE_ACCEPTOR,), priority=100, supports=unfold.supports
    )
    request = Evaluation()
    assert isinstance(automata.equivalent(source, target, evaluation=request), automata.Equivalent)
    assert not calls
    assert any(d.code == "excluded-operand-preparation" for d in request.diagnostics)
