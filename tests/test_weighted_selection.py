import pytest
from nn_demo.weighted_configs import CONFIGS, ENUMERATION, Periodic
from tests.test_weighted_config_composition import cycle
from tests.test_weighted_output import word_weights

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_weighted_output import lower
from naughtynodes.execution import Execution
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.cost import Workload
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.machine import MachineIR
from naughtynodes.machine.repr import STAGE
from naughtynodes.machine.weighted_output import WEIGHTED_CONFIGS, WEIGHTED_ENUMERATION
from naughtynodes.models import WeightedTransducer
from naughtynodes.semantics.weights import WEIGHTED_WORDS, WeightedOutputs
from naughtynodes.standard import configure
from naughtynodes.standard import weighted_transduction as execution


def test_external_providers_flow_through_facade_and_composition() -> None:
    domain = FiniteSymbols[str](("a",))
    runtimes: dict[bool, Execution[tuple[int, ...], WeightedOutputs]] = {}
    for enumerable in (False, True):
        planner, checks = configure(meaning=WEIGHTED_WORDS)
        planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)
        if enumerable:
            planner.providers.register(STAGE, WEIGHTED_ENUMERATION, ENUMERATION)
        runtimes[enumerable] = execution(planner=planner, checkers=checks)

    def periodic(period: int, *, enumerable: bool = False) -> WeightedTransducer[str, str]:
        return WeightedTransducer(
            domain,
            domain,
            MachineIR.from_relation(Periodic(domain.type, period)),
            runtime=runtimes[enumerable],
        )

    first, second = periodic(2), periodic(3)
    assert first.ir.schema.config.definition.namespace == "nn_demo.weighted"
    assert first.transduce(("a",) * 2) == word_weights(domain, {("a", "a"): 1})
    combined = first.compose(second)
    assert combined.ir.schema.config.parameters == (first.ir.schema.config, second.ir.schema.config)
    assert not combined.ir.reference.cached
    for size in range(10):
        assert combined.transduce(("a",) * size) == word_weights(domain, {("a",) * size: 1} if size % 6 == 0 else {})
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(lower(combined.ir))
    finite = periodic(2, enumerable=True).compose(periodic(3, enumerable=True))
    table = lower(finite.ir)
    assert table.schema.observation == finite.ir.schema.observation
    assert table.schema.config != finite.ir.schema.config
    assert Evaluation().snapshot(table).body.data is not None
    large = periodic(1_000_003).compose(periodic(1_000_033))
    assert large.transduce((), budget=ResourceBudget(max_states=100)) == word_weights(domain, {(): 1})
    large_finite = periodic(1_000_003, enumerable=True).compose(periodic(1_000_033, enumerable=True))
    assert large_finite.transduce((), budget=ResourceBudget(max_states=100)) == word_weights(domain, {(): 1})
    # Registrations survive repeated normal composition and mixed built-in factors.
    mixed = first.compose(cycle(domain, 1)).compose(second)
    assert mixed.transduce(("a",) * 6) == word_weights(domain, {("a",) * 6: 1})
    deep = periodic(1)
    for _ in range(400):
        deep = deep.compose(periodic(1))
    assert deep.transduce(()) == word_weights(domain, {(): 1})


def test_provider_cannot_replace_the_source_configuration_contract() -> None:
    from naughtynodes.encoded.lowering.from_weighted_output import config_kernels
    from naughtynodes.foundation import DefinitionKey, Snapshot
    from naughtynodes.foundation.capabilities import Capability
    from naughtynodes.foundation.diagnostics import ContractError
    from naughtynodes.machine.weighted_output import (
        TableConfigs,
        WeightedConfigSource,
        WeightedOutputRelation,
        compose,
        composition_kernels,
        execution_kernels,
    )

    domain = FiniteSymbols[str](("a",))
    source = MachineIR.from_relation(Periodic(domain.type, 1))
    finite = Evaluation().snapshot(cycle(domain, 1)).body.relation
    assert isinstance(finite, WeightedOutputRelation)

    def mismatched(_snapshot: Snapshot[object]) -> WeightedConfigSource:
        return TableConfigs(finite)

    capability = Capability(DefinitionKey("tests", "wrong-weighted-config"), mismatched)
    for kernels in (execution_kernels(capability), config_kernels(capability)):
        with pytest.raises(ContractError, match="snapshot observation"):
            kernels.run(source, (), Evaluation())
    with pytest.raises(ContractError, match="source schema"):
        Evaluation().snapshot(compose(source, source, kernels=composition_kernels(capability)))


def selected(evaluation: Evaluation) -> str:
    return next(
        d.message for d in evaluation.diagnostics if d.code == "selected-execution" and "weighted-" in d.message
    )


def test_workload_and_cached_placement_choose_provider_view_or_materialization() -> None:
    domain = FiniteSymbols[str](("a",))
    source = cycle(domain, 3).compose(cycle(domain, 5))
    runtime = execution()
    query = runtime.plan(source.ir)
    single = Evaluation()
    assert query.run((), single).entries == (((), 1),)
    assert selected(single).endswith("weighted-config-output")
    medium = Evaluation()
    assert query.run((0,) * 15, medium).entries == (((0,) * 15, 1),)
    assert selected(medium).endswith("weighted-word-view")
    repeated = Evaluation()
    reusable = runtime.plan(source.ir, workload=Workload(queries=10_000))
    assert reusable.run((0,) * 15, repeated).entries == (((0,) * 15, 1),)
    assert selected(repeated).endswith("weighted-word-table")
    warm = Evaluation()
    assert reusable.run((), warm).entries == (((), 1),)
    assert selected(warm).endswith("weighted-word-table")
    assert warm.usage.operations < repeated.usage.operations
    assert any(d.code == "estimated-execution" and ("queries", "10000") in d.details for d in repeated.diagnostics)


def test_composition_retains_the_actual_enumeration_providers() -> None:
    from dataclasses import dataclass

    from nn_demo.weighted_configs import Traversal

    from naughtynodes.foundation import DefinitionKey, Snapshot
    from naughtynodes.foundation.capabilities import Capability
    from naughtynodes.machine.repr import MachineBody
    from naughtynodes.machine.weighted_output import WeightedConfigSource, WeightedEdge, WeightedTraversal, materialize

    @dataclass(frozen=True, slots=True)
    class ExpensiveTraversal(Traversal):
        def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
            evaluation.consume(operations=1000)
            return Traversal.successors(self, config, label, evaluation)

    @dataclass(frozen=True, slots=True)
    class Expensive(Periodic):
        def open(self, evaluation: Evaluation) -> WeightedTraversal:
            evaluation.observe(self.identity, bytes=64)
            return ExpensiveTraversal(self)

    def enumerate_(snapshot: Snapshot[object]) -> WeightedConfigSource | None:
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Expensive):
            relation = snapshot.body.relation
            return Periodic(relation.domain, relation.period)
        return None

    domain = FiniteSymbols[str](("a",))
    enumeration = Capability(DefinitionKey("tests", "cheap-enumeration"), enumerate_)
    planner, checks = configure(meaning=WEIGHTED_WORDS)
    planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)
    planner.providers.register(STAGE, WEIGHTED_ENUMERATION, enumeration)
    runtime = execution(planner=planner, checkers=checks)
    first, second = (
        WeightedTransducer(domain, domain, MachineIR.from_relation(Expensive(domain.type, size)), runtime=runtime)
        for size in (2, 3)
    )
    source = first.compose(second).compose(first)
    request = Evaluation(ResourceBudget(max_operations=1500))
    relation = materialize(request.snapshot(source), request)
    assert len(relation.rows) == 6
    assert request.usage.operations < 1500
    assert Evaluation().snapshot(lower(source.ir)).body.data is not None


def test_cartesian_upper_bound_does_not_exclude_a_small_reachable_table() -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.state()  # Unreachable control; contributes to the old Cartesian size bound.
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",)))
        leaf = b.finish()
    combined = leaf
    for _ in range(19):
        combined = combined.compose(leaf)
    request = Evaluation(ResourceBudget(max_states=200))
    query = execution().plan(combined.ir, workload=Workload(queries=10000))
    assert query.run((), request).entries == (((), 1),)
    assert selected(request).endswith("weighted-word-table")
    assert request.usage.states <= 200
    assert any(d.code == "cost-reachability" and ("complete", "True") in d.details for d in request.diagnostics)
    assert not any(d.code == "excluded-execution" for d in request.diagnostics)
