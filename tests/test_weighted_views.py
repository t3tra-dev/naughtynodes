import gc
from dataclasses import dataclass, replace

import pytest
from nn_demo.weighted_configs import CONFIGS, ENUMERATION, Periodic, Periods, Traversal
from tests.test_weighted_config_composition import cycle

from naughtynodes._native import WeightedOutputView
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_weighted_output import config_kernels, encode_table, lower_view
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine import MachineIR
from naughtynodes.machine.repr import STAGE
from naughtynodes.machine.weighted_output import (
    WEIGHTED_CONFIGS,
    WeightedEdge,
    WeightedTraversal,
    execution_kernels,
    materialize,
)
from naughtynodes.semantics.weights import WEIGHTED_WORDS
from naughtynodes.standard import configure
from naughtynodes.standard import weighted_transduction as execution


def test_native_view_visits_requested_configs_and_retains_immutable_factor_owners() -> None:
    domain = FiniteSymbols[str](("a",))
    source = cycle(domain, 23).compose(cycle(domain, 29))
    encoded = lower_view(source.ir)
    snapshot = Evaluation().snapshot(encoded)
    assert isinstance(snapshot.body.data, WeightedOutputView)
    view = snapshot.body.data
    assert len(view.factors) == 2 and sum(t.state_count for t in view.factors) == 52
    del source
    gc.collect()
    request = Evaluation(ResourceBudget(max_states=100))
    assert kernels().run(encoded, (), request).entries == (((), 1),)
    assert request.usage.states < 100
    assert any(d.code == "selected-kernel" and d.message.endswith("weighted-output-view") for d in request.diagnostics)
    for _ in range(2):
        failed = Evaluation(ResourceBudget(max_operations=100))
        with pytest.raises(ResourceLimit):
            kernels().run(encoded, (0,) * 100, failed)
        assert 0 < failed.usage.operations <= 100
    assert kernels().run(encoded, (), Evaluation()).entries == (((), 1),)


def test_external_configs_share_execution_composition_and_separate_finite_materialization() -> None:
    domain = FiniteSymbols[str](("a",))
    large = MachineIR.from_relation(Periods(Periodic(domain.type, 1_000_003), Periodic(domain.type, 1_000_033)))
    request = Evaluation(ResourceBudget(max_states=100))
    assert execution_kernels(CONFIGS).run(large, (), request).entries == (((), 1),)
    assert execution_kernels(CONFIGS).run(large, (0,), Evaluation()).entries == ()
    native_request = Evaluation(ResourceBudget(max_states=100))
    planner, checks = configure(meaning=WEIGHTED_WORDS)
    planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)
    runtime = execution(planner=planner, checkers=checks)
    assert runtime.plan(large).run((), evaluation=native_request).entries == (((), 1),)
    assert any(
        d.code == "selected-kernel" and d.message.endswith("weighted-config-frontier")
        for d in native_request.diagnostics
    )
    snapshot = Evaluation().snapshot(large)
    with pytest.raises(MissingImplementation):
        materialize(snapshot, Evaluation())
    with pytest.raises(ResourceLimit):
        materialize(snapshot, Evaluation(ResourceBudget(max_states=100)), capability=ENUMERATION)
    small = MachineIR.from_relation(Periods(Periodic(domain.type, 2), Periodic(domain.type, 3)))
    relation = materialize(Evaluation().snapshot(small), Evaluation(), capability=ENUMERATION)
    assert len(relation.rows) == 6
    native = encode_table(relation, Evaluation())
    for size in range(8):
        word = (0,) * size
        expected = execution_kernels(CONFIGS).run(small, word, Evaluation()).entries
        assert config_kernels(CONFIGS).run(small, word, Evaluation()).entries == expected
        actual = native.run(word)
        assert len(actual.outputs) == len(expected)
        assert bool(actual.outputs) == (size % 6 == 0)


@pytest.mark.parametrize("invalid", ["label", "target", "weight"])
def test_external_provider_results_are_checked_by_reference_and_native_boundaries(invalid: str) -> None:
    @dataclass(frozen=True, slots=True)
    class BadTraversal(Traversal):
        def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
            arc = super(BadTraversal, self).successors(config, label, evaluation)[0]
            match invalid:
                case "label":
                    arc = replace(arc, input=None)
                case "target":
                    arc = replace(arc, target=-1)
                case _:
                    arc = replace(arc, weight=-1)
            return (arc,)

    @dataclass(frozen=True, slots=True)
    class BadProvider(Periodic):
        def open(self, evaluation: Evaluation) -> WeightedTraversal:
            evaluation.observe(self.identity, bytes=64)
            return BadTraversal(self)

    domain = FiniteSymbols[str](("a",))
    source = MachineIR.from_relation(BadProvider(domain.type, 10**30))
    for dispatch in (execution_kernels(CONFIGS), config_kernels(CONFIGS)):
        request = Evaluation()
        with pytest.raises(ContractError):
            dispatch.run(source, (0,), request)
        assert request.usage.operations > 0 and request.usage.bytes > 0


def test_native_provider_aggregates_multiple_output_paths_and_retains_partial_failures() -> None:
    from naughtynodes.models import WeightedTransducer

    domain = FiniteSymbols[str](("a", "b"))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, weight=2**100)
        b.add_final(q, output=b.word(("b",)), weight=3)
        for output, weight in (((), 5), (("a",), 7), (("a",), 11)):
            b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(output), weight=weight)
        source = b.finish()
    for word in ((), (0,), (0, 0)):
        expected = execution_kernels().run(source.ir, word, Evaluation())
        assert config_kernels().run(source.ir, word, Evaluation()) == expected
    failed = Evaluation(ResourceBudget(max_operations=300))
    with pytest.raises(ResourceLimit):
        config_kernels().run(source.ir, (0,) * 100, failed)
    assert 100 < failed.usage.operations <= 300
    assert config_kernels().run(source.ir, (), Evaluation()).entries
