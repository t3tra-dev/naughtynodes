"""An external natural-weight model uses its own adapter and the native encoded kernel."""

from dataclasses import replace
from itertools import product
from random import Random
from typing import cast

import pytest
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_lowering import CONTRACT, install
from nn_demo.counting_lowering import lower as encode_counting

from naughtynodes._native import Integer, NaturalTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_machine import lower as finite_lower
from naughtynodes.encoded.lowering.from_registers import lower as register_lower
from naughtynodes.encoded.operations import accepts, weight, weight_kernels
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.encoded.weighted import STORAGE
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.semantics import compare_observations
from naughtynodes.machine.repr import MachineIR
from naughtynodes.semantics.weights import NATURAL_RESULT, natural_weight_schema


def parallel() -> CountingRelation:
    domain = FiniteSymbols[str](("a", "b"))
    return CountingRelation(
        domain.type,
        0,
        (7, 3),
        ((WeightedArc(0, 1, 2), WeightedArc(0, 1, 2)), (WeightedArc(1, 1, 5),)),
    )


def test_external_weight_lowering_registration_and_multiplicity() -> None:
    relation = parallel()
    source = MachineIR.from_relation(relation)
    pipeline = Compiler()
    with pytest.raises(MissingImplementation):
        pipeline.lower(source, to=EncodedIR)
    install(pipeline)
    encoded = pipeline.lower(source, to=EncodedIR)
    assert not encoded.reference.cached
    assert weight(encoded, ()) == 7
    assert weight(encoded, (0,)) == 12
    assert weight(encoded, (0, 1, 1)) == 300
    assert weight(encoded, (1,)) == 0
    for adapter in (finite_lower, register_lower):
        with pytest.raises(MissingImplementation):
            adapter(source)
    with pytest.raises(MissingImplementation):
        accepts(encoded, (0,))
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, NaturalTable) and table.transition_count == 3


def test_weighted_observations_match_reference_on_random_graphs() -> None:
    random = Random(19)
    domain = FiniteSymbols[str](("a", "b"))
    choices = (0, 1, 2, (1 << 32) - 1, 1 << 64, (1 << 127) + 3)
    samples = tuple(word for size in range(5) for word in product(range(2), repeat=size))
    for _ in range(20):
        rows = tuple(
            tuple(WeightedArc(random.randrange(2), random.randrange(4), random.choice(choices)) for _ in range(5))
            for _ in range(4)
        )
        relation = CountingRelation(domain.type, random.randrange(4), tuple(random.choice(choices) for _ in rows), rows)
        source = MachineIR.from_relation(relation)
        encoded = encode_counting(source)
        assert source.observation is not None and encoded.observation is not None
        binding = CONTRACT.semantic_mapping.bind(source.observation, encoded.observation)
        comparison = compare_observations(
            binding,
            samples,
            lambda word: relation.weight(cast(tuple[int, ...], word), Evaluation()),
            lambda word: weight(encoded, cast(tuple[int, ...], word)),
            source_result=NATURAL_RESULT,
        )
        assert comparison.checked == len(samples) and comparison.mismatch is None


def test_arbitrary_precision_weights_zero_paths_and_empty_domain() -> None:
    domain = FiniteSymbols[str](("a",))
    big = (1 << 16000) - 1  # Beyond Python's default decimal string conversion limit.
    relation = CountingRelation(domain.type, 0, (big,), ((WeightedArc(0, 0, big), WeightedArc(0, 0, 0)),))
    encoded = encode_counting(MachineIR.from_relation(relation))
    assert weight(encoded, (0, 0)) == big**3
    assert weight(encoded, (0, 0)) == relation.weight((0, 0), Evaluation())
    domain = FiniteSymbols[str](())
    relation = CountingRelation(domain.type, 0, (big,), ((),))
    assert weight(encode_counting(MachineIR.from_relation(relation)), ()) == big
    with pytest.raises(ContractError):
        weight(encode_counting(MachineIR.from_relation(relation)), (0,))


@pytest.mark.parametrize("word", [(True,), (-1,), (2,), (1 << 64,)])
def test_weighted_encoded_execution_rejects_invalid_symbols(word: tuple[int, ...]) -> None:
    with pytest.raises(ContractError):
        weight(encode_counting(MachineIR.from_relation(parallel())), word)


def test_weight_lowering_failures_do_not_cache_partial_results() -> None:
    encoded = encode_counting(MachineIR.from_relation(parallel()))
    for budget in (ResourceBudget(max_operations=2), ResourceBudget(max_states=2), ResourceBudget(max_bytes=0)):
        with pytest.raises(ResourceLimit):
            Evaluation(budget).snapshot(encoded)
        assert not encoded.reference.cached
    snapshot = Evaluation().snapshot(encoded)
    table = snapshot.body.data
    assert isinstance(table, NaturalTable)
    measured = Evaluation()
    measured.snapshot(encoded)
    assert measured.usage.bytes > table.byte_count  # The request also owns its evaluation records.
    exact = Evaluation(ResourceBudget(max_bytes=measured.usage.bytes))
    assert exact.snapshot(encoded) is snapshot
    assert exact.snapshot(encoded) is snapshot and exact.usage.bytes == measured.usage.bytes
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=measured.usage.bytes - 1)).snapshot(encoded)
    assert weight(encoded, (0,)) == 12


@pytest.mark.parametrize("resource", ["operations", "states", "transitions", "bytes"])
def test_native_weight_failures_return_consumption(resource: str) -> None:
    encoded = encode_counting(MachineIR.from_relation(parallel()))
    table = Evaluation().snapshot(encoded).body.data
    assert isinstance(table, NaturalTable)
    budgets = {
        "operations": ResourceBudget(max_operations=40),
        "states": ResourceBudget(max_states=10),
        "transitions": ResourceBudget(max_transitions=10),
        "bytes": ResourceBudget(max_bytes=table.byte_count + 300),
    }
    evaluation = Evaluation(budgets[resource])
    with pytest.raises(ResourceLimit):
        weight_kernels().run(encoded, (0,) + (1,) * 20, evaluation)
    assert evaluation.usage.operations > 0
    assert getattr(evaluation.usage, resource) <= getattr(budgets[resource], "max_" + resource)


def test_native_weight_layout_validates_and_owns_all_arrays() -> None:
    domain = FiniteSymbols[str](("a",))
    one, negative = Integer(False, (1,)), Integer(True, (1,))

    def make(*, offsets: tuple[int, ...] = (0, 1), target: int = 0, label: int = 0, w: Integer = one) -> NaturalTable:
        return NaturalTable(domain.context.native, domain.type.identity, 0, offsets, (target,), (label,), (w,), (one,))

    for offsets in ((0,), (1, 1), (0, 2), (0, 1, 0)):
        with pytest.raises(ValueError):
            make(offsets=offsets)
    for w, target, label in ((negative, 0, 0), (one, 1, 0), (one, 0, 1)):
        with pytest.raises(ValueError):
            make(w=w, target=target, label=label)
    weights = [one]
    table = NaturalTable(domain.context.native, domain.type.identity, 0, (0, 1), (0,), (0,), weights, (one,))
    weights.clear()
    assert table.run((0,)).weight.limbs == [1]
    schema = natural_weight_schema(domain.type)
    STORAGE.publish((schema, None), table, trusted_native=True)
    other = FiniteSymbols[str](("a",), context=domain.context)
    with pytest.raises(ContractError):
        STORAGE.publish((natural_weight_schema(other.type), None), table, trusted_native=True)
    with pytest.raises(ContractError):
        STORAGE.publish((schema, None), table)

    def unmeasured(_table: NaturalTable) -> tuple[()]:
        return ()

    replacement = replace(STORAGE, measure=unmeasured)
    owner = replacement.publish((schema, None), table, trusted_native=True)
    with pytest.raises(MissingImplementation):
        weight_kernels().run(EncodedIR.from_body(EncodedBody(owner)), (), Evaluation())
    with pytest.raises(ContractError):
        CountingRelation(domain.type, True, (1,), ((),))
