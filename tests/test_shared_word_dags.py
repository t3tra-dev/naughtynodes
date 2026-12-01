"""Types, storage ownership and adapters retain shared definitions without expanding occurrences."""

import json
from typing import cast

import pytest
from tests.test_artifact_dags import pipeline
from tests.test_register_transducer import delayed
from tests.test_word_configs import finite_identity

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.words import ComposedWords


@pytest.mark.parametrize("depth", (32, 64))
def test_shared_config_plan_types_and_lowering_remain_linear_in_definition_count(depth: int) -> None:
    domain = FiniteSymbols[str](("a",))
    source = delayed(domain, "a").compose(finite_identity(domain))
    for _ in range(depth):
        previous = source.ir.schema.config
        source = automata.compose(source, source)
        assert source.ir.schema.config.parameters == (previous, previous)
        assert not source.ir.reference.cached
    # Include relation metadata as well as native residents, with a linear bound
    # on definitions even though the number of logical occurrences doubles.
    request = Evaluation(ResourceBudget(max_operations=150 * (depth + 8), max_bytes=5000 * (depth + 8)))
    body = request.snapshot(source).body
    assert isinstance(body.relation, ComposedWords)
    assert body.relation.factors[0].source is body.relation.factors[1].source
    encoded = lower(source, to=EncodedIR)
    record = cast(dict[str, object], json.loads(dumps(encoded)))
    assert len(cast(list[object], record["storages"])) == depth + 3
    # A bounded execution must stop while opening occurrences, without publishing output.
    with pytest.raises(ResourceLimit):
        source.transduce((), budget=ResourceBudget(max_bytes=1000))


def test_ownership_observation_visits_shared_children_once_and_resumes_after_failure() -> None:
    source = lower(finite_identity(FiniteSymbols[str](("a",))), to=EncodedIR)
    for _ in range(64):
        source = pipeline(source, source)
    snapshot = Evaluation().snapshot(source)
    owner = snapshot.body.storage
    assert len(owner.residents) == 1 and owner.children[0] is owner.children[1]
    request = Evaluation(ResourceBudget(max_operations=1000, max_bytes=20_000))
    with pytest.raises(ResourceLimit):
        with request.allowance(ResourceBudget(max_operations=10)):
            owner.observe(request)
    assert 0 < request.usage.operations <= 10
    owner.observe(request)
    usage = request.usage
    assert usage.states == 1 and usage.transitions == 1
    owner.observe(request)
    assert request.usage == usage
    data = dumps(source)
    restored = loads(data)
    assert dumps(restored) == data
    root = Evaluation().snapshot(restored).body.storage
    assert root.children[0] is root.children[1]


def test_deep_nominal_config_types_hash_without_recursive_parameter_expansion() -> None:
    seed = delayed(IntegerSymbols(), 0)
    source = automata.compose(seed, seed)
    config = source.ir.schema.config
    for _ in range(1100):
        source = automata.compose(source, source)
        config = source.ir.schema.config
    assert config == source.context.lookup_type(config.identity)
    assert {config: True}[source.context.lookup_type(config.identity)]
