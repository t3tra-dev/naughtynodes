"""Storage dependencies use bounded iterative traversal, including external layout codecs."""

import json
from dataclasses import replace
from typing import cast

import pytest
from nn_demo.boxed_words import CODEC as BOX_CODEC
from nn_demo.boxed_words import STORAGE as BOX_STORAGE
from nn_demo.boxed_words import Box
from tests.test_artifacts import root_record
from tests.test_word_configs import finite_identity

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.repr import EncodedBody, EncodedIR
from naughtynodes.encoded.serialization import ArtifactContext, Codecs, default_codecs, dumps, loads
from naughtynodes.encoded.word_artifacts import PIPELINE_CODEC, SUBSEQUENTIAL_CODEC
from naughtynodes.encoded.word_pipeline import STORAGE, WordPipeline, pipeline_schema
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit


def pipeline(*parts: EncodedIR) -> EncodedIR:
    snapshots = tuple(Evaluation().snapshot(part) for part in parts)
    first, last = snapshots[0].body, snapshots[-1].body
    assert last.output_symbols is not None
    binding = (pipeline_schema(first.schema.input, last.output_symbols), last.output_symbols)
    return EncodedIR.from_body(EncodedBody(STORAGE.publish(binding, WordPipeline(snapshots))))


@pytest.mark.parametrize("external", (False, True))
def test_deep_artifact_dags_do_not_use_the_python_call_stack(external: bool) -> None:
    leaf = lower(finite_identity(FiniteSymbols[str](("a", "b"))), to=EncodedIR)
    source = leaf
    depth = 1100
    for _ in range(depth):
        if external:
            body = Evaluation().snapshot(source).body
            source = EncodedIR.from_body(EncodedBody(BOX_STORAGE.publish(body.storage.binding, Box(body))))
        else:
            source = pipeline(source)
    codecs = default_codecs()
    codecs.register(BOX_CODEC)
    writing = Evaluation()
    data = dumps(source, codecs=codecs, evaluation=writing)
    artifact = cast(dict[str, object], json.loads(data))
    assert len(cast(list[object], artifact["storages"])) == depth + 1
    reading = Evaluation()
    restored = loads(data, codecs=codecs, evaluation=reading)
    assert dumps(restored, codecs=codecs) == data
    assert reading.usage.operations > len(data) and writing.usage.operations > depth
    body = Evaluation().snapshot(restored).body
    for _ in range(depth):
        if external:
            assert isinstance(body.data, Box)
            body = body.data.inner
        else:
            assert isinstance(body.data, WordPipeline)
            body = body.data.factors[0].body
    assert transduce(EncodedIR.from_body(body), (0, 1)) == (0, 1)
    if not external:
        assert transduce(restored, (1, 0)) == (1, 0)


def test_shared_storage_is_defined_once_and_preserved_at_each_level() -> None:
    source = lower(finite_identity(FiniteSymbols[str](("a",))), to=EncodedIR)
    for _ in range(8):
        source = pipeline(source, source)
    data = dumps(source)
    artifact = cast(dict[str, object], json.loads(data))
    assert len(cast(list[object], artifact["storages"])) == 9
    assert len(cast(list[object], artifact["domains"])) == 1
    restored = loads(data)
    body = Evaluation().snapshot(restored).body
    for _ in range(8):
        assert isinstance(body.data, WordPipeline)
        left, right = body.data.factors
        assert left is right
        body = left.body
    assert transduce(restored, (0,)) == (0,)


@pytest.mark.parametrize("fault", ("cycle", "forward", "undeclared", "mismatch", "root"))
def test_flat_artifacts_reject_invalid_dependency_graphs(fault: str) -> None:
    leaf = lower(finite_identity(FiniteSymbols[str](("a",))), to=EncodedIR)
    artifact = cast(dict[str, object], json.loads(dumps(pipeline(leaf))))
    root = root_record(artifact)
    if fault == "cycle":
        root["children"] = [1]
    elif fault == "forward":
        root["children"] = [999]
    elif fault == "undeclared":
        root["children"] = []
    elif fault == "mismatch":
        root["children"] = [0, 0]
    else:
        artifact["root"] = {"ref": -1}
    request = Evaluation()
    with pytest.raises(ContractError):
        loads(json.dumps(artifact).encode(), evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0


def test_codec_child_declarations_cannot_recurse_or_bypass_dependencies() -> None:
    def cycle(body: EncodedBody, _archive: ArtifactContext) -> tuple[EncodedBody, ...]:
        return (body,)

    def undeclared(_body: EncodedBody, _archive: ArtifactContext) -> tuple[EncodedBody, ...]:
        return ()

    leaf = lower(finite_identity(FiniteSymbols[str](("a",))), to=EncodedIR)
    codecs = Codecs()
    codecs.register(replace(SUBSEQUENTIAL_CODEC, children=cycle))
    request = Evaluation()
    with pytest.raises(ContractError, match="cycle"):
        dumps(leaf, codecs=codecs, evaluation=request)
    assert request.usage.operations > 0
    codecs = Codecs()
    codecs.register(SUBSEQUENTIAL_CODEC)
    codecs.register(replace(PIPELINE_CODEC, children=undeclared))
    with pytest.raises(ContractError, match="completed child"):
        dumps(pipeline(leaf), codecs=codecs)


def test_dag_traversal_failure_keeps_consumption_and_publishes_no_partial_artifact() -> None:
    source = lower(finite_identity(FiniteSymbols[str](("a",))), to=EncodedIR)
    for _ in range(40):
        source = pipeline(source)
    request = Evaluation(ResourceBudget(max_bytes=1000))
    with pytest.raises(ResourceLimit):
        dumps(source, evaluation=request)
    assert 0 < request.usage.bytes <= 1000 and request.usage.operations > 0
    data = dumps(source)
    request = Evaluation(ResourceBudget(max_states=0))
    with pytest.raises(ResourceLimit):
        loads(data, evaluation=request)
    assert request.usage.operations > len(data) and request.usage.bytes >= len(data)
    assert dumps(loads(data)) == data
