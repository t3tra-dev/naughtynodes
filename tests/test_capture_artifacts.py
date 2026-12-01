"""Capture artifacts retain their result interpretation across processes and validate it on import."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifacts import root_record
from tests.test_captures import matcher

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.captures import CODEC, LAYOUT
from naughtynodes.encoded.serialization import Codecs, dumps, loads, save
from naughtynodes.encoded.word_artifacts import SUBSEQUENTIAL_CODEC
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.models import CaptureMatcher
from naughtynodes.semantics.captures import CAPTURE_MATCH, CaptureMatch, Span
from naughtynodes.standard import capturing


def test_capture_artifact_roundtrip_and_another_process(tmp_path: Path) -> None:
    source = matcher()
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    assert encoded.layout == LAYOUT and encoded.observation is not None
    assert encoded.observation.meaning == CAPTURE_MATCH
    path = tmp_path / "capture.json"
    save(encoded, path)
    imported = loads(path.read_bytes())
    assert imported.context is not source.ir.context and dumps(imported) == path.read_bytes()
    query = capturing().plan(imported)
    for word in ((), (0, 1), (0, 0, 1, 1), (2,), (0, 2)):
        assert query.run(word, Evaluation()) == source.reference_match(
            tuple(source.input_domain.symbols[i] for i in word)
        )
    code = """
import json, sys
from dataclasses import asdict
from naughtynodes.encoded.serialization import load
from naughtynodes.foundation import Evaluation
from naughtynodes.standard import capturing
source = load(sys.argv[1])
query = capturing().plan(source)
print(json.dumps([source.context.domain_values(source.schema.input),
                  asdict(query.run((0, 1), Evaluation())), query.run((), Evaluation())]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True, timeout=20
    )
    symbols, match, rejected = json.loads(result.stdout)
    assert symbols == ["a", "b", "x"] and rejected is None
    assert match["groups"] == [
        ["left", {"begin": 0, "end": 1}],
        ["right", {"begin": 1, "end": 2}],
        ["empty", {"begin": 0, "end": 0}],
        ["absent", None],
    ]


def test_empty_capture_artifact_and_explicit_domain_bindings() -> None:
    domain = FiniteSymbols[str](("a",))
    with CaptureMatcher.builder(input_domain=domain, groups=("empty", "absent")) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, marks=(b.begin("empty"), b.end("empty")))
        source = b.finish()
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    data = dumps(encoded)
    query = capturing().plan(loads(data))
    assert query.run((), Evaluation()) == CaptureMatch(Span(0, 0), (("empty", Span(0, 0)), ("absent", None)))
    assert query.run((0,), Evaluation()) is None
    record = cast(dict[str, object], json.loads(data))
    domains = cast(list[dict[str, object]], record["domains"])
    index = next(i for i, value in enumerate(domains) if value["kind"] == "indices")
    context = Context()
    bound = context.domain_type(5, int)
    assert dumps(loads(data, context=context, domains={index: bound})) == data
    with pytest.raises(ContractError, match="index domain"):
        loads(data, context=context, domains={index: context.domain_type(3, int)})


@pytest.mark.parametrize("damage", ("lifecycle", "progress", "groups", "definitions"))
def test_capture_artifact_rejects_invalid_interpretations(damage: str) -> None:
    encoded = Compiler().lower(matcher().ir, to=EncodedIR)
    record = cast(dict[str, object], json.loads(dumps(encoded)))
    root = root_record(record)
    storages = cast(list[dict[str, object]], record["storages"])
    inner = next(storage for storage in storages if storage["layout"] != list((LAYOUT.namespace, LAYOUT.name)))
    table = cast(dict[str, object], inner["table"])
    if damage in ("lifecycle", "progress"):
        emissions = cast(list[int], table["emissions"])
        if damage == "lifecycle":
            emissions[0] = 2  # Close before opening; still inside the native symbol domain.
        else:
            offsets = cast(list[int], table["emission_offsets"])
            emissions[offsets[1] - 1] = 1  # A transition no longer advances the input position.
    elif damage == "groups":
        output = cast(dict[str, int], root["output_symbols"])["ref"]
        domains = cast(list[dict[str, object]], record["domains"])
        cast(list[object], domains[output]["values"]).pop()
    else:
        root["definitions"] = [["missing", "observer"]]
    with pytest.raises((ContractError, MissingImplementation)):
        loads(json.dumps(record).encode())


def test_capture_codec_registration_and_failure_accounting(tmp_path: Path) -> None:
    encoded = Compiler().lower(matcher().ir, to=EncodedIR)
    data = dumps(encoded)
    codecs = Codecs()
    codecs.register(SUBSEQUENTIAL_CODEC)
    with pytest.raises(MissingImplementation, match="codec"):
        loads(data, codecs=codecs)
    codecs.register(CODEC)
    assert dumps(loads(data, codecs=codecs), codecs=codecs) == data
    baseline = Evaluation()
    loads(data, evaluation=baseline)
    limited = Evaluation(ResourceBudget(max_bytes=baseline.usage.bytes // 2))
    with pytest.raises(ResourceLimit):
        loads(data, evaluation=limited)
    assert limited.usage.bytes > 0 and limited.usage.operations > 0
    path = tmp_path / "capture.json"
    path.write_bytes(b"unchanged")
    with pytest.raises(ResourceLimit):
        save(encoded, path, budget=ResourceBudget(max_bytes=0))
    assert path.read_bytes() == b"unchanged"
