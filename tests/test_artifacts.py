"""Artifacts reconstruct context-local identities and validate payload and definition contracts on import."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from tests.test_preparation import epsilon_machine

from naughtynodes._native import AcceptorTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.serialization import Codecs, SymbolCodec, default_codecs, dumps, load, loads, save
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven, check


def root_record(artifact: dict[str, object]) -> dict[str, object]:
    root = cast(dict[str, int], artifact["root"])
    return cast(list[dict[str, object]], artifact["storages"])[root["ref"]]


def sample() -> EncodedIR:
    domain = FiniteSymbols(("雪", "🙂"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end)
        b.transition(source=start, input=None, target=end)
        b.transition(source=end, input=b.symbol("雪"), target=end)
        return lower(b.finish(), to=EncodedIR)


def test_artifact_roundtrip_in_another_process(tmp_path: Path) -> None:
    source = sample()
    path = tmp_path / "machine.nn.json"
    save(source, path)
    imported = load(path)
    assert imported.context is not source.context
    assert imported.context.domain_values(imported.schema.input) == ("雪", "🙂")
    assert dumps(imported) == path.read_bytes()
    for word in ((), (0,), (0, 0), (1,), (0, 1)):
        assert accepts(imported, word) == accepts(source, word)
    script = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.operations import accepts
ir = load(sys.argv[1])
print(json.dumps([ir.context.domain_values(ir.schema.input), [accepts(ir, w) for w in ((), (0,0), (1,))]]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [["雪", "🙂"], [True, True, False]]


def test_artifact_rechecks_facts_without_transplanting_evidence(alphabet: FiniteSymbols[str]) -> None:
    from naughtynodes.machine.opt import determinize

    source = determinize(epsilon_machine(alphabet).ir)
    assert isinstance(check(source, Deterministic), Proven)
    encoded = lower(source, to=EncodedIR)
    original = check(encoded, Deterministic)
    assert isinstance(original, Proven) and original.evidence.premises
    context = Context()
    imported = loads(dumps(encoded), context=context)
    proof = check(imported, Deterministic)
    assert imported.context is context and isinstance(proof, Proven) and not proof.evidence.premises
    table = Evaluation().snapshot(imported).body.data
    assert isinstance(table, AcceptorTable) and table.origin_identity == 0
    with pytest.raises(ContractError):
        original.evidence.verify(Evaluation().snapshot(imported), Deterministic)


@pytest.mark.parametrize(
    "field,value",
    [
        ("offsets", [0, 100, 1]),
        ("targets", [100, 0]),
        ("inputs", [100, 0]),
        ("finals", [True, 1]),
        ("initial", -1),
        ("offsets", [0, 2, 1]),
    ],
)
def test_artifact_rejects_invalid_layouts(field: str, value: object) -> None:
    record = cast(dict[str, object], json.loads(dumps(sample())))
    table = cast(dict[str, object], root_record(record)["table"])
    table[field] = value
    with pytest.raises(ContractError):
        loads(json.dumps(record).encode())


def test_artifact_definitions_symbols_and_atomic_resource_failure(tmp_path: Path) -> None:
    data = dumps(sample())
    for field in ("format", "layout", "definitions"):
        record = cast(dict[str, object], json.loads(data))
        (record if field == "format" else root_record(record))[field] = ["unknown", "definition"]
        with pytest.raises(MissingImplementation):
            loads(json.dumps(record).encode())
    for symbols in (["a", "a"], [1]):
        record = cast(dict[str, object], json.loads(data))
        root_record(record)["symbols"] = symbols
        with pytest.raises(ContractError):
            loads(json.dumps(record).encode())
    with pytest.raises(ContractError):
        loads(b'{"format":1,"format":2}')
    with pytest.raises(ResourceLimit):
        loads(data, budget=ResourceBudget(max_bytes=len(data) - 1))
    path = tmp_path / "existing.json"
    path.write_bytes(b"keep")
    with pytest.raises(ResourceLimit):
        save(sample(), path, budget=ResourceBudget(max_bytes=0))
    assert path.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("identifier", [[], ["namespace"], ["namespace", "name", "extra"], ["", "name"], [1, "name"]])
def test_artifact_definition_ids_require_a_namespace_and_name(identifier: object) -> None:
    record = cast(dict[str, object], json.loads(dumps(sample())))
    record["format"] = identifier
    with pytest.raises(ContractError, match="definition|namespace"):
        loads(json.dumps(record).encode())


def test_external_symbol_codec_is_explicit_and_missing_definitions_are_rejected() -> None:
    from collections.abc import Hashable
    from dataclasses import dataclass

    from naughtynodes.encoded.serialization import SymbolCodec, default_codecs, index_value, object_fields
    from naughtynodes.foundation import DefinitionKey

    @dataclass(frozen=True)
    class Glyph:
        number: int

    def encode(value: object, evaluation: Evaluation) -> object:
        assert isinstance(value, Glyph)
        evaluation.consume(operations=1)
        return {"glyph": value.number}

    def decode(value: object, evaluation: Evaluation) -> Hashable:
        evaluation.consume(operations=1)
        return Glyph(index_value(object_fields(value, {"glyph"})["glyph"]))

    codec = SymbolCodec(DefinitionKey("tests.symbols", "glyph"), lambda v: isinstance(v, Glyph), encode, decode)
    codecs = default_codecs()
    codecs.register_symbols(codec)
    domain = FiniteSymbols((Glyph(41), Glyph(42)))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol(Glyph(41)), target=q)
        encoded = lower(b.finish(), to=EncodedIR)
    data = dumps(encoded, codecs=codecs)
    restored = loads(data, codecs=codecs)
    assert restored.context.domain_values(restored.schema.input) == domain.symbols
    assert accepts(restored, (0,)) and not accepts(restored, (1,))
    with pytest.raises(MissingImplementation, match="symbol codec"):
        loads(data)
    with pytest.raises(ContractError, match="already"):
        codecs.register_symbols(codec)


def payload_artifact(payload: object) -> tuple[EncodedIR, Codecs]:
    @dataclass(frozen=True)
    class Marker:
        index: int

    def encode(_value: object, evaluation: Evaluation) -> object:
        evaluation.consume(operations=1)
        return payload

    codecs = default_codecs()
    codecs.register_symbols(
        SymbolCodec(
            DefinitionKey("tests.symbols", "json-payload"),
            lambda v: isinstance(v, Marker),
            encode,
            lambda _v, _e: Marker(0),
        )
    )
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols((Marker(0),))) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        encoded = lower(b.finish(), to=EncodedIR)
    Evaluation().snapshot(encoded)
    return encoded, codecs


def test_json_allocation_is_reserved_before_encoding_large_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    domain = FiniteSymbols(("😀" * 200_000,))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        encoded = lower(b.finish(), to=EncodedIR)
    Evaluation().snapshot(encoded)
    request = Evaluation(ResourceBudget(max_bytes=65536))

    def forbidden(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("The JSON encoder must not allocate output beyond the remaining budget.")

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", forbidden)
        with pytest.raises(ResourceLimit, match="bytes"):
            dumps(encoded, evaluation=request)
    assert 0 < request.usage.bytes <= 65536 and request.usage.operations >= 200_000
    data = dumps(encoded)
    assert len(data) > 2_400_000
    restored = loads(data)
    assert restored.context.domain_values(restored.schema.input) == domain.symbols


def test_json_reserves_escaped_text_and_bytes_and_preserves_files_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = "".join(chr(code) for code in range(128)) + "雪😀\ud800\udfff"
    leaf: list[object] = [text, None, True, False, 0, -1, -(10**100), -0.0, 1e-300, 1e308]
    payload: dict[str, object] = {text: leaf, "other": [leaf, (), dict[str, object](), list[object]()]}
    source, codecs = payload_artifact(payload)
    original = json.dumps
    request = Evaluation()

    def inspected(
        value: object, *, ensure_ascii: bool, separators: tuple[str, str], sort_keys: bool, allow_nan: bool
    ) -> str:
        encoded = original(
            value, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys, allow_nan=allow_nan
        )
        assert request.usage.bytes >= 2 * len(encoded)
        assert request.usage.operations >= 2 * len(encoded)
        return encoded

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", inspected)
        data = dumps(source, codecs=codecs, evaluation=request)
    restored = loads(data, codecs=codecs)
    assert accepts(restored, ())
    assert dumps(restored, codecs=codecs) == data
    path = tmp_path / "kept.json"
    path.write_bytes(b"keep")

    def forbidden(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("Output allocation or copying started without the required budget.")

    for budget in (
        ResourceBudget(max_bytes=request.usage.bytes - 1),
        ResourceBudget(max_operations=request.usage.operations - 1),
    ):
        limited = Evaluation(budget)
        with monkeypatch.context() as patch:
            patch.setattr(json, "dumps", forbidden)
            with pytest.raises(ResourceLimit):
                save(source, path, codecs=codecs, evaluation=limited)
        assert limited.usage.operations > 0 and limited.usage.bytes > 0
        assert path.read_bytes() == b"keep" and list(tmp_path.iterdir()) == [path]
    assert dumps(source, codecs=codecs) == data


def test_shared_codec_payload_is_measured_without_expanding_and_cycles_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload: list[object] = ["a"]
    for _ in range(40):
        payload = [payload, payload]
    source, codecs = payload_artifact(payload)
    request = Evaluation(ResourceBudget(max_bytes=65536, max_operations=10000))

    def forbidden(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("An exponentially expanded payload must be rejected before encoding.")

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", forbidden)
        with pytest.raises(ResourceLimit):
            dumps(source, codecs=codecs, evaluation=request)
        assert 0 < request.usage.operations < 10000
        payload.append(payload)
        with pytest.raises(ContractError, match="cycle"):
            dumps(source, codecs=codecs)
