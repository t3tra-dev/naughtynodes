import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from nn_native_demo._dense import DenseTable
from nn_native_demo.layout import STORAGE, install_kernel
from nn_native_demo.packing import pack
from nn_native_demo.serialization import CODEC, install

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import acceptance_kernels
from naughtynodes.encoded.serialization import Codecs, default_codecs, dumps, load, loads, save
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import ResourceUsage
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.validation import check_failure, check_storage, compare_execution


def sample() -> tuple[ExistentialAcceptor[str], EncodedIR, Codecs]:
    domain = FiniteSymbols[str](("雪", "🙂"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        state = b.state()
        b.set_initial(state)
        b.set_final(state)
        b.transition(source=state, input=b.symbol("雪"), target=state)
        source = b.finish()
    ir = pack(Compiler().lower(source.ir, to=EncodedIR))
    codecs = default_codecs()
    install(codecs)
    return source, ir, codecs


def test_external_native_layout_roundtrip_in_separate_process(tmp_path: Path) -> None:
    source, ir, codecs = sample()
    assert isinstance(source.input_domain, FiniteSymbols)
    path = tmp_path / "dense.json"
    save(ir, path, codecs=codecs)
    imported = load(path, codecs=codecs)
    assert imported.context is not ir.context
    assert imported.context.domain_values(imported.schema.input) == source.input_domain.symbols
    assert dumps(imported, codecs=codecs) == path.read_bytes()
    script = """
import json, sys
from naughtynodes.encoded.serialization import default_codecs, load
from naughtynodes.encoded.operations import acceptance_kernels
from naughtynodes.foundation import Evaluation
from nn_native_demo.layout import install_kernel
from nn_native_demo.serialization import install
codecs = default_codecs()
install(codecs)
ir = load(sys.argv[1], codecs=codecs)
kernels = acceptance_kernels()
install_kernel(kernels)
print(json.dumps([ir.context.domain_values(ir.schema.input),
    [kernels.run(ir, word, Evaluation()) for word in ((), (0,0), (1,))]]))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [["雪", "🙂"], [True, True, False]]
    with pytest.raises(MissingImplementation, match="registered.*codec"):
        load(path)


def test_missing_definitions_and_invalid_payloads_are_detected_before_publication() -> None:
    _, ir, codecs = sample()
    data = dumps(ir, codecs=codecs)
    for field in ("layout", "codec", "definitions"):
        record = cast(dict[str, object], json.loads(data))
        cast(list[dict[str, object]], record["storages"])[0][field] = ["nn_native_demo", "unknown"]
        with pytest.raises(MissingImplementation):
            loads(json.dumps(record).encode(), codecs=codecs)
    incompatible = Codecs()
    incompatible.register(replace(CODEC, requires=(DefinitionKey("nn_native_demo", "other-lookup"),)))
    with pytest.raises(MissingImplementation, match="semantic definitions"):
        loads(data, codecs=incompatible)
    for field, value in (("targets", [4, 4]), ("finals", [True]), ("initial", -1)):
        record = cast(dict[str, object], json.loads(data))
        cast(dict[str, object], cast(list[dict[str, object]], record["storages"])[0]["table"])[field] = value
        with pytest.raises(ContractError):
            loads(json.dumps(record).encode(), codecs=codecs)
    with pytest.raises(ContractError, match="already"):
        install(codecs)
    request = Evaluation(ResourceBudget(max_bytes=len(data) + 1))
    with pytest.raises(ResourceLimit):
        loads(data, codecs=codecs, evaluation=request)
    # The input parse is charged; there is no space for the JSON validation workspace.
    assert request.usage.bytes == request.usage.operations == len(data)


def test_extension_uses_shared_execution_storage_and_failure_conformance() -> None:
    source, ir, _ = sample()
    kernels = acceptance_kernels()
    install_kernel(kernels)
    assert source.ir.observation is not None and ir.observation is not None
    binding = SemanticMapping.preserve(LANGUAGE).bind(source.ir.observation, ir.observation)

    def reference(word: object, evaluation: Evaluation) -> bool:
        labels = cast(tuple[int, ...], word)
        evaluation.consume(operations=len(labels) + 1)
        return all(label == 0 for label in labels)

    report = compare_execution(
        binding,
        ((), (0,), (0, 0), (1,)),
        reference,
        lambda word, e: kernels.run(ir, cast(tuple[int, ...], word), e),
        source_result=BOOLEAN_RESULT,
    )
    assert report.checked == 4 and report.mismatch is None
    assert not hasattr(report, "evidence")
    table = Evaluation().snapshot(ir).body.data
    assert isinstance(table, DenseTable)
    other = FiniteSymbols[str](("雪", "🙂"), context=source.context)
    owner = check_storage(
        STORAGE,
        (ir.schema, None),
        table,
        invalid_bindings=((acceptor_schema(other.type), None),),
        trusted_native=True,
    )
    assert owner.payload is table
    mutable_copy = table.targets
    mutable_copy.clear()
    assert kernels.run(ir, (0,), Evaluation())
    failure = check_failure(
        lambda e: kernels.run(ir, (0,) * 100 + (2,), e), expected=ContractError, minimum=ResourceUsage(operations=202)
    )
    assert failure.usage.operations >= 202
    check_failure(
        lambda e: kernels.run(ir, (0,) * 100, e),
        expected=ResourceLimit,
        budget=ResourceBudget(max_operations=120),
        minimum=ResourceUsage(operations=120),
    )
    with pytest.raises(ContractError, match="lost completed"):
        check_failure(
            lambda e: kernels.run(ir, (2,), e), expected=ContractError, minimum=ResourceUsage(operations=1000)
        )
