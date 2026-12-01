"""External providers, factor lowering, shared owners and custom field domains use host registrations."""

import json
import os
import subprocess
import sys
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from nn_demo.boxed_words import CODEC
from nn_demo.boxed_words import STEPS as ENCODED_STEPS
from nn_demo.word_adapter import CONTRACT, install, lower, wrap
from tests.test_artifacts import root_record
from tests.test_register_transducer import delayed
from tests.test_word_configs import finite_identity

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.operations import transduce, transduction_kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.encoded.serialization import SymbolCodec, default_codecs, dumps, loads
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.config import ConfigField
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.standard import transduction


def test_external_factors_use_registered_lowering_and_encoded_steps_and_roundtrip(tmp_path: Path) -> None:
    domain = IntegerSymbols()
    inner = delayed(domain, 0)
    compiler = Compiler()
    install(compiler.planner)
    runtime = compiler.runtime(transduction)
    external = FunctionalWordTransducer(domain, domain, wrap(inner.ir, Evaluation()), runtime=runtime)
    source = automata.compose(external, automata.compose(inner, external))
    assert source.transduce((17, -(1 << 100))) == (17, -(1 << 100))
    incomplete = Compiler()
    incomplete.planner.register(CONTRACT, lower, priority=50)
    unavailable = incomplete.lower(source, to=EncodedIR)
    failed = Evaluation()
    with pytest.raises(MissingImplementation, match="factor adapter"):
        failed.snapshot(unavailable)
    assert not unavailable.reference.cached and failed.usage.operations > 0
    assert any(d.code == "excluded-word-factor" for d in failed.diagnostics)
    encoded = compiler.lower(source, to=EncodedIR)
    request = Evaluation(ResourceBudget(max_states=10))
    body = request.snapshot(encoded).body
    assert isinstance(body.data, WordPipeline)
    following = body.data.factors[1].body.data
    assert isinstance(following, WordPipeline)
    assert body.data.factors[0] is following.factors[1]
    assert any(d.code == "selected-lowering" for d in request.diagnostics)
    kernels = transduction_kernels(ENCODED_STEPS)
    assert transduce(encoded, (17, -(1 << 100)), kernels=kernels) == (17, -(1 << 100))
    with pytest.raises(MissingImplementation):
        transduce(encoded, (17,))
    with pytest.raises(MissingImplementation):
        dumps(encoded)
    codecs = default_codecs()
    codecs.register(CODEC)
    data = dumps(encoded, codecs=codecs)
    restored = loads(data, codecs=codecs)
    restored_body = Evaluation().snapshot(restored).body
    assert isinstance(restored_body.data, WordPipeline)
    following = restored_body.data.factors[1].body.data
    assert isinstance(following, WordPipeline)
    assert restored_body.data.factors[0] is following.factors[1]
    assert all(f.body.schema.input is restored.schema.input for f in restored_body.data.factors)
    assert transduce(restored, (17, -(1 << 100)), kernels=kernels) == (17, -(1 << 100))
    assert dumps(restored, codecs=codecs) == data
    with pytest.raises(MissingImplementation):
        loads(data)
    path = tmp_path / "pipeline.json"
    path.write_bytes(data)
    code = """
import json, sys
from nn_demo.boxed_words import CODEC, STEPS
from naughtynodes.encoded.serialization import load, default_codecs
from naughtynodes.encoded.operations import transduce, transduction_kernels
from naughtynodes.foundation import Evaluation
codecs=default_codecs(); codecs.register(CODEC)
ir=load(sys.argv[1],codecs=codecs)
parts=Evaluation().snapshot(ir).body.data.factors
print(json.dumps([transduce(ir,(19,-23),kernels=transduction_kernels(STEPS)),parts[0] is parts[1].body.data.factors[1],
                 all(p.body.schema.input is ir.schema.input for p in parts)]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1] / "examples/extension/src")},
    )
    assert json.loads(completed.stdout) == [[19, -23], True, True]


def test_native_and_config_factors_preserve_terminal_outputs_domains_and_invalid_references() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    source = automata.compose(delayed(domain, "a"), finite_identity(domain))
    encoded = Compiler().lower(source, to=EncodedIR)
    data = dumps(encoded)
    restored = loads(data)
    assert transduce(restored, ()) == ()
    assert transduce(restored, (1, 0, 1)) == (1, 0, 1)
    assert dumps(restored) == data
    for reference in (2, 999):
        record = cast(dict[str, object], json.loads(data))
        model = cast(dict[str, object], root_record(record)["model"])
        model["factors"] = [{"ref": reference}]
        with pytest.raises(ContractError, match="completed"):
            loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    root_record(record)["symbols"] = {"ref": 999}
    with pytest.raises(ContractError, match="no definition"):
        loads(json.dumps(record).encode())
    for budget in (ResourceBudget(max_bytes=0), ResourceBudget(max_operations=1)):
        with pytest.raises(ResourceLimit):
            loads(data, budget=budget)


@dataclass(frozen=True, slots=True)
class Tag:
    name: str


def test_independent_field_domains_inherit_the_host_symbol_codecs() -> None:
    domain = IntegerSymbols()
    tags = FiniteSymbols((Tag("kept"), Tag("unused")), context=domain.context)
    field = ConfigField("tag", tags.type)
    with RegisterTransducer.builder(
        input_domain=domain, fields=(field,), domains=(cast(InputDomain[Hashable], tags),)
    ) as b:
        q = b.state()
        b.set_initial(q, values=(Tag("kept"),))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"tag": b.field(field)},
            output=b.emit(b.input_value(at_end=0)),
        )
        source = b.finish(accept=b.boolean(True))
    encoded = Compiler().lower(source, to=EncodedIR)
    with pytest.raises(MissingImplementation):
        dumps(encoded)
    codecs = default_codecs()

    def encode(value: object, evaluation: Evaluation) -> object:
        assert isinstance(value, Tag)
        evaluation.consume(operations=1, bytes=len(value.name))
        return value.name

    def decode(value: object, evaluation: Evaluation) -> Tag:
        assert isinstance(value, str)
        evaluation.consume(operations=1, bytes=len(value))
        return Tag(value)

    codecs.register_symbols(SymbolCodec(DefinitionKey("tests", "tag"), lambda v: isinstance(v, Tag), encode, decode))
    data = dumps(encoded, codecs=codecs)
    restored = loads(data, codecs=codecs)
    assert restored.context.domain_values(restored.schema.config.parameters[0]) == tags.symbols
    assert transduce(restored, (3, 7)) == (3, 7)
    assert dumps(restored, codecs=codecs) == data
    with pytest.raises(MissingImplementation):
        loads(data)
    host = FiniteSymbols(tags.symbols, context=Context())
    restored = loads(data, codecs=codecs, domains={1: host.type})
    assert restored.schema.config.parameters[0] is host.type
    assert transduce(restored, (7,)) == (7,)
    with pytest.raises(MissingImplementation, match="symbol codec"):
        loads(data, domains={1: host.type})
