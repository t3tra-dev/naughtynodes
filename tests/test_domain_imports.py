"""Independent artifacts share only explicitly bound, representation-checked host domains."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifact_dags import pipeline
from tests.test_register_transducer import delayed
from tests.test_word_configs import finite_identity

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.encoded.serialization import dumps, load, loads
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Type
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError, ResourceLimit
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.properties import FiniteConfigurations, Proven, check


def artifact() -> bytes:
    domain = FiniteSymbols[str](("a", "b"), context=Context())
    return dumps(lower(finite_identity(domain), to=EncodedIR))


def test_imports_keep_nominal_separation_until_explicitly_bound(tmp_path: Path) -> None:
    data, other = artifact(), artifact()
    host = FiniteSymbols[str](("a", "b"), context=Context())
    first, second = loads(data, context=host.context), loads(other, context=host.context)
    assert first.schema.input != second.schema.input != host.type
    with pytest.raises(ContractError, match="disconnected"):
        pipeline(first, second)
    path = tmp_path / "independent.json"
    path.write_bytes(other)
    first = loads(data, domains={0: host.type})
    second = load(path, context=host.context, domains={0: host.type})
    assert first.schema.input is second.schema.input is host.type
    joined = pipeline(first, second)
    assert transduce(joined, (1, 0)) == (1, 0) and transduce(joined, ()) == ()
    original = check(first, FiniteConfigurations)
    assert isinstance(original, Proven)
    with pytest.raises(ContractError):
        original.evidence.verify(Evaluation().snapshot(second), FiniteConfigurations)
    rebuilt = check(second, FiniteConfigurations)
    assert isinstance(rebuilt, Proven) and not rebuilt.evidence.premises
    # A separate process supplies its own host domain; artifact data never names a module or process identity.
    code = """
import json, sys
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.operations import transduce
domain = FiniteSymbols(('a', 'b'))
left = load(sys.argv[1], domains={0: domain.type})
right = load(sys.argv[1], domains={0: domain.type})
print(json.dumps([left.schema.input is right.schema.input is domain.type, transduce(right, (1,0))]))
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [True, [1, 0]]


@pytest.mark.parametrize("symbols", (("b", "a"), ("a",), ("a", "c"), (0, 1)))
def test_binding_rejects_reordered_missing_or_differently_typed_symbols(symbols: tuple[str | int, ...]) -> None:
    domain = FiniteSymbols(symbols, context=Context())
    request = Evaluation()
    with pytest.raises(ContractError, match="Bound finite domain"):
        loads(artifact(), domains={0: domain.type}, evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0


def test_bindings_require_existing_indices_one_context_and_known_representation() -> None:
    data = artifact()
    domain = FiniteSymbols[str](("a", "b"), context=Context())
    with pytest.raises(ContextMismatch):
        loads(data, context=Context(), domains={0: domain.type})
    for index in (99, -1, True):
        with pytest.raises(ContractError):
            loads(data, domains={index: domain.type})
    opaque = domain.context.domain_type(2, str)
    with pytest.raises(ContractError, match="representation"):
        loads(data, domains={0: opaque})
    with pytest.raises(ContractError, match="representation"):
        loads(data, domains={0: IntegerSymbols(context=domain.context).type})
    invalid = cast(Type[object], cast(object, "not a domain"))
    with pytest.raises(ContractError, match="semantic Type"):
        loads(data, domains={0: invalid})
    request = Evaluation(ResourceBudget(max_bytes=len(data) + 64))
    with pytest.raises(ResourceLimit):
        loads(data, domains={0: domain.type}, evaluation=request)
    assert len(data) <= request.usage.bytes <= len(data) + 64


def test_input_and_output_nominal_domains_bind_independently() -> None:
    inputs = FiniteSymbols[str](("a", "b"), context=Context())
    outputs = FiniteSymbols[str](("a", "b"), context=inputs.context)
    with FunctionalWordTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("b",)))
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",)))
        source = b.finish()
    data = dumps(lower(source, to=EncodedIR))
    fresh = loads(data)
    assert Evaluation().snapshot(fresh).body.output_symbols != fresh.schema.input
    host_inputs = FiniteSymbols[str](("a", "b"), context=Context())
    host_outputs = FiniteSymbols[str](("a", "b"), context=host_inputs.context)
    restored = loads(data, domains={0: host_inputs.type, 1: host_outputs.type})
    assert restored.schema.input is host_inputs.type
    assert Evaluation().snapshot(restored).body.output_symbols is host_outputs.type
    assert transduce(restored, (0,)) == (0, 1)
    with pytest.raises(ContextMismatch):
        loads(data, domains={0: host_inputs.type, 1: outputs.type})


def test_integer_binding_preserves_value_bounds_and_register_field_identity() -> None:
    source = delayed(IntegerSymbols(minimum=-2, maximum=3, context=Context()), 0)
    data = dumps(lower(source, to=EncodedIR))
    domain = IntegerSymbols(minimum=-2, maximum=3, context=Context())
    restored = loads(data, domains={0: domain.type})
    assert restored.schema.input is domain.type and restored.schema.config.parameters[0] is domain.type
    assert transduce(restored, (3, -2)) == (3, -2)
    for wrong in (
        IntegerSymbols(minimum=-1, maximum=3, context=domain.context).type,
        IntegerSymbols(context=domain.context).type,
        FiniteSymbols(tuple(range(-2, 4)), context=domain.context).type,
    ):
        with pytest.raises(ContractError, match="representation or bounds"):
            loads(data, domains={0: wrong})
