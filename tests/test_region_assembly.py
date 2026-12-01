"""Text interchange preserves DAG sharing, scalar kinds and host-bound schemas."""

from struct import unpack

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.assembly import RegionCodec, dumps, loads
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.ir import Attribute, attribute_key


def test_attribute_text_preserves_deep_sharing_exact_float_bits_and_big_integers() -> None:
    value: Attribute = (True, 1, -(1 << 20_000), b"\x00\xff", -0.0, unpack("!d", bytes.fromhex("7ff8000000000042"))[0])
    for _ in range(1500):
        value = (value, value)
    text = dumps(value, Evaluation())
    restored = loads(text, Evaluation())
    assert attribute_key(restored) == attribute_key(value)
    assert type(restored) is tuple and restored[0] is restored[1]
    assert len(text) < 200_000
    with pytest.raises(ResourceLimit):
        loads(text, Evaluation(ResourceBudget(max_bytes=100)))


@pytest.mark.parametrize("text", ("{}", "[]", '[["literal","root"],["int","0x0"]]', '[["literal",3]]'))
def test_invalid_attribute_records_are_rejected(text: str) -> None:
    with pytest.raises(ContractError):
        loads(text, Evaluation())


def test_region_roundtrip_rebinds_values_and_preserves_shared_expressions_and_origins(
    alphabet: FiniteSymbols[str],
) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        value = b.symbol("0")
        source = b.finish(b.union(value, value))
    body = Evaluation().snapshot(source).body
    ops = language_ops(alphabet.type)
    codec = RegionCodec(
        alphabet.context,
        STAGE,
        types=((DefinitionKey("tests.assembly", "language"), ops.empty.result),),
        operations=ops.schemas,
    )
    payload = codec.encode(body.region, (body.root,), Evaluation())
    region, roots = codec.decode(loads(dumps(payload, Evaluation()), Evaluation()), Evaluation())
    assert roots[0].owner != body.root.owner and roots[0].type == body.root.type
    assert len(region.operations) == 2 and region.operations[-1].operands == (0, 0)
    assert tuple(op.origin for op in region.operations) == tuple(op.origin for op in body.region.operations)
    assert codec.encode(region, roots, Evaluation()) == payload


def test_region_reading_revalidates_operation_constraints(alphabet: FiniteSymbols[str]) -> None:
    ops = language_ops(alphabet.type)
    codec = RegionCodec(
        alphabet.context,
        STAGE,
        types=((DefinitionKey("tests.assembly", "language"), ops.empty.result),),
        operations=ops.schemas,
    )
    invalid: Attribute = (
        (STAGE.definition.namespace, STAGE.definition.name),
        (
            (
                "operation",
                (ops.symbol.definition.namespace, ops.symbol.definition.name),
                (),
                (("index", 999),),
                ("source", "region", 0, "symbol"),
            ),
        ),
        (0,),
    )
    with pytest.raises(ContractError, match="outside"):
        codec.decode(invalid, Evaluation())
