"""Published high IRs and adapter work obey the same request limits after cache reuse."""

import pytest
from tests.test_captures import matcher

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.algebraic.repr import AlgebraicIR
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Transaction
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.foundation.evaluation import Ref
from naughtynodes.foundation.ir import Attribute, OpSchema, Region, RegionBuilder, Stage
from naughtynodes.foundation.storage import observe_immutable
from naughtynodes.lexical import STAGE, LexicalBody, LexicalIR, LexicalPattern, LexicalRule


def lexical(rows: int) -> LexicalIR:
    domain = FiniteSymbols(("a",))
    pattern = LexicalPattern((((0, 1),),) + ((),) * (rows - 1), frozenset({1}))
    kinds = FiniteSymbols(("a",), context=domain.context).type
    body = LexicalBody(domain.type, (LexicalRule("a", pattern),), kinds)
    snapshot = Transaction[LexicalBody](domain.context, STAGE, lambda _: None).commit(body)
    return LexicalIR(Ref.ready(domain.context, STAGE, snapshot, lambda _: None), domain.type, kinds)


def test_lexical_residents_are_counted_once_and_large_empty_rows_are_not_free() -> None:
    small, large = lexical(10), lexical(100_000)
    request = Evaluation()
    request.snapshot(large)
    before = request.usage
    assert before.states == 100_000 and before.bytes > 1_000_000 and before.operations >= 100_000
    request.snapshot(large)
    assert request.usage == before
    lower(small).inspect_snapshot(Evaluation(ResourceBudget(max_operations=200, max_bytes=10_000)))
    limited = Evaluation(ResourceBudget(max_operations=40, max_bytes=4096))
    with pytest.raises(ResourceLimit):
        limited.snapshot(lower(large))
    assert 0 < limited.usage.operations <= 40
    with pytest.raises(ResourceLimit, match="states"):
        Evaluation(ResourceBudget(max_states=0)).snapshot(large)


def test_lowering_stops_while_copying_rows_and_does_not_cache_partial_output() -> None:
    source = lexical(1000)
    target = lower(source)
    request = Evaluation()
    request.snapshot(source)  # Isolate adapter allocation from the observed input.
    before = request.usage
    with request.allowance(ResourceBudget(max_bytes=10_000)):
        with pytest.raises(ResourceLimit, match="bytes"):
            request.snapshot(target)
    assert request.usage.bytes > before.bytes and request.usage.operations > before.operations
    assert not target.reference.cached
    assert Evaluation().snapshot(target).body.schema == target.schema


def test_capture_residents_are_observed_after_cached_construction() -> None:
    source = matcher()
    source.reference_match("ab")
    request = Evaluation()
    request.snapshot(source.ir)
    before = request.usage
    request.snapshot(source.ir)
    assert request.usage == before and before.states == 3 and before.transitions == 4
    with pytest.raises(ResourceLimit, match="states"):
        source.reference_match("ab", evaluation=Evaluation(ResourceBudget(max_states=0)))


def expression(size: int) -> AlgebraicIR:
    with LanguageBuilder(input_domain=FiniteSymbols(("a",))) as builder:
        atom = builder.symbol("a")
        root = atom
        for _ in range(size):
            root = builder.concat(root, atom)
        return builder.finish(root)


def test_algebraic_region_residency_is_shared_budgeted_and_reobserved_per_request() -> None:
    small, large = expression(1), expression(10000)
    Evaluation(ResourceBudget(max_bytes=3000)).snapshot(small)
    limited = Evaluation(ResourceBudget(max_bytes=3000))
    with pytest.raises(ResourceLimit, match="bytes"):
        limited.snapshot(large)
    assert 0 < limited.usage.bytes <= 3000 and limited.usage.operations > 1

    request = Evaluation()
    with request.allowance(ResourceBudget(max_bytes=4096)):
        with pytest.raises(ResourceLimit):
            request.snapshot(large)
    body = large.reference.resolve(Evaluation()).body
    assert not request.has_observed(("region", body.region.owner))
    completed = request.snapshot(large)
    assert completed.body is body and request.usage.bytes > 10000 * 32
    before = request.usage
    request.snapshot(large)
    assert request.usage == before
    # Reading an analysis-owned Region uses the same residency contract.
    observe_immutable(body.region, request)
    assert request.usage.bytes - before.bytes < 256
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=3000)).snapshot(large)


def test_region_attributes_include_nested_payloads_and_share_across_regions() -> None:
    context = Context()
    stage = Stage(DefinitionKey("tests", "region-residents"), Region)
    integer = context.intern_type(DefinitionKey("tests", "integer-resident"), int)
    schema = OpSchema(DefinitionKey("tests", "payload"), (), integer, stage=stage, attributes=(("value", tuple),))
    payload: Attribute = (b"x" * 50000, 1 << 400000)
    for _ in range(1500):
        payload = (payload,)  # Nonrecursive validation and observation.

    def build(request: Evaluation) -> Region:
        builder = RegionBuilder(context, stage, evaluation=request)
        for _ in range(4):
            builder.emit(schema, attributes=(("value", payload),))
        return builder.finish()

    construction = Evaluation()
    region = build(construction)
    before = construction.usage
    region.observe(construction)
    assert construction.usage == before  # Generated storage was already charged.
    other = build(Evaluation())
    request = Evaluation()
    region.observe(request)
    assert request.usage.bytes > 100000
    before = request.usage
    other.observe(request)
    assert request.usage.bytes - before.bytes < 10000
    with pytest.raises(ResourceLimit):
        region.observe(Evaluation(ResourceBudget(max_bytes=50000)))
