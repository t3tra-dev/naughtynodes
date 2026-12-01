"""Negated equations use length guards and retain sparse selector structure."""

from dataclasses import replace

import pytest
from nn_reir.equations import STAGE, Body, Interpreter, Module, Selectors, input_codec, schemas

from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.ir import RegionBuilder


def equation(*, negated: bool, guard: bytes = b"a") -> Module:
    context, evaluation = Context(), Evaluation()
    builder = RegionBuilder(context, STAGE, evaluation=evaluation)
    ops = {schema.definition.name.split(".")[1]: schema for schema in schemas(context)}
    ref = builder.emit(ops["ref"], attributes=(("index", 0),))
    literal = builder.emit(ops["literal"], attributes=(("value", guard),))
    continuation = builder.emit(ops["concat"], literal, ref)
    if negated:
        root = builder.emit(ops["difference"], builder.emit(ops["universal"]), continuation)
    else:
        root = builder.emit(ops["alternate"], builder.emit(ops["literal"], attributes=(("value", b"b"),)), continuation)
    return Module.publish(
        Body(builder.finish(), (root,), root, (1 << 97) | (1 << 98), (), (), Selectors((), (), (), (), ((),)), 0),
        evaluation,
    )


def test_guarded_negation_is_exact_not_a_monotone_fixedpoint_approximation() -> None:
    module = equation(negated=True)
    interpreter = Interpreter(module, Evaluation())
    for size in range(30):
        assert interpreter.matches(b"a" * size) == (size % 2 == 0)
        assert interpreter.matches(b"a" * size + b"b") == (size % 2 == 0)
    assert not interpreter.matches(b"c")


def test_equation_execution_uses_the_iterative_request_scheduler() -> None:
    module = equation(negated=False)
    interpreter = Interpreter(module, Evaluation())
    assert interpreter.matches(b"a" * 3000 + b"b")
    assert not interpreter.matches(b"a" * 3000)
    with pytest.raises(ResourceLimit):
        Interpreter(module, Evaluation(ResourceBudget(max_operations=20))).matches(b"ab")


def test_publication_rejects_unguarded_unbound_and_empty_token_references() -> None:
    module, evaluation = equation(negated=True), Evaluation()
    body = evaluation.snapshot(module).body
    ref = body.region.value(0)
    with pytest.raises(ContractError, match="guarded"):
        Module.publish(replace(body, equations=(ref,)), evaluation)
    with pytest.raises(ContractError):
        equation(negated=True, guard=b"")
    context = Context()
    builder = RegionBuilder(context, STAGE, evaluation=evaluation)
    op = next(schema for schema in schemas(context) if schema.definition.name == "equation.ref")
    unbound = builder.emit(op, attributes=(("index", 7),))
    with pytest.raises(ContractError, match="Unbound"):
        Module.publish(replace(body, region=builder.finish(), equations=(unbound,), entry=unbound), evaluation)
    with pytest.raises(ContractError, match="consume"):
        Module.publish(
            replace(body, tokens=(b"",), targets=(0,), selectors=Selectors((0,), (None,), (None,), (), ((),))),
            evaluation,
        )


def test_selector_cones_retain_cutoff_and_descendant_meaning_without_expansion() -> None:
    selectors = Selectors((0, 1, 2, 3), (None, 0, 0, 2), (None, 0, 1, 0), ((0, 1),), (None, (0,), ()))
    evaluation = Evaluation()
    selectors.verify(evaluation)
    assert [selectors.contains(0, t, evaluation) for t in range(4)] == [True] * 4
    assert [selectors.contains(1, t, evaluation) for t in range(4)] == [True, False, True, True]
    assert not any(selectors.contains(2, t, evaluation) for t in range(4))
    for broken in (
        replace(selectors, parents=(1, 0, 0, 2)),
        replace(selectors, positions=(None, 0, 0, 0)),
        replace(selectors, cones=((0, 3),)),
        replace(selectors, roots=((99,),)),
    ):
        with pytest.raises(ContractError):
            broken.verify(evaluation)


def test_equation_codec_rebinds_shared_regions_and_selector_payloads() -> None:
    original, evaluation = equation(negated=True), Evaluation()
    payload = input_codec(original.context).encode(original, evaluation)
    restored = input_codec(Context()).decode(payload, evaluation)
    assert original.context is not restored.context
    interpreter = Interpreter(restored, evaluation)
    assert interpreter.matches(b"aaaa") and not interpreter.matches(b"aaa")
    assert evaluation.snapshot(restored).body.selectors == evaluation.snapshot(original).body.selectors


def test_selector_references_are_guarded_by_token_consumption() -> None:
    context, evaluation = Context(), Evaluation()
    builder = RegionBuilder(context, STAGE, evaluation=evaluation)
    ops = {schema.definition.name.split(".")[1]: schema for schema in schemas(context)}
    selector = builder.emit(ops["selector"], attributes=(("index", 0),))
    empty = builder.emit(ops["epsilon"])
    root = builder.emit(ops["alternate"], empty, selector)
    module = Module.publish(
        Body(
            builder.finish(),
            (root,),
            root,
            1 << 97,
            (b"a",),
            (0,),
            Selectors((0,), (None,), (None,), (), (None, ())),
            1,
        ),
        evaluation,
    )
    interpreter = Interpreter(module, evaluation)
    assert interpreter.tokenize(b"aaaa") == (0, 0, 0, 0)
    assert interpreter.matches(b"") and interpreter.matches(b"aaaa")
    with pytest.raises(ContractError, match="exactly one"):
        interpreter.tokenize(b"b")
