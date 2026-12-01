"""Demand evaluation, independent invariants, and separate scalar domains."""

import json
import subprocess
import sys
from collections.abc import Hashable
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifacts import root_record

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.encoded.value_output import kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit, Undefined
from naughtynodes.machine.config import BOOLEAN, ConfigField, ConfigRule, Interval, expression_types
from naughtynodes.machine.config_analysis import (
    FINITE_REACHABLE,
    ConfigBounds,
    ConfigTrust,
    install,
    invariant_property,
    validate_bounds,
    verify_invariant,
)
from naughtynodes.machine.config_opt import normalize, simplify, simplify_reachable
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import RegisterMachine, RegisterTransducer
from naughtynodes.properties import Checkers, Proven, Scope, Unknown, Verdict


def test_pure_partial_expressions_are_demanded_and_never_speculatively_folded() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    integer, _ = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.config", "partial"), (integer,), integer, stage=STAGE)

    def partial(args: tuple[object, ...], _attrs: object, evaluation: Evaluation) -> int:
        evaluation.consume(operations=7)
        if args[0] == 0:
            raise Undefined("undefined at zero")
        return cast(int, args[0])

    rule = ConfigRule(schema, partial)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.expression(schema, b.integer(0))  # Unreferenced partial expression.
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")})
        unused = b.finish(accept=b.boolean(True))
    for ir in (unused.ir, normalize(unused.ir), simplify(unused.ir)):
        wrapper = RegisterMachine(domain, ("x",), ir)
        assert wrapper.reference_accepts(("a",)) and wrapper.accepts(("a",))

    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.symbol("a"), updates={"x": b.field("x")})
        b.transition(source=q, target=q, guard=b.symbol("b"), updates={"x": b.expression(schema, b.integer(0))})
        source = b.finish(accept=b.boolean(True))
    for ir in (source.ir, simplify(source.ir)):
        wrapper = RegisterMachine(domain, ("x",), ir)
        assert wrapper.reference_accepts(("a",)) and wrapper.accepts(("a",))
        request = Evaluation()
        with pytest.raises(Undefined, match="undefined at zero") as failure:
            wrapper.reference_accepts(("b",), evaluation=request)
        assert request.usage.operations >= 7
        assert dict(failure.value.diagnostic.details)["op"] == str(schema.definition)
        with pytest.raises(Undefined, match="undefined at zero"):
            wrapper.accepts(("b",))


def test_unselected_native_update_and_terminal_roots_are_not_executed() -> None:
    domain = IntegerSymbols()
    with RegisterTransducer.builder(input_domain=domain, fields=("x",)) as b:
        active, dead = b.state(), b.state()
        b.set_initial(active, values=(0,))
        b.set_final(active)
        b.set_final(dead)
        b.transition(source=active, target=active, guard=b.symbol(0), updates={"x": b.field("x")})
        b.transition(
            source=active, target=dead, guard=b.symbol(1), updates={"x": b.subtract(b.field("x"), b.integer(1))}
        )
        source = b.finish(accept=b.boolean(True))
    for run in (source.transduce, source.reference_transduce):
        assert run((0, 0)) == ()
        with pytest.raises(Undefined, match="negative|field domain"):
            run((1,))


def growing() -> RegisterMachine[str]:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("fixed", "count")) as b:
        q = b.state()
        b.set_initial(q, values=(0, 0))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.equal(b.field("fixed"), b.integer(0)),
            updates={"fixed": b.field("fixed"), "count": b.add(b.field("count"), b.integer(1))},
        )
        return b.finish(accept=b.boolean(True))


def test_unbounded_invariant_can_simplify_reachable_guards_without_claiming_finiteness() -> None:
    source = growing()
    registry, evaluation = Checkers(), Evaluation()
    install(registry)
    snapshot = evaluation.snapshot(source)
    bounds = ConfigBounds(((Interval(0, 0), Interval(0, None)),))
    proof = verify_invariant(snapshot, bounds, evaluation, checkers=registry)
    assert isinstance(proof, Proven)
    assert proof.evidence.property == invariant_property(bounds)
    assert proof.evidence.property.scope is Scope.REACHABLE
    assert validate_bounds(snapshot, bounds, evaluation).verdict is Verdict.UNKNOWN
    assert isinstance(registry.evaluate(source, FINITE_REACHABLE, evaluation), Unknown)
    pending = simplify_reachable(source.ir, bounds=bounds, checkers=registry)
    assert not pending.reference.cached
    result = evaluation.snapshot(pending).body.relation
    assert isinstance(result, RegisterRelation)
    guard = result.program.region.operations[result.program.rules[0].guard.index]
    assert guard.definition == BOOLEAN and guard.attributes == (("value", True),)
    wrapper = RegisterMachine(source.input_domain, source.fields, pending)
    for size in (0, 1, 50):
        assert wrapper.reference_accepts(("a",) * size) == source.reference_accepts(("a",) * size)
    assert any(item.code == "used-invariant" for item in evaluation.diagnostics)
    assert isinstance(registry.evaluate(pending, FINITE_REACHABLE, evaluation), Unknown)


def test_invalid_invariants_and_budget_exhaustion_never_publish_a_rewrite() -> None:
    source = growing()
    for bounds in (
        ConfigBounds(((Interval(1, 1), Interval(0, None)),)),
        ConfigBounds(((Interval(0, 0), Interval(0, 0)),)),
    ):
        plan = simplify_reachable(source.ir, bounds=bounds)
        with pytest.raises(PreconditionError):
            Evaluation().snapshot(plan)
        assert not plan.reference.cached
    plan = simplify_reachable(source.ir, bounds=ConfigBounds(((Interval(0, 0), Interval(0, None)),)))
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(plan)
    assert not plan.reference.cached


def test_unapproved_abstract_rule_cannot_justify_eliminating_a_guard() -> None:
    domain = FiniteSymbols[str](("a",))
    _, boolean = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.config", "false-claim"), (), boolean, stage=STAGE)
    rule = ConfigRule(schema, lambda _a, _b, _e: False, abstract=lambda _a, _b, _e: frozenset((True,)), total=True)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.expression(schema), updates={"x": b.field("x")})
        source = b.finish(accept=b.boolean(True))
    plan = simplify_reachable(source.ir, bounds=ConfigBounds(((Interval(0, 0),),)))
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(plan)
    assert not plan.reference.cached
    # Explicit host trust permits the abstract rule, but partial rules cannot be erased from execution.
    partial = replace(rule, total=False)
    original = Evaluation().snapshot(source).body.relation
    assert isinstance(original, RegisterRelation)
    from naughtynodes.machine.repr import MachineIR

    partial_source = MachineIR.from_relation(
        replace(original, program=replace(original.program, expressions=(partial,)))
    )
    registry = Checkers()
    install(registry, trust=ConfigTrust(abstract=(partial,)))
    result = Evaluation().snapshot(
        simplify_reachable(partial_source, bounds=ConfigBounds(((Interval(0, 0),),)), checkers=registry)
    )
    assert isinstance(result.body.relation, RegisterRelation)
    assert any(op.definition == schema.definition for op in result.body.relation.program.region.operations)


def tagged() -> RegisterTransducer[int, str]:
    inputs = IntegerSymbols()
    outputs = FiniteSymbols[str](("same", "different"), context=inputs.context)
    last, tag = ConfigField("last", inputs.type), ConfigField("tag", outputs.type)
    with RegisterTransducer.builder(input_domain=inputs, output_domain=outputs, fields=(last, tag)) as b:
        q = b.state()
        b.set_initial(q, values=(0, "different"))
        b.set_final(q, output=b.emit(b.field(tag)))
        value = b.input_value(at_end=0)
        same = b.same_symbol(value, b.field(last))
        for name, guard in (("same", same), ("different", b.negate(same))):
            result = b.value(outputs, name)
            b.transition(source=q, target=q, guard=guard, updates={"last": value, "tag": result}, output=b.emit(result))
        return b.finish(accept=b.boolean(True))


def test_input_stored_value_and_output_domains_are_nominally_separate() -> None:
    source = tagged()
    expected = ("different", "same", "different", "different")
    assert source.transduce((3, 3, 4)) == source.reference_transduce((3, 3, 4)) == expected
    assert source.transduce(()) == ("different",)
    target = lower(source.ir)
    assert kernels().run(target, (3, 3, 4), Evaluation()) == (1, 0, 1, 1)
    with RegisterTransducer.builder(
        input_domain=source.input_domain, output_domain=source.output_domain, fields=("n",)
    ) as b:
        with pytest.raises(ContractError):
            b.emit(b.input_value(at_end=0))  # type: ignore[arg-type]


def test_three_finite_scalar_domains_roundtrip_in_an_independent_process(tmp_path: Path) -> None:
    inputs = FiniteSymbols[int]((10, 20))
    outputs = FiniteSymbols[str](("x", "y"), context=inputs.context)
    stored = FiniteSymbols[str](("cold", "warm"), context=inputs.context)
    phase = ConfigField("phase", stored.type)
    with RegisterTransducer.builder(
        input_domain=inputs, output_domain=outputs, fields=(phase,), domains=(cast(InputDomain[Hashable], stored),)
    ) as b:
        q = b.state()
        b.set_initial(q, values=("cold",))
        b.set_final(q, output=b.emit(b.value(outputs, "y")))
        cold = b.same_symbol(b.field(phase), b.value(stored, "cold"))
        b.transition(
            source=q,
            target=q,
            guard=cold,
            updates={"phase": b.value(stored, "warm")},
            output=b.emit(b.value(outputs, "x")),
        )
        b.transition(
            source=q,
            target=q,
            guard=b.negate(cold),
            updates={"phase": b.field(phase)},
            output=b.emit(b.value(outputs, "y")),
        )
        source = b.finish(accept=b.boolean(True))
    data = dumps(lower(source.ir))
    restored = loads(data)
    assert dumps(restored) == data
    assert kernels().run(restored, (0, 1), Evaluation()) == (0, 1, 1)
    assert source.reference_transduce((10, 20)) == source.transduce((10, 20)) == ("x", "y", "y")
    path = tmp_path / "three-domains.json"
    path.write_bytes(data)
    script = """
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.value_output import kernels
from naughtynodes.foundation import Evaluation
import sys, json
print(json.dumps(kernels().run(load(sys.argv[1]), (0,1), Evaluation())))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout) == [0, 1, 1]


def test_unbound_and_nominally_incompatible_domains_are_rejected_at_construction() -> None:
    inputs = FiniteSymbols[str](("a",))
    first = FiniteSymbols[str](("x", "y"), context=inputs.context)
    second = FiniteSymbols[str](("x", "y"), context=inputs.context)
    # Identical Python values do not merge independently declared nominal domains.
    assert first.type != second.type
    with pytest.raises(ContractError, match="binding"):
        RegisterMachine.builder(input_domain=inputs, fields=(ConfigField("unknown", first.type),))
    with RegisterTransducer.builder(
        input_domain=inputs, output_domain=first, fields=("n",), domains=(cast(InputDomain[Hashable], second),)
    ) as b:
        with pytest.raises(ContractError):
            b.same_symbol(b.value(first, "x"), b.value(second, "x"))
        with pytest.raises(ContractError):
            b.same_symbol(b.integer(1), b.integer(1))


def test_noncanonical_or_unused_artifact_bindings_are_rejected() -> None:
    from tests.test_register_transducer import delayed

    source = delayed(FiniteSymbols[str](("a", "b")), "a")
    record = cast(dict[str, object], json.loads(dumps(lower(source.ir))))
    model = cast(dict[str, object], root_record(record)["model"])
    domains = cast(list[object], model["domains"])
    cast(list[object], record["domains"]).append(
        {"kind": "finite", "codec": ["naughtynodes.symbol-codec", "scalar"], "values": [["text", "extra"]]}
    )
    domains.append({"ref": 1})
    with pytest.raises(ContractError, match="unused domains"):
        loads(json.dumps(record).encode())
