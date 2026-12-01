"""Implementation requirements follow demanded expressions and their observations."""

from dataclasses import replace
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_register_output import lower as lower_output
from naughtynodes.encoded.lowering.from_registers import lower
from naughtynodes.encoded.operations import accepts, transduce
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import (
    Diagnostic,
    MissingImplementation,
    ResourceLimit,
    Undefined,
)
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.machine.config import WORD_EMPTY, ConfigRule, expression_kind, expression_types
from naughtynodes.machine.config_opt import normalize, normalize_evaluation, simplify
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE, TERMINALS, TRANSITIONS, MachineBody
from naughtynodes.models import RegisterMachine, RegisterTransducer
from naughtynodes.properties import Assessment, Checker, Checkers, Property, Proven, Refuted, Verdict


def unavailable(domain: FiniteSymbols[str]) -> ConfigRule:
    integer, _ = expression_types(domain.context)
    return ConfigRule(OpSchema(DefinitionKey("tests.demand", "missing"), (integer,), integer, stage=STAGE))


def test_absent_terminal_candidates_do_not_demand_the_acceptance_expression() -> None:
    domain = FiniteSymbols[str](("a",))
    extension = unavailable(domain)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(extension,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": x})
        source = b.finish(accept=b.equal(cast(Value[int], b.expression(extension.schema, x)), b.integer(0)))
    snapshot = Evaluation().snapshot(source)
    for word in ((), ("a",), ("a", "a")):
        assert not source.reference_accepts(word) and not source.accepts(word)
        assert not accepts(lower(source.ir), (0,) * len(word))
    for transform in (normalize, simplify):
        prepared = replace(source, ir=transform(source.ir))
        relation = Evaluation().snapshot(prepared).body.relation
        assert isinstance(relation, RegisterRelation) and relation.evaluable
        assert relation.terminal is None and not relation.program.expressions
        assert not prepared.accepts(("a",))
    assert Evaluation().snapshot(source) is snapshot


@pytest.mark.parametrize("has_final", (False, True))
def test_terminal_outputs_are_demanded_only_after_their_condition(has_final: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    schema = OpSchema(DefinitionKey("tests.demand", "missing-final"), (domain.type,), domain.type, stage=STAGE)
    with RegisterTransducer.builder(input_domain=domain, fields=("x",), expressions=(ConfigRule(schema),)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        if has_final:
            b.set_final(q, output=b.emit(b.expression(schema, b.symbol_value("a"))))
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")}, output=b.emit())
        source = b.finish(accept=b.boolean(False))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterOutputRelation) and relation.evaluable
    assert all(
        expression_kind(relation.program.region.operations[value.index].definition) == WORD_EMPTY
        for value in relation.observation_roots
    )
    for size in range(3):
        word = ("a",) * size
        assert source.reference_transduce(word) is None and source.transduce(word) is None
        assert transduce(lower_output(source.ir), (0,) * size) is None
        for transform in (normalize, simplify, normalize_evaluation):
            prepared = replace(source, ir=transform(source.ir))
            assert prepared.reference_transduce(word) is None and prepared.transduce(word) is None
    for transform in (normalize, simplify):
        result = Evaluation().snapshot(transform(source.ir)).body.relation
        assert isinstance(result, RegisterOutputRelation)
        assert result.terminal is None and not result.program.expressions and all(w is None for w in result.terminals)


def test_folding_a_terminal_condition_discards_only_unobservable_outputs() -> None:
    domain = FiniteSymbols[str](("a",))
    schema = OpSchema(DefinitionKey("tests.demand", "missing-final"), (), domain.type, stage=STAGE)
    with RegisterTransducer.builder(input_domain=domain, fields=("x",), expressions=(ConfigRule(schema),)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.expression(schema)))
        source = b.finish(accept=b.equal(b.integer(0), b.integer(1)))
    original = Evaluation().snapshot(source)
    prepared = simplify(source.ir)
    result = Evaluation().snapshot(prepared).body.relation
    assert isinstance(result, RegisterOutputRelation) and result.terminal is None
    assert not result.program.expressions
    assert prepared.reference.plan is not None and isinstance(prepared.reference.plan.contract, OptimizationContract)
    assert TERMINALS in (prepared.reference.plan.contract.effects or ())
    assert transduce(lower_output(prepared), ()) is None
    assert Evaluation().snapshot(source) is original
    failed = normalize(source.ir)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(failed)
    assert not failed.reference.cached


@pytest.mark.parametrize("disabled", [True, False])
def test_dead_updates_and_unreferenced_ops_do_not_require_an_implementation(disabled: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    rule = unavailable(domain)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        x = b.field("x")
        dead = b.expression(rule.schema, x)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": x})
        if disabled:
            b.transition(source=q, target=q, guard=b.boolean(False), updates={"x": dead})
        source = b.finish(accept=b.boolean(True))
    original = Evaluation().snapshot(source)
    relation = original.body.relation
    assert isinstance(relation, RegisterRelation) and relation.evaluable
    assert not relation.program.can_evaluate((dead,))
    prepared = [replace(source, ir=transform(source.ir)) for transform in (simplify, normalize, normalize_evaluation)]
    for size in range(4):
        word = ("a",) * size
        assert source.reference_accepts(word) and source.accepts(word)
        for result in prepared:
            assert result.reference_accepts(word) and result.accepts(word)
        assert accepts(lower(source.ir), (0,) * size)
    for result in prepared[:2]:
        body = Evaluation().snapshot(result).body.relation
        assert isinstance(body, RegisterRelation)
        assert len(body.program.rules) == 1 and not body.program.expressions
    assert Evaluation().snapshot(source) is original


def test_output_observations_filter_only_emissions_of_removed_rules() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    schema = OpSchema(DefinitionKey("tests.demand", "missing-output"), (domain.type,), domain.type, stage=STAGE)
    rule = ConfigRule(schema)
    with RegisterTransducer.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.symbol_value("b")))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(False),
            updates={"x": b.field("x")},
            output=b.emit(b.expression(schema, b.symbol_value("b"))),
        )
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"x": b.field("x")},
            output=b.emit(b.symbol_value("a")),
        )
        source = b.finish(accept=b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterOutputRelation) and relation.evaluable
    for size in range(4):
        word, expected = ("a",) * size, ("a",) * size + ("b",)
        assert source.reference_transduce(word) == source.transduce(word) == expected
        for transform in (simplify, normalize):
            prepared = replace(source, ir=transform(source.ir))
            assert prepared.reference_transduce(word) == prepared.transduce(word) == expected
            body = Evaluation().snapshot(prepared).body.relation
            assert isinstance(body, RegisterOutputRelation)
            assert len(body.program.rules) == len(body.emissions) == 1
            assert not body.program.expressions
        assert transduce(lower_output(source.ir), (0,) * size) == (0,) * size + (1,)


@pytest.mark.parametrize("terminal", [False, True])
def test_required_unknown_terminal_and_updates_are_still_rejected_atomically(terminal: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    rule = unavailable(domain)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        missing = b.expression(cast(OpSchema[int], rule.schema), b.field("x"))
        if not terminal:
            b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": missing})
        source = b.finish(accept=b.equal(missing, b.integer(0)) if terminal else b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    assert relation.program.evaluable == terminal  # Observation requirements are separate.
    assert not relation.evaluable
    with pytest.raises(MissingImplementation):
        source.accepts(()) if terminal else source.accepts(("a",))
    plan = normalize(source.ir)
    with pytest.raises(MissingImplementation, match="normalization"):
        Evaluation().snapshot(plan)
    assert not plan.reference.cached


def test_false_and_a_partial_guard_is_not_short_circuited_or_erased() -> None:
    domain = FiniteSymbols[str](("a",))
    _, boolean = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.demand", "partial-guard"), (), boolean, stage=STAGE)

    def undefined(*_args: object) -> bool:
        raise Undefined("undefined guard", diagnostic=Diagnostic("expression-domain", "undefined guard"))

    rule = ConfigRule(schema, evaluate=undefined)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        guard = b.both(b.boolean(False), b.expression(schema))
        b.transition(source=q, target=q, guard=guard, updates={"x": b.field("x")})
        source = b.finish(accept=b.boolean(True))
    for result in (source, replace(source, ir=simplify(source.ir))):
        with pytest.raises(Undefined) as failed:
            result.reference_accepts(("a",))
        assert failed.value.diagnostic.code == "expression-domain"
        assert result.accepts(())


def test_rule_removal_charges_work_preserves_the_source_and_invalidates_structural_evidence() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = unavailable(domain)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")})
        b.transition(
            source=q,
            target=q,
            guard=b.less(b.integer(1), b.integer(0)),
            updates={"x": b.expression(rule.schema, b.field("x"))},
        )
        source = b.finish(accept=b.boolean(True))

    class TwoRules:
        pass

    property_ = Property(DefinitionKey("tests.demand", "two-rules"), TwoRules, frozenset({TRANSITIONS}))
    checks = Checkers()
    checks.register(
        Checker(
            DefinitionKey("tests.demand", "count-rules"),
            property_,
            STAGE,
            lambda s, _e: Assessment(
                Verdict.PROVEN
                if len(cast(RegisterRelation, cast(MachineBody, s.body).relation).program.rules) == 2
                else Verdict.REFUTED
            ),
        ),
        trusted=True,
    )
    proof = checks.evaluate(source, property_, Evaluation())
    assert isinstance(proof, Proven)
    original = Evaluation().snapshot(source)
    plan = simplify(source.ir, checkers=checks)
    request = Evaluation()
    request.snapshot(source)
    baseline = request.usage
    request.budget = ResourceBudget(max_bytes=baseline.bytes + 256)
    with pytest.raises(ResourceLimit):
        request.snapshot(plan)
    assert request.usage.operations > baseline.operations and not plan.reference.cached
    proof.evidence.verify(original, property_)
    completed = Evaluation().snapshot(plan)
    assert checks.known(completed, property_) is None
    assert isinstance(checks.evaluate(plan, property_, Evaluation()), Refuted)
    assert replace(source, ir=plan).accepts(("a", "a"))
    assert Evaluation().snapshot(source) is original
