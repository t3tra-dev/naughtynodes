"""Structured values compose with existing config demand, ownership and observation contracts."""

from collections.abc import Hashable
from dataclasses import replace
from typing import cast

import pytest
from nn_demo.stack_fields import StackExpressions

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid, Word
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.encoded.lowering import from_registers
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit, Undefined
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.machine.config import ConfigField, ConfigRule, ValueEncoding, expression_schemas
from naughtynodes.machine.config_analysis import ConfigExplorer
from naughtynodes.machine.config_opt import normalize_evaluation, normalize_relation, simplify
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.models import RegisterMachine, RegisterTransducer
from naughtynodes.properties import FiniteConfigurations, Proven, Scope, Unknown, check
from naughtynodes.transition import Selection


def mover(*, size: int = 2, macro: bool = False) -> RegisterMachine[str]:
    domain = FiniteSymbols[str](("move",))
    alphabet = FiniteSymbols[str](("a", "b"), context=domain.context)
    words, ops = FreeMonoid(alphabet), StackExpressions(alphabet.type)
    left, right = ConfigField("left", ops.type), ConfigField("right", ops.type)
    rules = ops.rules
    head = ops.head
    if macro:
        head = OpSchema(DefinitionKey("tests.stack-fields", "peek"), ops.head.operands, ops.head.result, stage=STAGE)

        def expand(
            rw: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, e: Evaluation
        ) -> Value[object]:
            e.consume(operations=1)
            return rw.op(ops.head, *args)

        rules += (ConfigRule(head, normalize=expand),)
    with RegisterMachine.builder(
        input_domain=domain,
        fields=(left, right),
        expressions=rules,
        domains=(cast(InputDomain[Hashable], alphabet),),
    ) as b:
        q = b.state()
        b.set_initial(q, values=(words.word("a" if i % 2 == 0 else "b" for i in range(size)), words.empty()))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.expression(ops.nonempty, b.field(left)),
            updates={
                "left": b.expression(ops.tail, b.field(left)),
                "right": b.expression(ops.push, b.expression(head, b.field(left)), b.field(right)),
            },
        )
        return b.finish(accept=b.negate(b.expression(ops.nonempty, b.field(left))))


def test_two_stacks_share_old_config_for_all_updates_and_guard_partial_expressions() -> None:
    source = mover()
    for word, expected in (((), False), (("move",), False), (("move", "move"), True), (("move",) * 3, False)):
        assert source.reference_accepts(word) is expected
        assert source.accepts(word) is expected
        assert replace(source, ir=simplify(source.ir)).reference_accepts(word) is expected
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    explorer = ConfigExplorer(relation.program, relation.selection)
    request = Evaluation()
    initial = relation.program.initial
    first = explorer.successors(initial, 0, request)[1][0][1]
    second = explorer.successors(first, 0, request)[1][0][1]
    assert [cast(Word[str], v).symbols for v in first.values] == [("b",), ("a",)]
    assert [cast(Word[str], v).symbols for v in second.values] == [(), ("b", "a")]
    assert cast(Word[str], initial.values[0]).symbols == ("a", "b")
    assert explorer.successors(second, 0, request)[1] == ()
    with pytest.raises(Undefined):
        relation.program.update(0, relation.program.evaluate(second.values, 0, request))


def test_structured_expression_normalization_uses_the_existing_machine_rewriter() -> None:
    source = mover(macro=True)
    assert replace(source, ir=normalize_evaluation(source.ir)).reference_accepts(("move", "move"))
    assert source.accepts(("move", "move"))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    program = relation.program
    legal = frozenset(
        expression_schemas(program.domain.context, program.domain, program.domains, program.value_types)
    ) | frozenset(rule.schema.definition for rule in program.expressions if rule.evaluate is not None)
    request = Evaluation()
    result = normalize_relation(relation, request, legal=legal)
    assert all(rule.evaluate is not None for rule in result.program.expressions)
    assert replace(source, ir=MachineIR.from_relation(result)).reference_accepts(("move", "move"))
    assert request.usage.operations > 0 and request.usage.bytes > 0
    with pytest.raises(ResourceLimit):
        normalize_relation(relation, Evaluation(ResourceBudget(max_bytes=0)), legal=legal)


def test_structured_fields_do_not_claim_scalar_analysis_or_native_instructions() -> None:
    source = mover()
    assert not isinstance(check(source, FiniteConfigurations), Proven)
    assert isinstance(check(source, FiniteConfigurations.within(Scope.REACHABLE)), Unknown)
    target = from_registers.lower(source.ir)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(target)
    assert not target.reference.cached


def test_structured_validation_and_generation_are_budgeted() -> None:
    small, large = mover(size=2), mover(size=2000)
    usages: list[int] = []
    for source in (small, large):
        request = Evaluation()
        assert not source.reference_accepts(("move",), evaluation=request)
        usages.append(request.usage.bytes)
    assert usages[1] > 5 * usages[0]
    request = Evaluation(ResourceBudget(max_bytes=usages[0]))
    with pytest.raises(ResourceLimit):
        large.reference_accepts(("move",), evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
    with pytest.raises(ResourceLimit):
        small.reference_accepts(("move",), budget=ResourceBudget(max_bytes=0))


def test_initial_and_generated_values_must_match_their_immutable_domain() -> None:
    domain = FiniteSymbols[str](("a",))
    ops = StackExpressions(domain.type)
    field = ConfigField("stack", ops.type)
    with RegisterMachine.builder(input_domain=domain, fields=(field,)) as b:
        with pytest.raises(ContractError, match="wrong type or domain"):
            b.set_initial(b.state(), values=(Word(FiniteSymbols[str](("b",)).type, ()),))
    opaque = domain.context.intern_type(DefinitionKey("tests.config", "opaque"), object)
    untrusted = ValueEncoding(opaque, lambda _v, _e: True, key=lambda _v, _e: None)
    with RegisterMachine.builder(input_domain=domain, fields=(ConfigField("value", opaque),), values=(untrusted,)) as b:
        with pytest.raises(ContractError, match="Mutable"):
            b.set_initial(b.state(), values=([0],))
    rule = ConfigRule(ops.tail, lambda _a, _b, _e: [0])
    with RegisterMachine.builder(input_domain=domain, fields=(field,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, (0,)),))
        b.set_final(q)
        b.transition(
            source=q, target=q, guard=b.boolean(True), updates={"stack": b.expression(ops.tail, b.field(field))}
        )
        source = b.finish(accept=b.boolean(True))
    with pytest.raises(ContractError, match="representation domain"):
        source.reference_accepts(("a",))


def test_the_same_stack_atoms_work_with_word_output_and_streaming() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    ops = StackExpressions(domain.type)
    left, right = ConfigField("left", ops.type), ConfigField("right", ops.type)
    with RegisterTransducer.builder(
        input_domain=domain,
        fields=(left, right),
        expressions=ops.rules,
        selection=Selection.UNIQUE,
    ) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, (0, 1)), Word(domain.type, ())))
        b.set_final(q)
        symbol = cast(Value[str], b.expression(ops.head, b.field(left)))
        b.transition(
            source=q,
            target=q,
            guard=b.expression(ops.nonempty, b.field(left)),
            updates={
                "left": b.expression(ops.tail, b.field(left)),
                "right": b.expression(ops.push, symbol, b.field(right)),
            },
            output=b.emit(symbol),
        )
        source = b.finish(accept=b.negate(b.expression(ops.nonempty, b.field(left))))
    assert source.reference_transduce(("b", "b")) == ("a", "b")
    assert source.transduce(("b", "b")) == ("a", "b")
    stream = source.stream()
    stream.feed(("b",))
    stream.feed(("b",))
    assert stream.finish() == ("a", "b")
