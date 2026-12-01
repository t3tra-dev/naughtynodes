from dataclasses import replace
from typing import cast

import pytest
from nn_demo.config import DOUBLE, double_rule

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ConstructionError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.machine.config import ADD, ConfigRule, expression_schemas
from naughtynodes.machine.config_analysis import CONFIG_ENUMERATION, FINITE_REACHABLE, ConfigTrust, install
from naughtynodes.machine.config_opt import (
    NORMALIZE_EVALUATION,
    normalize,
    normalize_evaluation,
    normalize_relation,
    simplify,
)
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import SUBSEQUENTIAL, MachineIR
from naughtynodes.models import FunctionalWordTransducer, RegisterMachine, RegisterTransducer
from naughtynodes.properties import Checkers, FiniteControl, Proven, Unknown, check
from naughtynodes.standard import acceptance, transduction


def test_macro_only_config_is_prepared_before_finite_product() -> None:
    domain = FiniteSymbols[str](("a",))
    macro = replace(double_rule(domain.context), evaluate=None, abstract=None)
    runtime = acceptance(config_trust=ConfigTrust(normalize=(macro,)))
    source = replace(machine(domain, macro), runtime=runtime)
    original = Evaluation().snapshot(source)
    assert CONFIG_ENUMERATION.resolve(original) is None
    assert isinstance(runtime.checkers.evaluate(source, FINITE_REACHABLE, Evaluation()), Proven)
    combined = automata.product(source, source)
    assert not combined.ir.reference.cached
    request = Evaluation()
    assert combined.accepts(("a", "a"), evaluation=request)
    assert any(
        d.code == "verified-preparation" and d.message == str(NORMALIZE_EVALUATION.definition)
        for d in request.diagnostics
    )
    for size in range(5):
        assert combined.accepts(("a",) * size) == source.accepts(("a",) * size) == (size == 2)
    assert Evaluation().snapshot(source) is original and CONFIG_ENUMERATION.resolve(original) is None


def test_evaluation_preparation_retains_interpreted_extensions_and_does_not_publish_failures() -> None:
    domain = FiniteSymbols[str](("a",))
    interpreted = replace(double_rule(domain.context), normalize=None)
    macro_schema = replace(interpreted.schema, definition=DefinitionKey("tests.config", "macro-double"))
    macro = ConfigRule(
        macro_schema,
        normalize=lambda rw, args, _attrs, _e: rw.op(interpreted.schema, args[0]),
        total=True,
    )
    runtime = acceptance(config_trust=ConfigTrust(abstract=(interpreted,), normalize=(macro,)))
    with RegisterMachine.builder(
        input_domain=domain, fields=("x",), expressions=(interpreted, macro), runtime=runtime
    ) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.less(x, b.integer(3)), updates={"x": b.expression(macro.schema, x)})
        source = b.finish(accept=b.equal(x, b.integer(4)))
    pending = normalize_evaluation(source.ir, checkers=runtime.checkers)
    limited = Evaluation(ResourceBudget(max_bytes=1024))
    with pytest.raises(ResourceLimit):
        limited.snapshot(pending)
    assert not pending.reference.cached and limited.usage.bytes > 0
    prepared = Evaluation().snapshot(pending)
    assert CONFIG_ENUMERATION.resolve(prepared) is not None
    assert isinstance(prepared.body.relation, RegisterRelation)
    assert prepared.body.relation.program.expressions == (interpreted,)
    assert automata.product(source, source).accepts(("a", "a"))

    unavailable = machine(domain, replace(interpreted, evaluate=None))
    failed = normalize_evaluation(unavailable.ir)
    with pytest.raises(MissingImplementation, match="normalization"):
        Evaluation().snapshot(failed)
    assert not failed.reference.cached


def test_word_output_uses_the_same_evaluation_preparation_before_its_own_unfolding() -> None:
    domain = FiniteSymbols[str](("a",))
    macro = replace(double_rule(domain.context), evaluate=None, abstract=None)
    runtime = transduction(config_trust=ConfigTrust(normalize=(macro,)))
    with RegisterTransducer.builder(
        input_domain=domain, fields=("x",), expressions=(macro,), runtime=runtime
    ) as builder:
        q = builder.state()
        builder.set_initial(q, values=(1,))
        builder.set_final(q, output=builder.emit(builder.symbol_value("a")))
        x = builder.field("x")
        builder.transition(
            source=q,
            target=q,
            guard=builder.less(x, builder.integer(3)),
            updates={"x": builder.expression(macro.schema, x)},
            output=builder.emit(builder.symbol_value("a")),
        )
        source = builder.finish(accept=builder.equal(x, builder.integer(4)))
    request = Evaluation()
    finite = runtime.planner.satisfy(source.ir, MachineIR, (), runtime.checkers, request, capabilities=(SUBSEQUENTIAL,))
    prepared = FunctionalWordTransducer(domain, domain, finite, runtime=runtime)
    for size in range(4):
        assert prepared.transduce(("a",) * size) == (("a",) * 3 if size == 2 else None)
    assert any(
        d.code == "verified-preparation" and d.message == str(NORMALIZE_EVALUATION.definition)
        for d in request.diagnostics
    )


def machine(domain: FiniteSymbols[str], rule: ConfigRule) -> RegisterMachine[str]:
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        x = b.field("x")
        doubled = b.expression(cast(OpSchema[int], rule.schema), x)
        b.transition(source=q, target=q, guard=b.less(x, b.integer(3)), updates={"x": doubled})
        # This constant expression also exercises extension-aware folding.
        terminal = b.equal(x, b.expression(cast(OpSchema[int], rule.schema), b.integer(2)))
        return b.finish(accept=terminal)


def test_external_config_rules_share_analysis_simplification_and_native_lowering() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = double_rule(domain.context)
    source = machine(domain, rule)
    assert isinstance(check(source, FINITE_REACHABLE), Unknown)
    registry = Checkers()
    install(registry, trust=ConfigTrust(abstract=(rule,)))
    proof = registry.evaluate(source, FINITE_REACHABLE, Evaluation())
    assert isinstance(proof, Proven) and proof.evidence.assumptions
    normalized = normalize(source.ir)
    optimized = simplify(source.ir)
    for size in range(5):
        word = ("a",) * size
        expected = size == 2
        assert source.reference_accepts(word) == source.accepts(word) == expected
        for ir in (normalized, optimized):
            wrapper = RegisterMachine(domain, ("x",), ir)
            assert wrapper.reference_accepts(word) == wrapper.accepts(word) == expected
    relation = Evaluation().snapshot(normalized).body.relation
    assert isinstance(relation, RegisterRelation)
    assert not relation.program.expressions
    assert all(op.definition != DOUBLE for op in relation.program.region.operations)
    folded = Evaluation().snapshot(optimized).body.relation
    assert isinstance(folded, RegisterRelation)
    assert sum(op.definition == DOUBLE for op in folded.program.region.operations) == 1


def test_reference_execution_is_independent_of_analysis_and_native_expansion() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = double_rule(domain.context)
    no_analysis = machine(domain, replace(rule, abstract=None))
    assert isinstance(check(no_analysis, FINITE_REACHABLE), Unknown)
    assert no_analysis.accepts(("a", "a"))
    no_expansion = machine(domain, replace(rule, normalize=None))
    assert no_expansion.reference_accepts(("a", "a"))
    assert no_expansion.accepts(("a", "a"))
    with pytest.raises(MissingImplementation, match="normalization"):
        Evaluation().snapshot(normalize(no_expansion.ir))
    with RegisterMachine.builder(input_domain=domain, fields=("x",)) as builder:
        with pytest.raises(ConstructionError, match="registered semantics"):
            builder.expression(rule.schema, builder.field("x"))


def test_config_declarations_do_not_require_an_interpreter_or_normalizer() -> None:
    domain = FiniteSymbols[str](("a",))
    implemented = double_rule(domain.context)
    declaration = ConfigRule(implemented.schema, total=True)
    source = machine(domain, declaration)
    assert isinstance(check(source, FiniteControl), Proven)
    assert isinstance(check(source, FINITE_REACHABLE), Unknown)
    original = Evaluation().snapshot(source)
    for subject in (source, replace(source, ir=simplify(source.ir))):
        with pytest.raises(MissingImplementation, match="evaluation rule"):
            subject.reference_accepts(())
    pending = normalize(source.ir)
    with pytest.raises(MissingImplementation, match="normalization rule"):
        Evaluation().snapshot(pending)
    assert not pending.reference.cached and Evaluation().snapshot(source) is original

    # A trusted abstract interpretation can establish bounds without an interpreter.
    abstract = replace(implemented, evaluate=None, normalize=None)
    analyzed = machine(domain, abstract)
    checks = Checkers()
    install(checks, trust=ConfigTrust(abstract=(abstract,)))
    assert isinstance(checks.evaluate(analyzed, FINITE_REACHABLE, Evaluation()), Proven)
    with pytest.raises(MissingImplementation, match="evaluation rule"):
        analyzed.reference_accepts(())

    # A macro-only definition can compile without inventing a reference evaluator.
    macro = machine(domain, replace(implemented, evaluate=None, abstract=None))
    with pytest.raises(MissingImplementation, match="evaluation rule"):
        macro.reference_accepts(())
    normalized = replace(macro, ir=normalize(macro.ir))
    for size in range(5):
        word = ("a",) * size
        assert macro.accepts(word) == normalized.reference_accepts(word) == (size == 2)


def test_normalization_accounts_for_copy_allocation_and_publication() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = double_rule(domain.context)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        value, zero = b.field("x"), b.integer(0)
        yes = b.equal(zero, zero)
        for _ in range(2000):
            value = b.add(value, zero)
        doubled = b.expression(cast(OpSchema[int], rule.schema), value)
        b.transition(source=q, target=q, guard=yes, updates={"x": doubled})
        source = b.finish(accept=yes)
    plan = normalize(source.ir)
    original = Evaluation().snapshot(source.ir)
    with pytest.raises(ResourceLimit, match="bytes"):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(plan)
    assert not plan.reference.cached
    partial = Evaluation(ResourceBudget(max_bytes=4096))
    with pytest.raises(ResourceLimit):
        partial.snapshot(plan)
    assert 0 < partial.usage.bytes <= 4096 and partial.usage.operations > 0
    assert Evaluation().snapshot(source.ir) is original
    request = Evaluation()
    result = request.snapshot(plan)
    assert isinstance(result.body.relation, RegisterRelation)
    assert len(result.body.relation.program.region.operations) == 2004
    assert request.usage.bytes > 2004 * 64


def test_rewriter_allocation_failure_closes_draft_and_does_not_publish() -> None:
    from naughtynodes.machine.config import ADD, expression_schemas

    domain = FiniteSymbols[str](("a",))
    source = machine(domain, double_rule(domain.context))
    relation = Evaluation().snapshot(source.ir).body.relation
    assert isinstance(relation, RegisterRelation)
    original = relation.program.region.operations
    request = Evaluation(ResourceBudget(max_bytes=8192))
    with RegionRewriter(relation.program.region, request) as rw:
        value = relation.program.region.value(relation.program.rules[0].updates[0].index)
        with pytest.raises(ResourceLimit):
            for _ in range(1000):
                value = rw.op(expression_schemas(domain.context)[ADD], value, value)
        with pytest.raises(ConstructionError, match="closed"):
            rw.commit(value)
    assert relation.program.region.operations is original and request.usage.bytes > 0


def test_generated_config_macros_are_normalized_and_cycles_are_rejected() -> None:
    domain = FiniteSymbols[str](("a",))
    double = double_rule(domain.context)
    schema = replace(double.schema, definition=DefinitionKey("tests", "quadruple"))

    def expand(
        rw: RegionRewriter, args: tuple[Value[object], ...], attributes: Attributes, evaluation: Evaluation
    ) -> Value[object]:
        return rw.op(double.schema, rw.op(double.schema, args[0]))

    quadruple = ConfigRule(schema, lambda args, _attrs, _e: 4 * cast(int, args[0]), normalize=expand)
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(double, quadruple)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        x = b.field("x")
        b.transition(
            source=q,
            target=q,
            guard=b.less(x, b.integer(3)),
            updates={
                "x": b.expression(cast(OpSchema[int], schema), x),
            },
        )
        source = b.finish(accept=b.equal(x, b.integer(4)))
    assert source.accepts(("a",)) == source.reference_accepts(("a",)) is True
    original = Evaluation().snapshot(source).body.relation
    assert isinstance(original, RegisterRelation)
    partial_form = normalize_relation(
        original,
        Evaluation(),
        legal=frozenset(expression_schemas(domain.context)) | {DOUBLE},
    )
    assert tuple(rule.schema.definition for rule in partial_form.program.expressions) == (DOUBLE,)
    assert all(op.definition != schema.definition for op in partial_form.program.region.operations)
    plan = normalize(source.ir)
    partial = Evaluation(ResourceBudget(max_operations=90))
    with pytest.raises(ResourceLimit):
        partial.snapshot(plan)
    assert partial.usage.operations > 0 and partial.usage.bytes > 0 and not plan.reference.cached
    relation = Evaluation().snapshot(plan).body.relation
    assert isinstance(relation, RegisterRelation) and not relation.program.expressions

    def circular(
        rw: RegionRewriter, args: tuple[Value[object], ...], attrs: Attributes, evaluation: Evaluation
    ) -> Value[object]:
        return rw.op(double.schema, args[0])

    invalid = machine(domain, replace(double, normalize=circular))
    pending = normalize(invalid.ir)
    with pytest.raises(MissingImplementation, match="Cyclic normalization"):
        Evaluation().snapshot(pending)
    assert not pending.reference.cached
    assert invalid.reference_accepts(("a", "a"))


@pytest.mark.parametrize("direction", (-1, 1))
def test_recursive_macro_attributes_distinguish_progress_from_cycles(direction: int) -> None:
    domain = FiniteSymbols(("a",))
    add = expression_schemas(domain.context)[ADD]
    schema = OpSchema(
        DefinitionKey("tests", "repeat-add"), (add.result,), add.result, stage=add.stage, attributes=(("n", int),)
    )

    def expand(
        rw: RegionRewriter, args: tuple[Value[object], ...], attrs: Attributes, evaluation: Evaluation
    ) -> Value[object]:
        n = cast(int, attrs[0][1])
        evaluation.consume(operations=1)
        return args[0] if n == 0 else rw.op(add, args[0], rw.op(schema, args[0], attributes=(("n", n + direction),)))

    rule = ConfigRule(
        schema, lambda args, attrs, _e: (cast(int, attrs[0][1]) + 1) * cast(int, args[0]), normalize=expand
    )
    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        x = b.field("x")
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"x": b.expression(cast(OpSchema[int], schema), x, attributes=(("n", 2),))},
        )
        source = b.finish(accept=b.equal(x, b.integer(3)))
    assert source.reference_accepts(("a",))
    plan = normalize(source.ir)
    request = Evaluation(ResourceBudget(max_operations=3000))
    if direction < 0:
        request.snapshot(plan)
        assert RegisterMachine(domain, ("x",), plan).accepts(("a",))
    else:
        with pytest.raises(ResourceLimit):
            request.snapshot(plan)
        assert not plan.reference.cached and request.usage.bytes > 0
