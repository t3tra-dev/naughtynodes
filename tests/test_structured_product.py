"""Boolean cursors reuse typed config execution without implying finite enumeration."""

from dataclasses import dataclass
from itertools import product as words
from typing import cast

import pytest
from nn_demo.stack_fields import StackExpressions
from tests.test_config_product import counter, cutoff

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word, word_type
from naughtynodes.automata import determinize, minimize, product
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lowering.from_registers import lower
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.cleanup import closing
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit, Undefined
from naughtynodes.foundation.ir import Attributes
from naughtynodes.machine.config import AbstractValue, ConfigField, ConfigRule, ValueEncoding, expression_types
from naughtynodes.machine.labels import FINITE_ENUMERATION, FINITE_SOURCE
from naughtynodes.machine.opt import finite_table
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import ExistentialAcceptor, RegisterMachine
from naughtynodes.properties import Checkers, FiniteConfigurations, Proven, Scope, Unknown
from naughtynodes.standard import acceptance
from naughtynodes.transition import Selection


def buffered(domain: FiniteSymbols[str], *, extension: bool = False) -> RegisterMachine[str]:
    ops = StackExpressions(domain.type)
    field = ConfigField("buffer", word_type(domain.type))
    with RegisterMachine.builder(input_domain=domain, fields=(field,), expressions=ops.rules if extension else ()) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()),))
        b.set_final(q)
        old, event = b.field(field), b.input_value(at_end=domain.symbols[0])
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"buffer": b.expression(ops.push, event, old) if extension else b.concat(old, b.singleton(event))},
        )
        return b.finish(accept=b.expression(ops.nonempty, old) if extension else b.boolean(True))


@pytest.mark.parametrize("extension", (False, True))
def test_unbounded_words_and_total_external_ops_share_demand_product(extension: bool) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    source = buffered(domain, extension=extension)
    original = Evaluation().snapshot(source)
    assert FINITE_SOURCE.resolve(original) is not None
    assert FINITE_ENUMERATION.resolve(original) is None
    combined = product(source, counter(domain))
    assert not combined.ir.reference.cached
    for length in range(4):
        for word in words(domain.symbols, repeat=length):
            request = Evaluation(ResourceBudget(max_states=100))
            assert (
                combined.accepts(word, evaluation=request)
                == source.reference_accepts(word)
                == (not extension or bool(word))
            )
            assert request.usage.states < 100
    checks = acceptance(checkers=Checkers()).checkers
    for scope in (Scope.ALL_CONFIGS, Scope.REACHABLE):
        claim = FiniteConfigurations.within(scope)
        assert isinstance(checks.evaluate(source, claim, Evaluation()), Unknown)
        limited = Evaluation(ResourceBudget(max_states=20))
        assert isinstance(checks.evaluate(combined, claim, limited), Unknown)
    assert Evaluation().snapshot(source) is original


def test_finite_product_closure_enables_existing_optimizations_and_encoded_lowering() -> None:
    domain = FiniteSymbols[str](("a",))
    source = buffered(domain)
    combined = product(source, cutoff(domain, 3))
    runtime = acceptance(checkers=Checkers())
    request = Evaluation(ResourceBudget(max_states=100))
    snapshot = request.snapshot(combined)
    claim = FiniteConfigurations.within(Scope.REACHABLE)
    proof = runtime.checkers.evaluate(combined, claim, request)
    assert isinstance(proof, Proven)
    proof.evidence.verify(snapshot, claim)
    assert isinstance(runtime.checkers.evaluate(combined, FiniteConfigurations, request), Unknown)
    graph, finals = FINITE_ENUMERATION.require(snapshot).read(request)
    assert graph.scope is Scope.REACHABLE and len(graph.rows) == 4 and finals == frozenset({3})
    explicit = ExistentialAcceptor(domain, finite_table(combined.ir))
    optimized = minimize(determinize(combined))
    Evaluation().snapshot(Compiler().lower(combined, to=EncodedIR))
    for length in range(6):
        word = ("a",) * length
        assert combined.accepts(word) == explicit.accepts(word) == optimized.accepts(word) == (length == 3)
    # A word-valued config does not acquire a scalar instruction representation.
    direct = lower(source.ir)
    with pytest.raises(MissingImplementation, match="scalar"):
        Evaluation().snapshot(direct)
    assert not direct.reference.cached


@pytest.mark.parametrize("selection", (Selection.EXISTENTIAL, Selection.PRIORITY))
def test_mixed_fields_prove_natural_update_closure_separately_from_word_totality(selection: Selection) -> None:
    domain = FiniteSymbols[str](("a",))
    buffer = ConfigField("buffer", word_type(domain.type))
    with RegisterMachine.builder(input_domain=domain, fields=(buffer, "remaining"), selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()), 2))
        b.set_final(q)
        remaining = b.field("remaining")
        b.transition(
            source=q,
            target=q,
            guard=b.less(b.integer(0), remaining),
            updates={
                "buffer": b.concat(b.field(buffer), b.singleton(b.symbol_value("a"))),
                "remaining": b.subtract(remaining, b.integer(1)),
            },
        )
        source = b.finish(accept=b.equal(remaining, b.integer(0)))
    combined = product(source, counter(domain))
    for length in range(5):
        word = ("a",) * length
        assert combined.accepts(word) == source.reference_accepts(word) == (length == 2)


@pytest.mark.parametrize("location", ("guard", "update", "terminal"))
def test_partial_demanded_extensions_do_not_claim_total_boolean_semantics(location: str) -> None:
    domain = FiniteSymbols[str](("a",))
    field = ConfigField("buffer", word_type(domain.type))
    boolean = expression_types(domain.context)[1]
    schema = OpSchema(
        DefinitionKey("tests.structured-product", location),
        (field.type,),
        field.type if location == "update" else boolean,
        stage=STAGE,
    )
    rule = ConfigRule(schema, lambda a, _attrs, _e: a[0] if location == "update" else True)
    with RegisterMachine.builder(input_domain=domain, fields=(field,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()),))
        b.set_final(q)
        value = b.expression(schema, b.field(field))
        b.transition(
            source=q,
            target=q,
            guard=cast(Value[bool], value) if location == "guard" else b.boolean(True),
            updates={"buffer": value if location == "update" else b.field(field)},
        )
        source = b.finish(accept=cast(Value[bool], value) if location == "terminal" else b.boolean(True))
    assert source.reference_accepts(("a",))
    provider = FINITE_SOURCE.require(Evaluation().snapshot(source))
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="total"):
        provider.open(request)
    assert request.usage.operations > 0 and request.usage.bytes > 0


@pytest.mark.parametrize("invalid_type", (False, True))
def test_broken_total_extension_is_a_contract_failure_in_product(invalid_type: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    field = ConfigField("buffer", word_type(domain.type))
    schema = OpSchema(DefinitionKey("tests.structured-product", "broken"), (field.type,), field.type, stage=STAGE)

    def compute(_args: tuple[object, ...], _attrs: Attributes, evaluation: Evaluation) -> object:
        evaluation.consume(operations=3, bytes=16)
        if invalid_type:
            return 0
        raise Undefined("Broken total word operation.")

    with RegisterMachine.builder(
        input_domain=domain, fields=(field,), expressions=(ConfigRule(schema, compute, total=True),)
    ) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()),))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"buffer": b.expression(schema, b.field(field))},
        )
        source = b.finish(accept=b.boolean(True))
    combined = product(source, counter(domain))
    for run in (source.reference_accepts, combined.accepts):
        request = Evaluation()
        with pytest.raises(ContractError):
            run(("a",), evaluation=request)
        assert request.usage.operations > 0 and request.usage.bytes > 0


@pytest.mark.parametrize("extension", ("none", "guard", "update"))
def test_totality_does_not_authorize_an_extension_abstract_rule_or_negative_updates(extension: str) -> None:
    domain = FiniteSymbols[str](("a",))
    field = ConfigField("buffer", word_type(domain.type))
    integer, boolean = expression_types(domain.context)
    schema = OpSchema(
        DefinitionKey("tests.structured-product", "untrusted"),
        (),
        boolean if extension == "guard" else integer,
        stage=STAGE,
    )

    def untrusted(_args: tuple[AbstractValue, ...], _attrs: Attributes, _e: Evaluation) -> AbstractValue:
        pytest.fail("Execution totality does not grant trust to an abstract rule.")

    rule = ConfigRule(schema, lambda _a, _attrs, _e: True if extension == "guard" else -1, untrusted, total=True)
    with RegisterMachine.builder(
        input_domain=domain, fields=(field, "x"), expressions=() if extension == "none" else (rule,)
    ) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()), 0))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=cast(Value[bool], b.expression(schema)) if extension == "guard" else b.boolean(True),
            updates={
                "buffer": b.field(field),
                "x": b.expression(schema) if extension == "update" else b.subtract(b.field("x"), b.integer(1)),
            },
        )
        source = b.finish(accept=b.boolean(True))
    provider = FINITE_SOURCE.require(Evaluation().snapshot(source))
    with pytest.raises(
        MissingImplementation, match="abstract rule" if extension == "update" else "total enabled updates"
    ):
        provider.open(Evaluation())


def test_total_opaque_guard_allows_updates_closed_over_the_entire_field_domain() -> None:
    domain = FiniteSymbols[str](("a",))
    ops = StackExpressions(domain.type)
    field = ConfigField("buffer", ops.type)
    with RegisterMachine.builder(input_domain=domain, fields=(field, "x"), expressions=ops.rules) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, (0,)), 0))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.expression(ops.nonempty, b.field(field)),
            updates={"buffer": b.field(field), "x": b.add(b.field("x"), b.integer(1))},
        )
        source = b.finish(accept=b.equal(b.field("x"), b.integer(2)))
    combined = product(source, counter(domain))
    for length in range(4):
        word = ("a",) * length
        assert combined.accepts(word) == source.reference_accepts(word) == (length == 2)


@dataclass(frozen=True, slots=True, eq=False)
class Alias:
    value: int


def test_structured_config_handles_use_the_declared_identity_to_close_cycles() -> None:
    domain = FiniteSymbols[str](("a",))
    kind = domain.context.intern_type(DefinitionKey("tests.structured-product", "alias"), Alias)
    schema = OpSchema(DefinitionKey("tests.structured-product", "refresh"), (kind,), kind, stage=STAGE)
    rule = ConfigRule(schema, lambda a, _attrs, _e: Alias(cast(Alias, a[0]).value), total=True)
    encoding = ValueEncoding(kind, lambda v, _e: type(v) is Alias, key=lambda v, _e: cast(Alias, v).value)
    field = ConfigField("alias", kind)
    with RegisterMachine.builder(input_domain=domain, fields=(field,), values=(encoding,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(Alias(7),))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"alias": b.expression(schema, b.field(field))})
        source = b.finish(accept=b.boolean(True))
    combined = product(source, source)
    request = Evaluation(ResourceBudget(max_states=30))
    graph, finals = FINITE_ENUMERATION.require(request.snapshot(combined)).read(request)
    assert len(graph.rows) == 1 and finals == frozenset({0})
    assert combined.accepts(("a",) * 10, budget=ResourceBudget(max_states=30))


def test_cursor_open_and_generation_share_resource_limits_and_can_retry() -> None:
    source = buffered(FiniteSymbols[str](("a",)))
    original = Evaluation().snapshot(source)
    provider = FINITE_SOURCE.require(original)
    with pytest.raises(ResourceLimit):
        provider.open(Evaluation(ResourceBudget(max_bytes=0)))
    request = Evaluation()
    cursor = provider.open(request)
    with closing(cursor, request):
        with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
            cursor.successors(cursor.initial)
        row = cursor.successors(cursor.initial)
        assert len(row) == 1 and cursor.accepting(row[0][1])
    with pytest.raises(ContractError, match="closed"):
        cursor.accepting(cursor.initial)
    assert Evaluation().snapshot(source) is original
