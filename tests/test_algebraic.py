"""Stage-owned operations, construction contracts, and language-preserving lowering."""

from dataclasses import replace
from itertools import product
from typing import assert_type, cast

import pytest

from naughtynodes import compiler
from naughtynodes._native import AcceptorDraft, AcceptorStorage, Context, StateHandle, SymbolHandle
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR, LanguageBuilder
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE, Expression, expression_type
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import Attribute, Attributes, OpRecord, OpSchema, RegionBuilder, Stage, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.lowering.from_algebraic import core as lowering
from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
from naughtynodes.machine.repr import FiniteRelation, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.targets.regexp.repr import STAGE as TARGET_STAGE


@pytest.mark.parametrize("foreign_stage", [MACHINE_STAGE, ENCODED_STAGE, TARGET_STAGE])
def test_operations_and_regions_cannot_cross_stages(alphabet: FiniteSymbols[str], foreign_stage: Stage) -> None:
    ops = language_ops(alphabet.type)
    foreign = RegionBuilder(alphabet.context, foreign_stage)
    with pytest.raises(ContractError, match="IR stage"):
        foreign.emit(ops.empty)
    root = foreign.argument(ops.empty.result)
    with pytest.raises(ContractError, match="algebraic region"):
        AlgebraicIR.from_region(foreign.finish(), root, acceptor_schema(alphabet.type))
    own = RegionBuilder(alphabet.context, STAGE)
    with pytest.raises(ContractError, match="IR stage"):
        own.emit(replace(ops.empty, stage=foreign_stage))
    with pytest.raises(AttributeError):
        setattr(own, "stage", foreign_stage)
    value = own.emit(ops.empty)
    ir = AlgebraicIR.from_region(own.finish(), value, acceptor_schema(alphabet.type))
    assert Evaluation().snapshot(ir).body.region.stage == STAGE


@pytest.mark.parametrize(
    "attributes",
    [(), (("index", 0), ("index", 1)), (("extra", 0),), (("index", "0"),), (("index", True),), (("index", -1),)],
)
def test_invalid_symbol_attributes_do_not_publish_nodes(alphabet: FiniteSymbols[str], attributes: Attributes) -> None:
    ops = language_ops(alphabet.type)
    builder = RegionBuilder(alphabet.context, STAGE)
    with pytest.raises(ContractError):
        builder.emit(ops.symbol, attributes=attributes)
    with pytest.raises(ContractError, match="outside"):
        builder.emit(ops.symbol, attributes=(("index", len(alphabet.symbols)),))
    value = builder.emit(ops.symbol, attributes=(("index", 0),))
    assert value.index == 0
    region = builder.finish()
    assert len(region.operations) == 1
    assert region.schemas == (ops.symbol,)


def test_attribute_declarations_and_schema_identity(alphabet: FiniteSymbols[str]) -> None:
    result = expression_type(acceptor_schema(alphabet.type))
    definition = DefinitionKey("tests", "tagged-expression")
    with pytest.raises(ContractError, match="distinct"):
        OpSchema(definition, (), result, stage=STAGE, attributes=(("tag", int), ("tag", str)))
    with pytest.raises(ContractError, match="immutable"):
        OpSchema(definition, (), result, stage=STAGE, attributes=(("tag", list),))
    schema = OpSchema(definition, (), result, stage=STAGE, attributes=(("name", str), ("index", int)))
    builder = RegionBuilder(alphabet.context, STAGE)
    builder.emit(schema, attributes=(("index", 1), ("name", "test")))
    with pytest.raises(ContractError, match="cannot change"):
        builder.emit(replace(schema, pure=False), attributes=(("name", "test"), ("index", 1)))
    assert builder.finish().operations[0].attributes == (("name", "test"), ("index", 1))
    with pytest.raises(ConstructionError, match="builder"):
        OpRecord()


def test_language_builder_scope_interning_commit_and_abort(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as first, LanguageBuilder(input_domain=alphabet) as other:
        symbol = first.symbol("0")
        assert_type(symbol, Value[Expression])
        assert symbol is first.symbol("0")
        with pytest.raises(ConstructionError, match="another region"):
            first.concat(symbol, other.symbol("0"))
        with pytest.raises(ConstructionError, match="another region"):
            first.finish(other.epsilon())
        with pytest.raises(ContractError, match="outside"):
            first.symbol("x")
        root = first.concat(symbol, symbol)
        assert root is first.concat(symbol, symbol)
        expression = first.finish(root)
        with pytest.raises(ConstructionError, match="closed"):
            first.symbol("0")
    assert len(Evaluation().snapshot(expression).body.region.operations) == 2
    with pytest.raises(ConstructionError, match="closed"):
        other.empty()


def test_expression_root_must_match_the_declared_semantics(alphabet: FiniteSymbols[str]) -> None:
    schema = acceptor_schema(alphabet.type)
    builder = RegionBuilder(alphabet.context, STAGE)
    boolean = alphabet.context.intern_type(DefinitionKey("tests", "boolean"), bool)
    wrong = builder.argument(boolean)
    with pytest.raises(ContractError, match="root type"):
        AlgebraicIR.from_region(builder.finish(), cast(Value[Expression], wrong), schema)
    builder = RegionBuilder(alphabet.context, STAGE)
    root = builder.emit(language_ops(alphabet.type).empty)
    changed = replace(schema, terminal=DefinitionKey("tests", "different-acceptance"))
    with pytest.raises(ContractError, match="root type"):
        AlgebraicIR.from_region(builder.finish(), root, changed)


def test_unknown_and_redefined_ops_are_not_silently_executed(alphabet: FiniteSymbols[str]) -> None:
    ops = language_ops(alphabet.type)
    unknown = replace(ops.empty, definition=DefinitionKey("tests", "extension"))
    redefined = replace(ops.symbol, attributes=(), constraint=None)
    for unsupported in (unknown, redefined):
        builder = RegionBuilder(alphabet.context, STAGE)
        root = builder.emit(unsupported)
        expression = AlgebraicIR.from_region(builder.finish(), root, acceptor_schema(alphabet.type))
        plan = compiler.lower(expression, to=MachineIR)
        with pytest.raises(MissingImplementation, match="Unsupported algebraic operation schema"):
            Evaluation().snapshot(plan)

    # A dead, pure extension can be dropped; a live unknown operation cannot.
    builder = RegionBuilder(alphabet.context, STAGE)
    builder.emit(unknown)
    root = builder.emit(ops.epsilon)
    expression = AlgebraicIR.from_region(builder.finish(), root, acceptor_schema(alphabet.type))
    assert ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR)).accepts(())


def test_shared_subexpression_uses_distinct_machine_fragments(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        symbol = b.symbol("0")
        expression = b.finish(b.concat(symbol, symbol))
    plan = compiler.lower(expression, to=MachineIR)
    for budget in (ResourceBudget(max_operations=0), ResourceBudget(max_states=3), ResourceBudget(max_transitions=2)):
        with pytest.raises(ResourceLimit):
            Evaluation(budget).snapshot(plan)
    snapshot = Evaluation(ResourceBudget(max_states=4, max_transitions=3)).snapshot(plan)
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation)
    assert relation.storage.cardinality == 4
    assert relation.storage.transition_count == 3
    machine = ExistentialAcceptor(alphabet, plan)
    assert [machine.accepts(tuple("0" * length)) for length in range(4)] == [False, False, True, False]
    assert Evaluation().snapshot(plan) is snapshot
    with pytest.raises(ResourceLimit, match="states"):
        Evaluation(ResourceBudget(max_states=3)).snapshot(plan)


def test_expansion_budget_precedes_native_allocation(
    alphabet: FiniteSymbols[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        root = b.symbol("0")
        for _ in range(40):
            root = b.concat(root, root)
        expression = b.finish(root)
    assert len(Evaluation().snapshot(expression).body.region.operations) == 41

    def unexpected_draft(context: Context, domain: int) -> AcceptorDraft:
        raise AssertionError("Expansion must be rejected before allocating a native draft.")

    monkeypatch.setattr(lowering, "AcceptorDraft", unexpected_draft)
    plan = compiler.lower(expression, to=MachineIR)
    with pytest.raises(ResourceLimit, match="states"):
        Evaluation(ResourceBudget(max_states=100)).snapshot(plan)
    with pytest.raises(ResourceLimit, match="state ID space"):
        Evaluation().snapshot(plan)


@pytest.mark.parametrize("shared,byte_limit", ((False, 512), (True, 4096)))
def test_lowering_bytes_budget_precedes_native_allocation(
    alphabet: FiniteSymbols[str], monkeypatch: pytest.MonkeyPatch, shared: bool, byte_limit: int
) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        symbol = root = b.symbol("0")
        for _ in range(8 if shared else 99):
            root = b.concat(root, root if shared else symbol)
        source = b.finish(root)

    def unexpected_draft(context: Context, domain: int) -> AcceptorDraft:
        raise AssertionError("Insufficient bytes must be detected before native construction.")

    monkeypatch.setattr(lowering, "AcceptorDraft", unexpected_draft)
    request = Evaluation()
    request.snapshot(source)
    before = request.usage
    plan = lowering.lower(source)
    with request.allowance(ResourceBudget(max_bytes=byte_limit)), pytest.raises(ResourceLimit, match="bytes"):
        request.snapshot(plan)
    assert request.usage.states == before.states
    assert request.usage.transitions == before.transitions
    assert request.usage.bytes - before.bytes <= byte_limit
    assert not plan.reference.cached


@pytest.mark.parametrize("stop", ("state", "edge", "finish"))
def test_interrupted_lowering_retains_construction_usage_and_can_retry(
    alphabet: FiniteSymbols[str], monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        symbol = root = b.symbol("0")
        for _ in range(9):
            root = b.concat(root, symbol)
        source = b.finish(root)
    # Measure the budget boundary of actual native calls, then interrupt before
    # one of those calls using an ordinary request limit, without replacing work.
    records: list[tuple[str, int]] = []
    request = Evaluation()
    request.snapshot(source)
    before = request.usage

    class TrackedDraft(AcceptorDraft):
        def state(self) -> StateHandle:
            value = super().state()
            records.append(("state", request.usage.operations - before.operations))
            return value

        def transition(self, source: StateHandle, input: SymbolHandle | None, target: StateHandle) -> None:
            super().transition(source, input, target)
            records.append(("edge", request.usage.operations - before.operations))

        def finish(self) -> AcceptorStorage:
            value = super().finish()
            records.append(("finish", request.usage.operations - before.operations))
            return value

        def close(self) -> None:
            records.append(("closed", request.usage.operations - before.operations))
            super().close()

    monkeypatch.setattr(lowering, "AcceptorDraft", TrackedDraft)
    request.snapshot(lowering.lower(source))
    stop_at = [operations for kind, operations in records if kind == stop][0 if stop == "finish" else 4] - 1
    records.clear()
    request = Evaluation()
    request.snapshot(source)
    before = request.usage
    plan = lowering.lower(source)
    with request.allowance(ResourceBudget(max_operations=stop_at)), pytest.raises(ResourceLimit):
        request.snapshot(plan)
    kinds = [kind for kind, _ in records]
    assert kinds[-1] == "closed" and "finish" not in kinds
    assert request.usage.states - before.states == kinds.count("state") > 0
    assert request.usage.transitions - before.transitions == kinds.count("edge") > 0
    assert request.usage.bytes > before.bytes and not plan.reference.cached
    # Retry starts from a new draft; no incomplete fragment became a cached IR.
    monkeypatch.setattr(lowering, "AcceptorDraft", AcceptorDraft)
    resumed = Evaluation()
    snapshot = resumed.snapshot(plan)
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation)
    assert resumed.usage.states == relation.storage.cardinality == 20
    assert resumed.usage.transitions == relation.storage.transition_count == 19
    complete = resumed.usage
    assert resumed.snapshot(plan) is snapshot and resumed.usage == complete
    fresh = Evaluation()
    fresh.snapshot(plan)
    assert fresh.usage.states == 20 and fresh.usage.transitions == 19


def test_all_language_atoms_preserve_acceptance(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        zero, one = b.symbol("0"), b.symbol("1")
        alphabet_star = b.star(b.union(zero, one))
        suffix = b.concat(zero, one)
        with_empty = b.union(b.empty(), b.concat(alphabet_star, suffix))
        expression = b.finish(b.concat(b.epsilon(), with_empty))
    machine = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    for length in range(6):
        for word in product(alphabet.symbols, repeat=length):
            assert machine.accepts(word) == (word[-2:] == ("0", "1"))


def test_empty_epsilon_and_nullable_star(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        empty = b.finish(b.empty())
    with LanguageBuilder(input_domain=alphabet) as b:
        epsilon = b.finish(b.epsilon())
    with LanguageBuilder(input_domain=alphabet) as b:
        nullable = b.finish(b.star(b.union(b.epsilon(), b.symbol("0"))))
    empty_machine = ExistentialAcceptor(alphabet, compiler.lower(empty, to=MachineIR))
    epsilon_machine = ExistentialAcceptor(alphabet, compiler.lower(epsilon, to=MachineIR))
    nullable_machine = ExistentialAcceptor(alphabet, compiler.lower(nullable, to=MachineIR))
    assert not empty_machine.accepts(())
    assert epsilon_machine.accepts(())
    assert not epsilon_machine.accepts(("0",))
    assert nullable_machine.accepts(())
    assert nullable_machine.accepts(("0", "0"))
    assert not nullable_machine.accepts(("1",))


def test_lowering_does_not_use_the_python_recursion_stack(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        root = b.epsilon()
        for _ in range(1500):
            root = b.star(root)
        expression = b.finish(root)
    snapshot = Evaluation().snapshot(compiler.lower(expression, to=MachineIR))
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation)
    assert relation.storage.cardinality == 3002


def test_mutable_attributes_still_fail_before_constraints(alphabet: FiniteSymbols[str]) -> None:
    builder = RegionBuilder(alphabet.context, STAGE)
    invalid = cast(tuple[tuple[str, Attribute], ...], (("index", []),))
    with pytest.raises(ConstructionError, match="immutable"):
        builder.emit(language_ops(alphabet.type).symbol, attributes=invalid)
