"""Construction rejects invalid scopes and domains before publishing IR."""

from dataclasses import FrozenInstanceError, dataclass, field, replace
from typing import assert_type, cast

import pytest

from naughtynodes._native import AcceptorDraft
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE as ALGEBRAIC
from naughtynodes.algebraic.repr import Expression
from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContextMismatch, ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import (
    Attribute,
    OpRecord,
    OpSchema,
    Region,
    RegionBuilder,
    Snapshot,
    Stage,
    Transaction,
    Value,
)
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import OwnedStorage
from naughtynodes.machine.repr import STAGE, FiniteRelation
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Evidence
from naughtynodes.semantics.acceptance import acceptor_schema


@pytest.mark.parametrize("kind", (Snapshot, OwnedStorage, Type, Value, OpRecord, Region, Evidence))
def test_issued_values_cannot_regenerate_a_public_dataclass_constructor(kind: type[object]) -> None:
    with pytest.raises(ContractError):
        kind()
    # Decorating a subclass used to regenerate __init__ from the inherited
    # fields, bypassing both the transaction and the storage publication checks.
    with pytest.raises(ContractError, match="issued value"):
        dataclass(frozen=True, slots=True)(type("Unpublished", (kind,), {}))


def test_algebraic_publication_requires_a_defined_root_in_its_region(alphabet: FiniteSymbols[str]) -> None:
    builder = RegionBuilder(alphabet.context, ALGEBRAIC)
    root = builder.emit(language_ops(alphabet.type).epsilon)
    region = builder.finish()
    schema = acceptor_schema(alphabet.type)

    @dataclass(frozen=True, slots=True)
    class Root:
        owner: object
        index: int
        type: Type[Expression]

    # Matching owner and semantic type alone do not establish a declared value.
    for index in (root.index, 100):
        lookalike = cast(Value[Expression], cast(object, Root(region.owner, index, root.type)))
        with pytest.raises(ConstructionError, match="issued Value"):
            AlgebraicIR.from_region(region, lookalike, schema)
    with pytest.raises(ConstructionError, match="Unknown region value"):
        region.value(100)
    other = RegionBuilder(alphabet.context, ALGEBRAIC)
    foreign = other.emit(language_ops(alphabet.type).epsilon)
    with pytest.raises(ConstructionError, match="another region"):
        AlgebraicIR.from_region(region, foreign, schema)
    restored = cast(Value[Expression], region.value(root.index))
    assert Evaluation().snapshot(AlgebraicIR.from_region(region, restored, schema)).body.root == root


def test_declaration_boundaries_reject_mutable_containers_before_publication() -> None:
    context = Context()
    integer = context.intern_type(DefinitionKey("tests", "immutable-integer"), int)
    key = DefinitionKey("tests", "parameterized")
    parameters: list[Type[object]] = []
    with pytest.raises(ContractError, match="immutable tuple"):
        context.intern_type(key, int, parameters=cast(tuple[Type[object], ...], parameters))
    published = context.intern_type(key, int, parameters=tuple(parameters))
    parameters.append(integer)
    assert published.parameters == ()
    assert published == context.intern_type(key, int)
    assert published != context.intern_type(key, int, parameters=(integer,))

    with pytest.raises(ContractError, match="immutable tuple"):
        OpSchema(key, cast(tuple[Type[object], ...], parameters), integer, stage=STAGE)
    for attributes in ([("value", int)], (["value", int],)):
        with pytest.raises(ContractError, match="immutable"):
            OpSchema(key, (), integer, stage=STAGE, attributes=cast(tuple[tuple[str, type[object]], ...], attributes))

    class MutableInteger(int):
        pass

    schema = OpSchema(key, (), integer, stage=STAGE, attributes=(("value", tuple),))
    builder = RegionBuilder(context, STAGE)
    with pytest.raises(ConstructionError, match="immutable"):
        builder.emit(schema, attributes=(("value", (MutableInteger(1),)),))
    original = builder.emit(schema, attributes=(("value", (1,)),))
    region = builder.finish()
    assert region.value(original.index).type == integer


def test_stage_publication_obligations_cannot_be_replaced_by_transaction_checks() -> None:
    from naughtynodes.capture import STAGE as CAPTURE_STAGE
    from naughtynodes.capture import CaptureBody, CaptureEdge
    from naughtynodes.foundation import ResourceBudget
    from naughtynodes.foundation.diagnostics import ResourceLimit

    domain = FiniteSymbols[str](("a",))
    groups = FiniteSymbols[str]((), context=domain.context)
    bad = CaptureBody(domain.type, groups.type, ((CaptureEdge(0, 99),),), ((),), 0)
    transaction = Transaction[CaptureBody](domain.context, CAPTURE_STAGE, lambda _: None)
    request = Evaluation()
    with pytest.raises(ContractError, match="edge"):
        transaction.commit(bad, evaluation=request)
    assert request.usage.operations > 0
    good = replace(bad, rows=((CaptureEdge(0, 0),),))
    failed = Evaluation(ResourceBudget(max_bytes=0))
    with pytest.raises(ResourceLimit):
        transaction.commit(good, evaluation=failed)
    snapshot = transaction.commit(good, evaluation=Evaluation())
    assert snapshot.body.match((0,), Evaluation()) is not None
    with pytest.raises(ContractError, match="another context"):
        Transaction[CaptureBody](Context(), CAPTURE_STAGE, lambda _: None).commit(good)
    # A lookalike stage cannot impersonate the validated publication contract.
    assert Stage(CAPTURE_STAGE.definition, CaptureBody) != CAPTURE_STAGE

    class MutableBody:
        pass

    mutable = Stage(DefinitionKey("tests", "mutable-body"), MutableBody)
    with pytest.raises(ContractError, match="Mutable"):
        Transaction[MutableBody](domain.context, mutable, lambda _: None).commit(MutableBody())


@pytest.mark.parametrize("kind", ("mutable-edge", "derived-edge", "derived-mark"))
def test_capture_publication_seals_nested_records_and_can_retry_after_rejection(kind: str) -> None:
    from naughtynodes.capture import STAGE as CAPTURE_STAGE
    from naughtynodes.capture import BoundaryMark, CaptureBody, CaptureEdge, CaptureIR
    from naughtynodes.foundation.evaluation import Ref
    from naughtynodes.models import CaptureMatcher

    @dataclass(frozen=True, slots=True)
    class RedirectableEdge(CaptureEdge):
        targets: list[int] = field(kw_only=True)

        def __getattribute__(self, name: str) -> object:
            if name == "target":
                return cast(list[int], object.__getattribute__(self, "targets"))[0]
            return cast(object, object.__getattribute__(self, name))

    @dataclass(frozen=True, slots=True)
    class DerivedEdge(CaptureEdge):
        pass

    @dataclass(frozen=True, slots=True)
    class DerivedMark(BoundaryMark):
        pass

    domain = FiniteSymbols[str](("a",))
    groups = FiniteSymbols[str](("g",), context=domain.context)
    begin, end = BoundaryMark(groups.type, 0, False), BoundaryMark(groups.type, 0, True)
    edge = CaptureEdge(0, 1, (begin,))
    good = CaptureBody(domain.type, groups.type, ((edge,), ()), (None, (end,)), 0)
    mutable = RedirectableEdge(0, 1, (begin,), targets=[1])
    bad_edge = (
        mutable
        if kind == "mutable-edge"
        else DerivedEdge(0, 1, (begin,))
        if kind == "derived-edge"
        else CaptureEdge(0, 1, (DerivedMark(groups.type, 0, False),))
    )
    accepted: list[CaptureBody] = []
    transaction = Transaction[CaptureBody](domain.context, CAPTURE_STAGE, accepted.append)
    request = Evaluation()
    with pytest.raises(ContractError):
        transaction.commit(replace(good, rows=((bad_edge,), ())), evaluation=request)
    assert not accepted and request.usage.operations > 0 and request.usage.bytes > 0
    snapshot = transaction.commit(good, evaluation=request)
    source = CaptureMatcher(
        domain, CaptureIR(Ref.ready(domain.context, CAPTURE_STAGE, snapshot, lambda _: None), domain.type, groups.type)
    )
    expected = source.match(("a",))
    assert expected is not None
    mutable.targets[0] = 0
    assert source.reference_match(("a",)) == source.match(("a",)) == expected
    assert request.snapshot(source.ir) is snapshot


def test_stage_rejects_derived_bodies_before_publication(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.encoded.lowering.from_machine import lower
    from naughtynodes.encoded.repr import STAGE as ENCODED
    from naughtynodes.encoded.repr import EncodedBody, EncodedIR

    body = Evaluation().snapshot(lower(acceptor.ir)).body

    @dataclass(frozen=True, slots=True)
    class SwitchBody(EncodedBody):
        choices: list[object] = field(default_factory=list[object])

        @property
        def data(self) -> object:
            return self.choices[0]

    choices = [body.data]
    derived = SwitchBody(body.storage, choices=choices)
    validated: list[EncodedBody] = []
    transaction = Transaction[EncodedBody](acceptor.context, ENCODED, validated.append)
    with pytest.raises(ContractError, match="exactly.*EncodedBody"):
        transaction.commit(derived)
    with pytest.raises(ContractError, match="exactly.*EncodedBody"):
        EncodedIR.from_body(derived)
    assert not validated
    # Rejected data cannot become a snapshot or invalidate evidence on an owner.
    published = transaction.commit(body)
    choices[0] = object()
    assert published.body is body and published.body.data is body.storage.payload


def test_distinct_body_representations_have_their_own_publication_contract() -> None:
    @dataclass(frozen=True, slots=True)
    class Body:
        value: int

    @dataclass(frozen=True, slots=True)
    class Extended(Body):
        label: str

    original = Stage(DefinitionKey("tests", "original-body"), Body)
    extended = Stage(DefinitionKey("tests", "extended-body"), Extended)
    context, value = Context(), Extended(1, "one")
    with pytest.raises(ContractError, match="exactly.*Body"):
        Transaction[Body](context, original, lambda _: None).commit(value)
    assert Transaction[Extended](context, extended, lambda _: None).commit(value).body is value


def test_builder_snapshot_and_generated_native_types(acceptor: ExistentialAcceptor[str]) -> None:
    assert_type(acceptor, ExistentialAcceptor[str])
    snapshot = Evaluation().snapshot(acceptor)
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation)
    assert_type(relation.storage.cardinality, int | None)
    assert relation.storage.cardinality == 1
    assert relation.storage.accepting(0).accepted
    assert [(edge.source, edge.input, edge.target) for edge in acceptor.transitions(0)] == [(0, 0, 0), (0, 1, 0)]
    with pytest.raises(FrozenInstanceError):
        setattr(snapshot, "body", None)
    incompatible = replace(snapshot.body.schema, output=snapshot.body.schema.input)
    with pytest.raises(ContractError, match="finite Boolean acceptor semantics"):
        FiniteRelation(incompatible, relation.storage)


def test_builder_ownership_is_enforced_in_native_code(alphabet: FiniteSymbols[str]) -> None:
    first = AcceptorDraft(alphabet.context.native, alphabet.type.identity)
    second = AcceptorDraft(alphabet.context.native, alphabet.type.identity)
    state = first.state()
    other_state = second.state()
    with pytest.raises(ValueError, match="different builder"):
        first.transition(state, first.symbol(0), other_state)
    first.set_initial(state)
    storage = first.finish()
    first.close()
    assert storage.state_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        first.state()
    with pytest.raises(ValueError, match="Unknown state"):
        storage.transitions(1)


def test_native_rejects_foreign_context_and_domain_symbols(alphabet: FiniteSymbols[str]) -> None:
    draft = AcceptorDraft(alphabet.context.native, alphabet.type.identity)
    state = draft.state()
    for context in (alphabet.context, Context()):
        foreign = FiniteSymbols(["0", "1"], context=context)
        foreign_draft = AcceptorDraft(context.native, foreign.type.identity)
        with pytest.raises(ValueError, match="different domain or context"):
            draft.transition(state, foreign_draft.symbol(0), state)


def test_builder_commit_and_abort(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
        state = builder.state()
        with pytest.raises(ValueError, match="initial state"):
            builder.finish()
        builder.set_initial(state)
        machine = builder.finish()
        with pytest.raises(ConstructionError, match="closed"):
            builder.state()
    assert list(machine.transitions(0)) == []
    aborted = ExistentialAcceptor.builder(input_domain=alphabet)
    with pytest.raises(RuntimeError, match="abort"):
        with aborted:
            aborted.state()
            raise RuntimeError("abort")
    with pytest.raises(ConstructionError):
        aborted.finish()


def test_surface_rejects_symbols_outside_domain(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
        with pytest.raises(ContractError, match="outside"):
            builder.symbol("x")
        foreign = FiniteSymbols(["0", "1"], context=alphabet.context)
        with ExistentialAcceptor.builder(input_domain=foreign) as other:
            state = builder.state()
            with pytest.raises(ContractError, match="different input domain"):
                builder.transition(source=state, input=other.symbol("0"), target=state)


def test_region_values_are_typed_and_scoped() -> None:
    context = Context()
    integers = context.intern_type(DefinitionKey("tests", "integer"), int)
    boolean = context.intern_type(DefinitionKey("tests", "boolean"), bool)
    assert integers == context.intern_type(DefinitionKey("tests", "integer"), int)
    schema = OpSchema(DefinitionKey("tests", "less"), (integers, integers), boolean, stage=STAGE)
    builder = RegionBuilder(context, STAGE)
    first = builder.argument(integers)
    second = builder.argument(integers)
    predicate = builder.emit(schema, first, second)
    assert_type(predicate, Value[bool])
    with pytest.raises(ContractError, match="arity"):
        builder.emit(schema, first)
    with pytest.raises(ContractError, match="Operand type"):
        builder.emit(schema, first, predicate)
    with pytest.raises(ConstructionError, match="another region"):
        builder.emit(schema, first, RegionBuilder(context, STAGE).argument(integers))
    invalid_attributes = cast(tuple[tuple[str, Attribute], ...], (("mutable", []),))
    with pytest.raises(ConstructionError, match="immutable"):
        builder.emit(schema, first, second, attributes=invalid_attributes)
    region = builder.finish()
    assert len(region.operations) == 1
    assert region.schemas == (schema,)
    with pytest.raises(ConstructionError):
        builder.argument(integers)
    with pytest.raises(ContextMismatch):
        RegionBuilder(Context(), STAGE).argument(integers)


def test_failed_transaction_does_not_publish_or_poison_retry() -> None:
    def validate(value: int) -> None:
        if value < 0:
            raise ConstructionError("negative")

    transaction = Transaction(Context(), Stage(DefinitionKey("tests", "integer-ir"), int), validate)
    with pytest.raises(ConstructionError):
        transaction.commit(-1)
    assert transaction.commit(1).body == 1
    with pytest.raises(ConstructionError):
        transaction.commit(2)
    with pytest.raises(ConstructionError):
        Snapshot[int]()
    with pytest.raises(ConstructionError):
        Value[int]()
    with pytest.raises(ConstructionError):
        Region()
    with pytest.raises(ContractError):
        Type[int]()
    with pytest.raises(ContractError, match="MachineBody"):
        Transaction[int](Context(), STAGE, lambda _: None).commit(1)


def test_native_type_identity_preserves_definition_key_components() -> None:
    context = Context()
    left = DefinitionKey("example.component", "type")
    right = DefinitionKey("example", "component.type")
    assert str(left) == str(right)
    assert context.intern_type(left, int).identity != context.intern_type(right, int).identity
