"""Storage publication and graph edits preserve ownership, scope, and atomic failure."""

from array import array
from collections.abc import Iterator
from dataclasses import FrozenInstanceError, dataclass, replace
from enum import Enum
from typing import cast
from uuid import uuid4

import pytest

from naughtynodes._native import AcceptorStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Transaction
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Ref, ResourceBudget
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import (
    OwnedStorage,
    Ownership,
    Resident,
    StorageContract,
    observe_immutable,
    require_immutable,
)
from naughtynodes.machine.analysis import Equivalent, equivalent, install_checkers
from naughtynodes.machine.opt import trim
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.machine.rewriting import MachineRewriter
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Checkers, Derivation, Deterministic, Premise, Proven, Unknown, check
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.transition import MachineSchema

LAYOUT = DefinitionKey("tests", "owned-native-view")


def validate_native(binding: LayoutBinding, payload: AcceptorStorage) -> None:
    schema, output = binding
    if (
        output is not None
        or payload.context_id != schema.input.context.identity
        or payload.domain_id != schema.input.identity
    ):
        raise ContractError("Native view has different semantic domains.")


NATIVE_VIEW = StorageContract(
    LAYOUT,
    AcceptorStorage,
    validate_native,
    lambda payload: (Resident((LAYOUT, payload.identity), payload.state_count, payload.transition_count or 0),),
    Ownership.SHARED_NATIVE,
)


def native_view(source: MachineIR) -> EncodedIR:
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation) and isinstance(relation.storage, AcceptorStorage)
    owner = NATIVE_VIEW.publish((source.schema, None), relation.storage, trusted_native=True)
    body = EncodedBody(owner)
    snapshot = Transaction[EncodedBody](source.context, ENCODED_STAGE, lambda _: None).commit(body)
    return EncodedIR(Ref.ready(source.context, ENCODED_STAGE, snapshot, lambda _: None), source.schema, LAYOUT)


def test_extension_native_ownership_layout_and_binding(acceptor: ExistentialAcceptor[str]) -> None:
    relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(relation, FiniteRelation) and isinstance(relation.storage, AcceptorStorage)
    with pytest.raises(ContractError, match="host authorization"):
        NATIVE_VIEW.publish((acceptor.ir.schema, None), relation.storage)
    target = native_view(acceptor.ir)
    evaluation = Evaluation()
    body = evaluation.snapshot(target).body
    assert body.data is relation.storage
    usage = evaluation.usage
    evaluation.snapshot(target)
    assert evaluation.usage == usage
    assert usage.states == relation.storage.cardinality
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=0)).snapshot(target)
    with pytest.raises(ContractError, match="layout"):
        Evaluation().snapshot(replace(target, layout=DefinitionKey("tests", "different-layout")))
    with pytest.raises(ContractError, match="domains"):
        foreign = acceptor_schema(FiniteSymbols[str](["x"]).type)
        NATIVE_VIEW.publish((foreign, None), relation.storage, trusted_native=True)


def test_machine_observes_structural_relation_data_without_a_resident_interface() -> None:
    @dataclass(frozen=True, slots=True)
    class Relation:
        schema: MachineSchema
        data: bytes

    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    small = MachineIR.from_relation(Relation(schema, bytes(1)))
    large = MachineIR.from_relation(Relation(schema, bytes(1_000_000)))
    small_request = Evaluation(ResourceBudget(max_bytes=16_384))
    small_request.snapshot(small)
    usage = small_request.usage
    small_request.snapshot(small)
    assert small_request.usage == usage
    assert usage.states == usage.transitions == 0
    limited = Evaluation(ResourceBudget(max_bytes=16_384))
    with pytest.raises(ResourceLimit, match="bytes"):
        limited.snapshot(large)
    assert 0 < limited.usage.bytes <= 16_384

    request = Evaluation()
    with request.allowance(ResourceBudget(max_bytes=16_384)), pytest.raises(ResourceLimit):
        request.snapshot(large)
    partial = request.usage.bytes
    request.snapshot(large)
    assert request.usage.bytes >= 1_000_000 + partial
    usage = request.usage
    request.snapshot(large)
    assert request.usage == usage
    # Completed snapshots must be observed again under each new request's limit.
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=16_384)).snapshot(large)


def test_machine_fallback_observes_owned_storage_and_preserves_shared_residents() -> None:
    @dataclass(frozen=True, slots=True)
    class Relation:
        schema: MachineSchema
        owners: tuple[OwnedStorage[None, bytes], ...]

    identity = uuid4()
    contract = StorageContract[None, bytes](
        DefinitionKey("tests", "relation-bytes"),
        bytes,
        lambda _binding, _payload: None,
        lambda payload: (Resident(identity, states=7, bytes=len(payload)),),
    )
    owner = contract.publish(None, bytes(1_000_000))
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    source = MachineIR.from_relation(Relation(schema, (owner, owner)))
    request = Evaluation(ResourceBudget(max_bytes=1_010_000, max_states=7))
    request.snapshot(source)
    assert request.usage.states == 7
    assert 1_000_000 <= request.usage.bytes <= 1_010_000
    usage = request.usage
    request.snapshot(source)
    assert request.usage == usage
    with pytest.raises(ResourceLimit, match="bytes"):
        Evaluation(ResourceBudget(max_bytes=16_384)).snapshot(source)
    with pytest.raises(ResourceLimit, match="states"):
        Evaluation(ResourceBudget(max_states=6)).snapshot(source)


def test_mutable_payloads_cannot_change_published_snapshots(acceptor: ExistentialAcceptor[str]) -> None:
    @dataclass(frozen=True)
    class BadRelation:
        schema: MachineSchema
        rows: list[int]

    with pytest.raises(ContractError, match="Mutable"):
        MachineIR.from_relation(BadRelation(acceptor.ir.schema, [0]))
    contract = StorageContract[LayoutBinding, bytes](
        DefinitionKey("tests", "bytes"),
        bytes,
        lambda _binding, _data: None,
        lambda payload: (Resident(uuid4(), bytes=len(payload)),),
    )
    draft = bytearray(b"abc")
    data = bytes(draft)
    owner = contract.publish((acceptor.ir.schema, None), data)
    body = EncodedBody(owner)
    draft[0] = ord("z")
    assert body.data == b"abc"
    with pytest.raises(ResourceLimit):
        owner.observe(Evaluation(ResourceBudget(max_bytes=2)))
    with pytest.raises(ContractError, match="explicit"):
        EncodedBody(cast(OwnedStorage[LayoutBinding, object], b"unchecked"))


class _ChangingTuple(tuple[int, ...]):
    def __new__(cls) -> "_ChangingTuple":
        return super().__new__(cls, ())

    def __init__(self) -> None:
        self.rows = [0]

    def __iter__(self) -> Iterator[int]:
        return iter(self.rows)


class _ChangingSet(frozenset[int]):
    def __init__(self) -> None:
        self.rows = [0]


@dataclass(frozen=True)
class _RecordTuple(tuple[object, ...]):
    def __new__(cls) -> "_RecordTuple":
        return super().__new__(cls, ([0],))


@dataclass(frozen=True)
class _RecordDict(dict[str, object]):
    pass


@dataclass(frozen=True)
class _RecordBuffer(array[int]):
    def __new__(cls) -> "_RecordBuffer":
        return cast("_RecordBuffer", super().__new__(cls, "I", [0]))


class _MutableParameter(Enum):
    ROWS = [0]


class _SlottedParameter(Enum):
    __slots__ = ("rows",)
    ITEM = 1

    def __init__(self, value: int) -> None:
        self.rows = [value]


@pytest.mark.parametrize(
    "payload",
    [
        _ChangingTuple(),
        _ChangingSet(),
        _RecordTuple(),
        _RecordDict(),
        _RecordBuffer(),
        _MutableParameter.ROWS,
        _SlottedParameter.ITEM,
    ],
)
def test_container_subclasses_need_an_explicit_ownership_contract(
    payload: object, acceptor: ExistentialAcceptor[str]
) -> None:
    @dataclass(frozen=True)
    class Relation:
        schema: MachineSchema
        rows: object

    relation = Relation(acceptor.ir.schema, payload)
    for value in (payload, relation):
        with pytest.raises(ContractError, match="Mutable or opaque"):
            require_immutable(value)
        request = Evaluation()
        with pytest.raises(ContractError, match="Mutable or opaque"):
            observe_immutable(value, request)
        assert request.usage.operations > 0
    with pytest.raises(ContractError, match="Mutable or opaque"):
        MachineIR.from_relation(relation)
    contract = StorageContract[tuple[object, ...], object](
        DefinitionKey("tests", "structural-payload"), object, lambda _binding, _value: None, lambda _: ()
    )
    with pytest.raises(ContractError, match="Mutable or opaque"):
        contract.publish((), payload)


def test_enum_values_are_observed_as_immutable_data() -> None:
    class Parameter(Enum):
        SMALL = (1, "a")
        LARGE = (1 << 100_000, "a" * 1000)

    for value in Parameter:
        require_immutable(value)
    small, large = Evaluation(), Evaluation()
    observe_immutable(Parameter.SMALL, small)
    observe_immutable(Parameter.LARGE, large)
    assert large.usage.bytes > small.usage.bytes + 10_000
    with pytest.raises(ResourceLimit):
        observe_immutable(Parameter.LARGE, Evaluation(ResourceBudget(max_bytes=1000)))


def test_record_publication_checks_the_concrete_declaration_and_all_instance_storage(
    acceptor: ExistentialAcceptor[str],
) -> None:
    @dataclass(frozen=True)
    class Base:
        schema: MachineSchema

    class Undeclared(Base):
        def __init__(self, schema: MachineSchema) -> None:
            super().__init__(schema)
            self.rows = [0]

    @dataclass(frozen=True)
    class HiddenAttribute(Base):
        def __post_init__(self) -> None:
            object.__setattr__(self, "rows", [0])

    class Slots:
        __slots__ = ("rows",)

    @dataclass(frozen=True, slots=True)
    class HiddenSlot(Slots):
        schema: MachineSchema

        def __post_init__(self) -> None:
            object.__setattr__(self, "rows", [0])

    def observe(value: object) -> None:
        observe_immutable(value, Evaluation())

    for relation in (
        Undeclared(acceptor.ir.schema),
        HiddenAttribute(acceptor.ir.schema),
        HiddenSlot(acceptor.ir.schema),
    ):
        for validate in (require_immutable, observe):
            with pytest.raises(ContractError, match="concrete class|undeclared instance"):
                validate(relation)
        with pytest.raises(ContractError, match="concrete class|undeclared instance"):
            MachineIR.from_relation(relation)

    @dataclass(frozen=True, slots=True)
    class Declared(Base):
        rows: tuple[int, ...]

    source = MachineIR.from_relation(Declared(acceptor.ir.schema, (0,)))
    snapshot = Evaluation().snapshot(source)
    with pytest.raises(FrozenInstanceError):
        setattr(snapshot.body.relation, "rows", (0, 1))
    require_immutable(snapshot)
    observe_immutable(snapshot, Evaluation())
    assert Evaluation().snapshot(source) is snapshot


def test_cross_stage_evidence_requires_an_explicit_verified_correspondence(acceptor: ExistentialAcceptor[str]) -> None:
    target = native_view(acceptor.ir)
    registry = Checkers()
    install_checkers(registry)
    assert isinstance(check(target, Deterministic, checkers=registry), Unknown)

    def correspondence(sources: tuple[Snapshot[object], ...], result: Snapshot[object], evaluation: Evaluation) -> bool:
        source = sources[0].body
        return (
            isinstance(source, MachineBody)
            and isinstance(source.relation, FiniteRelation)
            and isinstance(result.body, EncodedBody)
            and result.body.layout == LAYOUT
            and result.body.data is source.relation.storage
        )

    missing = Derivation(
        DefinitionKey("tests", "unmapped"),
        Deterministic,
        ENCODED_STAGE,
        (Premise(STAGE, (Deterministic,)),),
        correspondence,
    )
    with pytest.raises(ContractError, match="Cross-stage"):
        registry.register_derivation(missing, trusted=True)
    rule = replace(
        missing,
        definition=DefinitionKey("tests", "mapped"),
        premises=(Premise(STAGE, (Deterministic,), SemanticMapping.preserve(LANGUAGE)),),
    )
    registry.register_derivation(rule, trusted=True)
    result = registry.derive(rule.definition, (acceptor.ir,), target, Evaluation())
    assert isinstance(result, Proven)
    assert result.evidence.premises == (Evaluation().snapshot(acceptor).identity,)
    assert check(target, Deterministic, checkers=registry) is result


def test_graph_transaction_rejects_dangling_foreign_and_budget_failures(acceptor: ExistentialAcceptor[str]) -> None:
    original = Evaluation().snapshot(acceptor)
    with MachineRewriter(acceptor.ir, Evaluation()) as a, MachineRewriter(acceptor.ir, Evaluation()) as b:
        with pytest.raises(ConstructionError, match="foreign"):
            a.set_initial(b.location(0))
        a.remove_state(a.location(0))
        with pytest.raises(ConstructionError, match="dangling"):
            a.commit()
        with pytest.raises(ConstructionError, match="closed"):
            a.add_state()
    assert Evaluation().snapshot(acceptor) is original
    evaluation = Evaluation()
    with MachineRewriter(acceptor.ir, evaluation) as rewriter:
        evaluation.budget = ResourceBudget(max_operations=evaluation.usage.operations)
        with pytest.raises(ResourceLimit):
            rewriter.commit()
    assert Evaluation().snapshot(acceptor) is original


def test_reachable_trim_is_a_language_preserving_machine_transaction(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q, unreachable = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("0"), target=q)
        b.transition(source=unreachable, input=None, target=unreachable)
        source = b.finish()
    result = trim(source.ir)
    assert result.reference.dependencies
    assert isinstance(equivalent(source.ir, result), Equivalent)
    body = Evaluation().snapshot(result).body
    assert isinstance(body.relation, FiniteRelation) and body.relation.storage.cardinality == 1


def test_graph_work_is_charged_before_allocation_and_failure_closes_the_draft(
    acceptor: ExistentialAcceptor[str],
) -> None:
    request = Evaluation()
    original = request.snapshot(acceptor)
    request.budget = ResourceBudget(max_bytes=request.usage.bytes)
    with pytest.raises(ResourceLimit, match="bytes"):
        MachineRewriter(acceptor.ir, request)

    request = Evaluation()
    draft = MachineRewriter(acceptor.ir, request)
    before = request.usage
    for _ in range(10000):
        draft.add_state()
    assert request.usage.states == before.states + 10000
    assert request.usage.operations >= before.operations + 10000
    assert request.usage.bytes >= before.bytes + 10000 * 48
    request.budget = ResourceBudget(max_bytes=request.usage.bytes)
    with pytest.raises(ResourceLimit, match="bytes"):
        draft.commit()
    with pytest.raises(ConstructionError, match="closed"):
        draft.add_state()
    assert Evaluation().snapshot(acceptor) is original

    request = Evaluation()
    draft = MachineRewriter(acceptor.ir, request)
    q = draft.location(0)
    draft.transition(source=q, input=0, target=q)
    request.budget = ResourceBudget(max_bytes=request.usage.bytes)
    spent = request.usage
    with pytest.raises(ResourceLimit, match="bytes"):
        draft.transition(source=q, input=0, target=q)
    assert request.usage == spent
    with pytest.raises(ConstructionError, match="closed"):
        draft.commit()


def test_native_graph_publication_keeps_charges_and_observes_the_owner_once(acceptor: ExistentialAcceptor[str]) -> None:
    request = Evaluation()
    with MachineRewriter(acceptor.ir, request) as draft:
        result = draft.commit()
    usage = request.usage
    snapshot = request.snapshot(result)
    assert request.usage == usage
    relation = snapshot.body.relation
    assert isinstance(relation, FiniteRelation) and isinstance(relation.storage, AcceptorStorage)
    storage = relation.storage
    assert storage.residents()[0].bytes == AcceptorStorage.storage_size(
        storage.state_count, storage.transition_count or 0
    )

    failed = Evaluation()
    draft = MachineRewriter(acceptor.ir, failed)
    before = failed.usage
    failed.budget = ResourceBudget(max_bytes=usage.bytes - 1)
    with pytest.raises(ResourceLimit):
        draft.commit()
    assert failed.usage.bytes > before.bytes
    with pytest.raises(ConstructionError, match="closed"):
        draft.add_state()
