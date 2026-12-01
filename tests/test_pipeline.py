"""A test-only lowering and backend exercise the entire compiler contract."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import assert_type, cast
from uuid import uuid4

import pytest

from naughtynodes import compiler
from naughtynodes.algebraic.repr import STAGE as ALGEBRAIC_STAGE
from naughtynodes.algebraic.repr import AlgebraicIR, expression_type
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lowering.from_machine import CONTRACT as ENCODE
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.encoded.repr import validate_snapshot as validate_encoded
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import (
    Call,
    Evaluation,
    IRHandle,
    LegalizationContract,
    LoweringContract,
    Ref,
    ResourceBudget,
)
from naughtynodes.foundation.ir import RegionBuilder, Snapshot, Stage, Transaction
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation, SemanticMapping
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
from naughtynodes.machine.repr import FiniteRelation, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import Assessment, Checker, Checkers, Deterministic, Verdict
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.target_contracts import Support, SupportReport
from naughtynodes.targets.regexp import ECMAScriptRegex

LAYOUT = DefinitionKey("tests", "state-count")
COUNT_STORAGE = StorageContract[LayoutBinding, bytes](
    LAYOUT,
    bytes,
    lambda _binding, _payload: None,
    lambda data: (Resident(uuid4(), bytes=len(data)),),
)


@dataclass(frozen=True, slots=True)
class CountTextBody:
    payload: bytes
    observation: Observation | None


COUNT_TEXT_STAGE = Stage(DefinitionKey("tests", "count-text"), CountTextBody)


def validate_count_text(snapshot: Snapshot[object], context: Context) -> None:
    if (
        snapshot.context is not context
        or snapshot.stage != COUNT_TEXT_STAGE
        or not isinstance(snapshot.body, CountTextBody)
    ):
        raise ContractError("Expected a CountTextIR snapshot in the declared context.")


@dataclass(frozen=True, slots=True)
class CountTextIR(IRHandle[CountTextBody]):
    def __post_init__(self) -> None:
        if self.reference.stage != COUNT_TEXT_STAGE:
            raise ContractError("CountTextIR cannot wrap a different IR stage.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[CountTextBody]:
        snapshot = super(CountTextIR, self).inspect_snapshot(evaluation)
        validate_count_text(snapshot, self.context)
        return snapshot


def encoder(events: list[str]) -> Callable[[MachineIR], EncodedIR]:
    def lower(source: MachineIR) -> EncodedIR:
        def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
            events.append("encode")
            relation = evaluation.snapshot(source).body.relation
            assert isinstance(relation, FiniteRelation)
            data = f"states:{relation.storage.cardinality}".encode()
            body = EncodedBody(COUNT_STORAGE.publish((source.schema, None), data))
            return Transaction[EncodedBody](source.context, ENCODED_STAGE, lambda _: None).commit(body)

        call = Call(
            source.context,
            ENCODE,
            (source.reference,),
            execute,
            lambda result: validate_encoded(result, source.context, source.schema, LAYOUT),
        )
        return EncodedIR(Ref.deferred(call), source.schema, LAYOUT)

    return lower


class RecordingBackend:
    def __init__(self, events: list[str], report: SupportReport | None = None) -> None:
        self.events = events
        self.report = report or SupportReport(Support.SUPPORTED)

    @property
    def legalization(self) -> LegalizationContract:
        return LegalizationContract(
            DefinitionKey("tests", "count-text"), (ENCODED_STAGE,), COUNT_TEXT_STAGE, SemanticMapping.preserve(LANGUAGE)
        )

    def analyze_support(self, source: EncodedIR, evaluation: Evaluation) -> SupportReport:
        self.events.append("support")
        if source.layout != LAYOUT:
            return SupportReport(Support.UNSUPPORTED, "Unexpected fixture layout.")
        return self.report

    def lower(self, source: EncodedIR, evaluation: Evaluation) -> CountTextIR:
        def execute(evaluation: Evaluation) -> Snapshot[CountTextBody]:
            self.events.append("legalize")
            payload = evaluation.snapshot(source).body.data
            assert isinstance(payload, bytes)
            body = CountTextBody(payload, source.observation)
            return Transaction[CountTextBody](source.context, COUNT_TEXT_STAGE, lambda _: None).commit(body)

        call = Call(
            source.context,
            self.legalization,
            (source.reference,),
            execute,
            lambda result: validate_count_text(result, source.context),
        )
        return CountTextIR(Ref.deferred(call))

    def emit(self, target: CountTextIR, evaluation: Evaluation) -> bytes:
        self.events.append("emit")
        payload = evaluation.snapshot(target).body.payload
        assert isinstance(payload, bytes)
        return payload


def test_registered_pipeline_is_deferred_and_emits_a_typed_artifact(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []
    planner = Planner()
    planner.register(ENCODE, encoder(events))
    pipeline = Compiler(planner=planner)
    pending = pipeline.lower(acceptor, to=EncodedIR)
    assert events == []
    backend = RecordingBackend(events)
    result = pipeline.compile(pending, target=backend)
    assert_type(result, bytes)
    assert result == b"states:1"
    assert events == ["support", "encode", "legalize", "emit"]
    assert pipeline.compile(pending, target=backend) == result
    assert events.count("encode") == 1


def test_explicit_lowering_accounts_for_planning_before_deferred_materialization(
    acceptor: ExistentialAcceptor[str],
) -> None:
    events: list[str] = []
    planner = Planner()
    planner.register(ENCODE, encoder(events))
    pipeline = Compiler(planner=planner)
    request = Evaluation()
    pending = pipeline.lower(acceptor, to=EncodedIR, evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
    assert not pending.reference.cached and events == []
    planning = request.usage
    request.snapshot(pending)
    assert events == ["encode"] and pending.reference.cached
    assert request.usage.operations > planning.operations and request.usage.bytes > planning.bytes
    limited = Evaluation(ResourceBudget(max_operations=4))
    with pytest.raises(ResourceLimit):
        pipeline.lower(acceptor, to=EncodedIR, evaluation=limited)
    assert limited.usage.operations == 4 and events == ["encode"]
    for invoke in (
        lambda: pipeline.lower(acceptor, to=EncodedIR, budget=ResourceBudget(max_bytes=0)),
        lambda: planner.lower(acceptor.ir, EncodedIR, budget=ResourceBudget(max_operations=0)),
        lambda: compiler.lower(acceptor, to=EncodedIR, budget=ResourceBudget(max_operations=0)),
    ):
        with pytest.raises(ResourceLimit):
            invoke()
    for invoke in (
        lambda: pipeline.lower(acceptor, to=EncodedIR, budget=ResourceBudget(), evaluation=request),
        lambda: planner.lower(acceptor.ir, EncodedIR, budget=ResourceBudget(), evaluation=request),
        lambda: compiler.lower(acceptor, to=EncodedIR, budget=ResourceBudget(), evaluation=request),
    ):
        with pytest.raises(ContractError, match="either"):
            invoke()


@pytest.mark.parametrize("status", [Support.UNSUPPORTED, Support.UNKNOWN, Support.NEEDS_LOWERING])
def test_unsupported_paths_stop_before_kernels(acceptor: ExistentialAcceptor[str], status: Support) -> None:
    events: list[str] = []
    planner = Planner()
    planner.register(ENCODE, encoder(events))
    backend = RecordingBackend(events, SupportReport(status, "blocked fixture"))
    with pytest.raises((ContractError, MissingImplementation), match="blocked fixture"):
        Compiler(planner=planner).compile(acceptor, target=backend)
    assert events == ["support"]


def test_backend_prerequisites_and_budget_prevent_emission(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []
    planner = Planner()
    planner.register(ENCODE, encoder(events))
    backend = RecordingBackend(events, SupportReport(Support.REQUIRES_PROPERTIES, requires=(Deterministic,)))
    pipeline = Compiler(planner=planner, checkers=Checkers())
    with pytest.raises(PreconditionError):
        pipeline.compile(acceptor, target=backend)
    # The source plan must complete before checking for retained evidence;
    # an unproven requirement still prevents backend legalization and emission.
    assert events == ["support", "encode"]
    analyses = Checkers()
    analyses.register(
        Checker(
            DefinitionKey("tests", "encoded-proof"),
            Deterministic,
            ENCODED_STAGE,
            lambda snapshot, evaluation: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    pipeline = Compiler(planner=planner, checkers=analyses)
    assert pipeline.compile(acceptor, target=backend) == b"states:1"
    events.clear()
    with pytest.raises(ResourceLimit):
        pipeline.compile(acceptor, target=RecordingBackend(events), budget=ResourceBudget(max_states=0))
    assert "emit" not in events


def test_backend_cannot_return_foreign_context_or_wrong_artifact(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []
    planner = Planner()
    planner.register(ENCODE, encoder(events))
    pipeline = Compiler(planner=planner)

    class ForeignTarget(RecordingBackend):
        def lower(self, source: EncodedIR, evaluation: Evaluation) -> CountTextIR:
            context = Context()
            body = CountTextBody(b"wrong-context", source.observation)
            snapshot = Transaction[CountTextBody](context, COUNT_TEXT_STAGE, lambda _: None).commit(body)
            return CountTextIR(Ref.ready(context, COUNT_TEXT_STAGE, snapshot, lambda _: None))

    with pytest.raises(ContractError, match="invalid target"):
        pipeline.compile(acceptor, target=ForeignTarget(events))
    assert "emit" not in events

    class WrongArtifact(RecordingBackend):
        def emit(self, target: CountTextIR, evaluation: Evaluation) -> bytes:
            return cast(bytes, "not bytes")

    with pytest.raises(ContractError, match="artifact type"):
        pipeline.compile(acceptor, target=WrongArtifact(events))


def test_stage_adapters_compose_and_reverse_routes_are_rejected(acceptor: ExistentialAcceptor[str]) -> None:
    builder = RegionBuilder(acceptor.context, ALGEBRAIC_STAGE)
    root_type = expression_type(acceptor.ir.schema)
    root = builder.argument(root_type)
    expression = AlgebraicIR.from_region(builder.finish(), root, acceptor.ir.schema)
    pipeline = Compiler()
    encoded = pipeline.lower(expression, to=EncodedIR)
    assert_type(encoded, EncodedIR)
    with pytest.raises(MissingImplementation, match="unbound algebraic argument"):
        Evaluation().snapshot(encoded)
    with pytest.raises(MissingImplementation, match="No lowering route"):
        pipeline.lower(acceptor, to=AlgebraicIR)
    reverse = LoweringContract(
        DefinitionKey("tests", "reverse"), (MACHINE_STAGE,), ALGEBRAIC_STAGE, SemanticMapping.preserve(LANGUAGE)
    )

    def backwards(_source: MachineIR) -> AlgebraicIR:
        return expression

    with pytest.raises(ContractError, match="cycle"):
        pipeline.planner.register(reverse, backwards)
    with pytest.raises(ContractError, match="Invalid EncodedIR"):
        EncodedIR(cast(Ref[Snapshot[EncodedBody]], acceptor.ir.reference), acceptor.ir.schema, LAYOUT)


def test_builtin_backend_emits_a_target_artifact(acceptor: ExistentialAcceptor[str]) -> None:
    pattern = compiler.compile(acceptor, target=ECMAScriptRegex(mode="fullmatch"))
    assert_type(pattern, str)
    assert pattern.startswith("^")
