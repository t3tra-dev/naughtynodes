from dataclasses import replace
from typing import cast

import pytest
from tests.test_execution_mapping import CONTRACT, PACK, PACKETS, UNPACK, Packet, PacketIR, lower_packet, source

from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine, reindex_transducer
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import LegalizationContract, Ref
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine import MachineIR
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.target_contracts import LegalizationObligation, Support, SupportReport


@pytest.mark.parametrize(
    "member", ("requires", "capabilities", "target_requires", "target_capabilities", "obligations")
)
@pytest.mark.parametrize("invalid", ([], [object()], (object(),)))
def test_support_report_rejects_mutable_and_untyped_conditions(member: str, invalid: object) -> None:
    with pytest.raises(ContractError, match="immutable tuple|declarations"):
        replace(SupportReport(Support.NEEDS_LOWERING), **{member: invalid})


@pytest.mark.parametrize("member,invalid", (("status", "SUPPORTED"), ("reason", [])))
def test_support_report_requires_a_status_and_reason_contract(member: str, invalid: object) -> None:
    with pytest.raises(ContractError, match="support status"):
        replace(SupportReport(Support.SUPPORTED), **{member: invalid})


@pytest.mark.parametrize("member,invalid", (("definition", "condition"), ("verify", None)))
def test_legalization_obligation_requires_an_executable_declaration(member: str, invalid: object) -> None:
    obligation = LegalizationObligation(DefinitionKey("tests", "condition"), lambda _s, _t, _e: None)
    with pytest.raises(ContractError, match="definition and an executable verifier"):
        replace(obligation, **{member: invalid})


@pytest.mark.parametrize("planned", (False, True))
@pytest.mark.parametrize("frozen", (False, True))
def test_backend_cannot_discard_obligations_during_lowering(
    acceptor: ExistentialAcceptor[str], planned: bool, frozen: bool
) -> None:
    condition = DefinitionKey("tests", "retained-condition")
    events: list[str] = []
    request = Evaluation()
    original = request.snapshot(acceptor.ir)

    def verify(first: Snapshot[object], last: Snapshot[object], evaluation: Evaluation) -> None:
        assert first is original and last.stage == ENCODED and evaluation is request
        events.append("verify")
        raise PreconditionError("Condition is never satisfied.")

    pending = [LegalizationObligation(condition, verify)]

    def lower(source: MachineIR) -> EncodedIR:
        target = from_machine.lower(source)
        call = target.reference.plan
        assert call is not None and call.execute is not None
        execute = call.execute

        def run(evaluation: Evaluation):
            events.append("lower")
            pending.clear()
            return execute(evaluation)

        return replace(target, reference=Ref.deferred(replace(call, execute=run)))

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests", "retained-obligations"),
            (MACHINE,),
            ENCODED,
            SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({condition})),
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            events.append("analyze")
            return SupportReport(
                Support.NEEDS_LOWERING if planned else Support.REQUIRES_PROPERTIES,
                obligations=tuple(pending) if frozen else cast(tuple[LegalizationObligation, ...], pending),
            )

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            return lower(source)

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> str:
            events.append("emit")
            return "artifact"

    planner = Planner()
    planner.register(from_machine.CONTRACT, lower)
    failure, message = (PreconditionError, "never satisfied") if frozen else (ContractError, "immutable tuple")
    with pytest.raises(failure, match=message):
        Compiler(planner=planner).compile(acceptor, target=Backend(), evaluation=request)
    assert events == (["analyze", "lower", "verify"] if frozen else ["analyze"])
    assert bool(pending) is not frozen
    assert not any(d.code == "verified-legalization-obligation" for d in request.diagnostics)


@pytest.mark.parametrize("planned", (False, True))
def test_backend_obligations_bind_actual_endpoints_before_emission(
    acceptor: ExistentialAcceptor[str], planned: bool
) -> None:
    condition = DefinitionKey("tests", "legalization-condition")
    events: list[str] = []
    request = Evaluation()
    original = request.snapshot(acceptor.ir)

    def verify(first: Snapshot[object], last: Snapshot[object], evaluation: Evaluation) -> None:
        assert evaluation is request and first is original
        assert first.stage == MACHINE and last.stage == ENCODED
        events.append("verify")
        if blocked:
            raise PreconditionError("Endpoint condition is not proven.")

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests", "conditional-artifact"),
            (MACHINE,),
            ENCODED,
            SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({condition})),
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(
                Support.NEEDS_LOWERING if planned else (Support.REQUIRES_PROPERTIES if bound else Support.SUPPORTED),
                obligations=(LegalizationObligation(condition, verify),) if bound else (),
            )

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            assert not planned
            return from_machine.lower(source)

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> str:
            events.append("emit")
            return "artifact"

    planner = Planner()
    planner.register(from_machine.CONTRACT, from_machine.lower)
    compiler, backend = Compiler(planner=planner), Backend()
    bound, blocked = False, True
    with pytest.raises(PreconditionError, match="bound legalization"):
        compiler.compile(acceptor, target=backend, evaluation=request)
    assert events == []
    bound = True
    with pytest.raises(PreconditionError, match="Endpoint condition"):
        compiler.compile(acceptor, target=backend, evaluation=request)
    assert events == ["verify"]
    blocked = False
    assert compiler.compile(acceptor, target=backend, evaluation=request) == "artifact"
    assert events == ["verify", "verify", "emit"]


@pytest.mark.parametrize("priority", (0, 10))
def test_backend_mapping_excludes_incompatible_routes_before_rank_selection(priority: int) -> None:
    alternate = DefinitionKey("tests", "alternative-packet-map")
    other = replace(
        CONTRACT,
        definition=DefinitionKey("tests", "alternative-packets"),
        semantic_mapping=replace(
            CONTRACT.semantic_mapping,
            input_map=alternate,
        ),
    )

    def lower_other(source: EncodedIR) -> PacketIR:
        call = lower_packet(source).reference.plan
        assert call is not None and call.input_mapping is not None
        return PacketIR(
            Ref.deferred(
                replace(
                    call,
                    contract=other,
                    input_mapping=replace(call.input_mapping, definition=alternate),
                )
            )
        )

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests", "packet-artifact"),
            (MACHINE,),
            PACKETS,
            SemanticMapping(
                frozenset({WORD_FUNCTION}),
                input_map=(reindex_transducer.INPUTS, PACK),
                result_map=(reindex_transducer.OUTPUTS, PACK),
                result_observer=(UNPACK, reindex_transducer.OBSERVER),
            ),
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(Support.NEEDS_LOWERING)

        def lower(self, source: MachineIR, evaluation: Evaluation) -> PacketIR:
            raise AssertionError("Use the planned legalization.")

        def emit(self, target: PacketIR, evaluation: Evaluation) -> Packet:
            return evaluation.snapshot(target).body

    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    planner.register(other, lower_other, priority=priority)
    planner.register(CONTRACT, lower_packet)
    request = Evaluation()
    assert isinstance(Compiler(planner=planner).compile(source(), target=Backend(), evaluation=request), Packet)
    assert any(d.code == "excluded-legalization" and "correspondence" in d.message for d in request.diagnostics)
