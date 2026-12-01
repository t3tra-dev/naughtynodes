"""Original symbols survive two nonidentity adapters and a native word execution."""

from dataclasses import dataclass, replace
from typing import cast

import pytest

from naughtynodes._native import TransducerTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import reindex_transducer
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import LayoutBinding
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Stage, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, IRHandle, LoweringContract, Ref, ResourceBudget
from naughtynodes.foundation.ir import Transaction
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    Correspondence,
    InputCorrespondence,
    Observation,
    ResultContract,
    SemanticMapping,
)
from naughtynodes.foundation.storage import OwnedStorage
from naughtynodes.machine import MachineIR
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import (
    INDEX_WORD_INPUT,
    INDEX_WORD_RESULT,
    SYMBOL_WORD_INPUT,
    SYMBOL_WORD_RESULT,
    WORD_FUNCTION,
)


@dataclass(frozen=True, slots=True)
class Packet:
    storage: OwnedStorage[LayoutBinding, object]
    observation: Observation

    @property
    def table(self) -> TransducerTable:
        assert isinstance(self.storage.payload, TransducerTable)
        return self.storage.payload


PACKETS = Stage(DefinitionKey("tests", "word-packets"), Packet)


class PacketIR(IRHandle[Packet]):
    pass


PACK, UNPACK = DefinitionKey("tests", "pack-word"), DefinitionKey("tests", "unpack-word")


def check_packet(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != DefinitionKey("tests", "binary-word") or (
        value is not None and (not isinstance(value, bytes) or len(value) % 4)
    ):
        raise ContractError("Invalid binary word result.")


PACKET_INPUT = DefinitionKey("tests", "packet-input")
PACKET_RESULT = ResultContract(DefinitionKey("tests", "packet-result"), check_packet)
CONTRACT = LoweringContract(
    DefinitionKey("tests", "packet-lowering"),
    (ENCODED,),
    PACKETS,
    SemanticMapping(frozenset({WORD_FUNCTION}), input_map=PACK, result_map=PACK, result_observer=UNPACK),
)


def pack(value: object, evaluation: Evaluation) -> bytes | None:
    if value is None:
        return None
    parts: list[bytes] = []
    for i in cast(tuple[int, ...], value):
        evaluation.consume(operations=1, bytes=4)
        parts.append(i.to_bytes(4, "big"))
    return b"".join(parts)


def unpack(value: object, evaluation: Evaluation) -> tuple[int, ...] | None:
    if value is None:
        return None
    raw = cast(bytes, value)
    if len(raw) % 4:
        raise ContractError("Invalid packet length.")
    result: list[int] = []
    for i in range(0, len(raw), 4):
        evaluation.consume(operations=1, bytes=8)
        result.append(int.from_bytes(raw[i : i + 4], "big"))
    return tuple(result)


def lower_packet(source: EncodedIR) -> PacketIR:
    origin = source.observation
    assert origin is not None
    binary = source.context.intern_type(DefinitionKey("tests", "binary-word"), bytes)
    target = Observation(WORD_FUNCTION, binary, binary)

    def execute(evaluation: Evaluation) -> Snapshot[Packet]:
        body = evaluation.snapshot(source).body
        assert isinstance(body.data, TransducerTable)
        return Transaction[Packet](source.context, PACKETS, lambda _: None).commit(
            Packet(body.storage, target), evaluation=evaluation
        )

    return PacketIR(
        Ref.deferred(
            Call(
                source.context,
                CONTRACT,
                (source.reference,),
                execute,
                lambda _: None,
                observation=target,
                input_mapping=InputCorrespondence(
                    PACK,
                    origin.input,
                    binary,
                    lambda value, e: AdaptedInput(pack(value, e)),
                    accepts=INDEX_WORD_INPUT,
                    produces=PACKET_INPUT,
                ),
                result_mapping=Correspondence(
                    PACK,
                    origin.result,
                    binary,
                    lambda value, _trace, e: pack(value, e),
                    result=PACKET_RESULT,
                    accepts=INDEX_WORD_RESULT.definition,
                ),
                result_observer=Correspondence(
                    UNPACK,
                    binary,
                    origin.result,
                    lambda value, _trace, e: unpack(value, e),
                    result=INDEX_WORD_RESULT,
                    accepts=PACKET_RESULT.definition,
                ),
            )
        )
    )


def execution() -> Execution[tuple[str, ...], tuple[str, ...] | None]:
    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    planner.register(CONTRACT, lower_packet)
    kernels = Kernels[Packet, bytes, bytes | None](
        DefinitionKey("tests", "packet-query"), PACKETS, result=PACKET_RESULT, inputs=PACKET_INPUT
    )

    def run(snapshot: Snapshot[Packet], word: bytes, evaluation: Evaluation) -> bytes | None:
        with native_errors(evaluation):
            result = snapshot.body.table.run(unpack(word, evaluation) or (), limits(evaluation))
        charge(evaluation, result.usage)
        return pack(None if result.output is None else tuple(result.output), evaluation)

    kernels.register(Kernel(DefinitionKey("tests", "packet-kernel"), lambda _: True, run))
    registry = Execution[tuple[str, ...], tuple[str, ...] | None](
        WORD_FUNCTION, planner, inputs=SYMBOL_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    registry.register(DefinitionKey("tests", "packet-execution"), PacketIR, kernels)
    return registry


def source() -> FunctionalWordTransducer[str, str]:
    inputs = FiniteSymbols[str](("a", "b", "c"))
    outputs = FiniteSymbols[str](("x", "y", "!"), context=inputs.context)
    with FunctionalWordTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.set_final(r, output=b.word(("!",)))
        b.transition(source=q, input=b.symbol("a"), output=b.word(("x", "y")), target=r)
        b.transition(source=q, input=b.symbol("b"), output=b.word(()), target=q)
        return b.finish()


def test_multistage_execution_restores_rejection_empty_and_terminal_outputs() -> None:
    machine, registry = source(), execution()
    query = registry.plan(machine.ir)
    for word in ((), ("a",), ("b",), ("b", "a"), ("c",), ("a", "a")):
        assert query.run(word, Evaluation()) == machine.transduce(word)
        assert replace(machine, runtime=registry).transduce(iter(word)) == machine.transduce(iter(word))
    with pytest.raises(ContractError, match="outside"):
        query.run(("missing",), Evaluation())
    with pytest.raises(ResourceLimit):
        query.run(("a",), Evaluation(ResourceBudget(max_operations=0)))


def test_no_implicit_inverse_or_changed_query() -> None:
    machine = source()
    target = reindex_transducer.lower(machine.ir)
    assert not target.reference.cached
    plan = target.reference.plan
    assert plan is not None and plan.semantics is not None
    binding = plan.semantics
    forward_only = replace(binding, mapping=replace(binding.mapping, result_observer=None), observer=None)
    assert not forward_only.executable
    with pytest.raises(ContractError, match="restore"):
        forward_only.observe_result((0,), None, Evaluation())
    assert not replace(
        binding,
        target=replace(binding.target, parameters=(("mode", "search"),)),
        mapping=replace(binding.mapping, target=WORD_FUNCTION),
    ).executable
    assert binding.observer is not None
    with pytest.raises(ContractError, match="target results"):
        replace(binding, observer=replace(binding.observer, source=binding.source.result))
    registry = Execution[tuple[str, ...], tuple[str, ...] | None](
        WORD_FUNCTION, Planner(), inputs=SYMBOL_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    with pytest.raises(MissingImplementation):
        registry.plan(machine.ir)


@pytest.mark.parametrize("length", (101, 10001))
def test_correspondence_failure_and_budget_account_for_consumed_prefix(length: int) -> None:
    machine = source()
    query = execution().plan(machine.ir)
    query.run((), Evaluation())
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="outside"):
        query.run(("b",) * (length - 1) + ("missing",), evaluation)
    assert evaluation.usage.operations >= length
    assert evaluation.usage.bytes >= 8 * (length - 1)
    limited = Evaluation(ResourceBudget(max_operations=50))
    with pytest.raises(ResourceLimit):
        query.run(("b",) * length, limited)
    assert limited.usage.operations == 50


def test_result_observer_shares_budget_and_accounts_for_invalid_suffix() -> None:
    target = reindex_transducer.lower(source().ir)
    plan = target.reference.plan
    assert plan is not None and plan.semantics is not None
    binding = plan.semantics
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="output symbol"):
        binding.observe_result((0,) * 100 + (99,), None, evaluation)
    assert evaluation.usage.operations == 102
    assert evaluation.usage.bytes == 800
    with pytest.raises(ResourceLimit):
        binding.observe_result((0,) * 100, None, Evaluation(ResourceBudget(max_bytes=32)))


PLACED = Stage(DefinitionKey("tests", "placed-packets"), Packet)


class PlacedIR(IRHandle[Packet]):
    pass


PLACE = LoweringContract(
    DefinitionKey("tests", "place-packets"), (PACKETS,), PLACED, SemanticMapping.preserve(WORD_FUNCTION)
)


def place_packet(source: PacketIR) -> PlacedIR:
    def execute(evaluation: Evaluation) -> Snapshot[Packet]:
        return Transaction[Packet](source.context, PLACED, lambda _: None).commit(evaluation.snapshot(source).body)

    return PlacedIR(Ref.deferred(Call(source.context, PLACE, (source.reference,), execute, lambda _: None)))


def test_compiler_composes_encodings_before_identity_placement() -> None:
    from naughtynodes.compiler import Compiler
    from naughtynodes.foundation.evaluation import LegalizationContract
    from naughtynodes.foundation.semantics import compare_observations, compose_bindings
    from naughtynodes.machine.repr import STAGE as MACHINE
    from naughtynodes.target_contracts import Support, SupportReport

    class Backend:
        legalization = LegalizationContract(
            DefinitionKey("tests", "packet-backend"),
            (MACHINE,),
            PLACED,
            SemanticMapping(
                frozenset({WORD_FUNCTION}),
                input_map=(reindex_transducer.INPUTS, PACK),
                result_map=(reindex_transducer.OUTPUTS, PACK),
                result_observer=(UNPACK, reindex_transducer.OBSERVER),
            ),
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(Support.NEEDS_LOWERING)

        def lower(self, source: MachineIR, evaluation: Evaluation) -> PlacedIR:
            raise AssertionError("Use the registered route.")

        def emit(self, target: PlacedIR, evaluation: Evaluation) -> Packet:
            return evaluation.snapshot(target).body

    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    planner.register(CONTRACT, lower_packet)
    planner.register(PLACE, place_packet)
    machine, backend, request = source(), Backend(), Evaluation()
    artifact = Compiler(planner=planner).compile(machine, target=backend, evaluation=request)
    route = next(planner.search(machine.ir, PlacedIR, request))[0]
    origin, destination = machine.ir.observation, route.target.observation
    assert origin is not None and destination is not None
    binding = compose_bindings(backend.legalization.semantic_mapping, origin, destination, route.bindings, request)

    def run(raw: object) -> object:
        result = artifact.table.run(unpack(raw, request) or ())
        return pack(None if result.output is None else tuple(result.output), request)

    comparison = compare_observations(
        binding,
        ((), ("a",), ("b",), ("c",), ("b", "a")),
        lambda word: machine.transduce(cast(tuple[str, ...], word)),
        run,
        source_result=SYMBOL_WORD_RESULT,
    )
    assert comparison.mismatch is None and comparison.checked == 5
    wrong = replace(backend.legalization.semantic_mapping, input_map=(PACK, reindex_transducer.INPUTS))
    with pytest.raises(ContractError, match="nonidentity"):
        compose_bindings(wrong, origin, destination, route.bindings, request)
    with pytest.raises(ContractError, match="disconnected"):
        compose_bindings(backend.legalization.semantic_mapping, origin, destination, route.bindings[::-1], request)
    one_way = tuple(replace(b, mapping=replace(b.mapping, result_observer=None), observer=None) for b in route.bindings)
    with pytest.raises(ContractError, match="Result observation"):
        compose_bindings(backend.legalization.semantic_mapping, origin, destination, one_way, request)
    with pytest.raises(ResourceLimit):
        binding.prepare_input(("b",) * 100, Evaluation(ResourceBudget(max_operations=20)))
