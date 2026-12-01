"""Explicit adapters connect the symbolic Machine, encoded bytes, and target bytecode stages."""

from dataclasses import replace
from json import dumps
from uuid import uuid4

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.operations import acceptance_kernels as native_encoded_kernels
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.foundation import Evaluation, Snapshot, Transaction
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Call, LegalizationContract, LoweringContract, Ref
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.target_contracts import Support, SupportReport
from nn_demo.symbolic import IntervalRelation, integer_domain
from nn_demo.symbolic_target import STAGE as TARGET_STAGE
from nn_demo.symbolic_target import IntervalProgram, IntervalProgramIR, decode

LAYOUT = DefinitionKey("nn_demo", "interval-records")


def _validate_records(binding: LayoutBinding, payload: bytes) -> None:
    schema, output = binding
    if schema.input != integer_domain(schema.input.context) or output is not None:
        raise ContractError("Interval records require integer events without output symbols.")
    decode(payload, Evaluation())


RECORDS = StorageContract(
    LAYOUT,
    bytes,
    _validate_records,
    lambda payload: (Resident(uuid4(), bytes=len(payload)),),
)
ENCODE = LoweringContract(
    DefinitionKey("nn_demo", "encode-intervals"),
    (MACHINE_STAGE,),
    ENCODED_STAGE,
    SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)
LEGALIZE = LegalizationContract(
    DefinitionKey("nn_demo", "interval-bytecode"),
    (ENCODED_STAGE,),
    TARGET_STAGE,
    SemanticMapping.preserve(LANGUAGE),
)


def encode(source: MachineIR) -> EncodedIR:
    if source.schema.input != integer_domain(source.context):
        raise ContractError("Interval lowering requires the symbolic integer domain.")

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        relation = evaluation.snapshot(source).body.relation
        if not isinstance(relation, IntervalRelation):
            raise MissingImplementation("No interval rule encoder for this representation.")
        relation.observe(evaluation)
        rows: list[list[tuple[int, int, int]]] = []
        for row in relation.rows:
            encoded: list[tuple[int, int, int]] = []
            for arc in row:
                for lo, hi in arc.intervals.ranges:
                    evaluation.consume(operations=1, transitions=1)
                    encoded.append((lo, hi, arc.target))
            evaluation.consume(states=1)
            rows.append(encoded)
        payload = dumps((relation.initial, sorted(relation.finals), rows), separators=(",", ":")).encode()
        evaluation.consume(operations=len(payload))
        return evaluation.snapshot(
            EncodedIR.from_body(EncodedBody(RECORDS.publish((source.schema, None), payload)), evaluation=evaluation)
        )

    return EncodedIR.plan(source, ENCODE, execute, schema=source.schema, layout=LAYOUT)


def encoded_kernels() -> Kernels[EncodedBody, tuple[int, ...], bool]:
    registry = native_encoded_kernels()

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        payload = snapshot.body.data
        if not isinstance(payload, bytes):
            raise ContractError("Expected encoded interval records.")
        return decode(payload, evaluation).execute(word, evaluation)

    registry.register(
        Kernel(DefinitionKey("nn_demo", "interval-table-accepts"), lambda snapshot: snapshot.body.layout == LAYOUT, run)
    )
    return registry


def legalize(source: EncodedIR) -> IntervalProgramIR:
    if source.layout != LAYOUT:
        raise ContractError("Interval bytecode lowering requires interval records.")

    def execute(evaluation: Evaluation) -> Snapshot[IntervalProgram]:
        payload = evaluation.snapshot(source).body.data
        if not isinstance(payload, bytes):
            raise ContractError("Expected encoded interval bytes.")
        program = replace(decode(payload, evaluation), observation=source.observation)
        return Transaction[IntervalProgram](source.context, TARGET_STAGE, lambda _: None).commit(
            program, evaluation=evaluation
        )

    call = Call(source.context, LEGALIZE, (source.reference,), execute, lambda _: None)
    return IntervalProgramIR(Ref.deferred(call))


class IntervalBackend:
    legalization = LEGALIZE

    def analyze_support(self, source: EncodedIR, evaluation: Evaluation) -> SupportReport:
        if source.layout != LAYOUT:
            return SupportReport(Support.UNSUPPORTED, "Expected symbolic interval records.")
        return SupportReport(Support.NEEDS_LOWERING, "Install the interval-bytecode adapter.")

    def lower(self, source: EncodedIR, evaluation: Evaluation) -> IntervalProgramIR:
        raise MissingImplementation("Use the registered interval-bytecode adapter.")

    def emit(self, target: IntervalProgramIR, evaluation: Evaluation) -> IntervalProgram:
        return evaluation.snapshot(target).body


def install(pipeline: Compiler) -> None:
    pipeline.planner.register(
        ENCODE,
        encode,
        supports=lambda source: source.schema.input == integer_domain(source.context),
    )
    pipeline.planner.register(LEGALIZE, legalize, supports=lambda source: source.layout == LAYOUT)


def compile_machine(source: ExistentialAcceptor[int]) -> IntervalProgram:
    pipeline = Compiler()
    install(pipeline)
    return pipeline.compile(source, target=IntervalBackend())
