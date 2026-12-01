"""Machine field expressions become Encoded instructions and simultaneous update rows."""

from naughtynodes._native import RegisterTable
from naughtynodes.encoded.lowering import config_evidence
from naughtynodes.encoded.lowering.scalar import encode
from naughtynodes.encoded.registers import LAYOUT as REGISTER_TABLE
from naughtynodes.encoded.registers import SELECTIONS as REGISTER_SELECTIONS
from naughtynodes.encoded.registers import STORAGE as REGISTER_STORAGE
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit, SourceMap
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.native import to_integer
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.config_opt import normalize_relation
from naughtynodes.machine.configuration import ConfigStep
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.semantics.acceptance import LANGUAGE, register_schema
from naughtynodes.transition import Consumption, Selection

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.registers"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    count = len(source.schema.config.parameters)
    return source.context.domain_size(source.schema.input) is not None and any(
        source.schema == register_schema(source.schema.input, count, choice, fields=source.schema.config.parameters)
        for choice in Selection
    )


def lower(source: MachineIR) -> EncodedIR:
    if not supports(source):
        raise MissingImplementation("Expected typed register configuration semantics.")

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        before = evaluation.snapshot(source)
        relation = before.body.relation
        if not isinstance(relation, RegisterRelation):
            raise MissingImplementation("No field-expression encoder for this Machine representation.")
        relation = normalize_relation(relation, evaluation)
        # An extension expansion is a semantic claim, not evidence that config
        # properties survive. Recheck the actual core program that is encoded.
        encoded_source = (
            before if relation is before.body.relation else evaluation.snapshot(MachineIR.from_relation(relation))
        )
        if (
            max(
                relation.program.locations,
                len(relation.program.region.operations),
                len(relation.program.rules),
                len(relation.program.fields),
            )
            > (1 << 32) - 1
        ):
            raise ResourceLimit("Register table location, instruction, or field capacity exceeded.")
        program, registers, integer_bytes, origins, terminal = encode(
            relation.program, evaluation, terminal=relation.terminal
        )
        integer_bytes += sum((v.bit_length() + 31) // 32 * 4 for v in relation.program.scalar_initial)
        # Linear grouping preserves the observable order of priority rules.
        rows: list[list[ConfigStep]] = [[] for _ in range(relation.program.locations)]
        row_indices: list[list[int]] = [[] for _ in rows]
        for index, rule in enumerate(relation.program.rules):
            evaluation.consume(operations=1, bytes=8)
            rows[rule.source].append(rule)
            row_indices[rule.source].append(index)
        offsets = [0]
        rules: list[ConfigStep] = []
        for row in rows:
            evaluation.consume(operations=1)
            rules.extend(row)
            offsets.append(len(rules))
        updates: list[int] = []
        for rule in rules:
            for value in rule.updates:
                index = registers[value.index]
                updates.append(index)
        evaluation.ensure_available(
            states=relation.program.locations,
            transitions=len(relation.program.rules),
            bytes=RegisterTable.storage_size(
                relation.program.locations,
                len(relation.program.rules),
                len(program.instructions),
                integer_bytes,
                len(relation.program.fields),
            ),
        )
        table = RegisterTable(
            source.context.native,
            relation.program.domain.identity,
            relation.program.initial.location,
            [to_integer(int(v), evaluation) for v in relation.program.scalar_initial],
            REGISTER_SELECTIONS[relation.selection],
            program,
            terminal,
            offsets,
            [r.target for r in rules],
            [registers[r.guard.index] for r in rules],
            updates,
            [int(r.consumption is Consumption.ONE) for r in rules],
            [int(q in relation.finals) for q in range(relation.program.locations)],
        )
        owner = REGISTER_STORAGE.publish((source.schema, None), table, trusted_native=True)
        owner.observe(evaluation)
        snapshot = evaluation.snapshot(
            EncodedIR.from_body(
                EncodedBody(
                    owner,
                    SourceMap(origins, tuple(i for row in row_indices for i in row), relation.program.fields),
                ),
                evaluation=evaluation,
            )
        )
        config_evidence.record(encoded_source, snapshot)
        return snapshot

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=REGISTER_TABLE)
