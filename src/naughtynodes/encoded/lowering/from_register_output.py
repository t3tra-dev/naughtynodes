"""Adapter from Machine value expressions to real-time Encoded scalar instructions."""

from naughtynodes._native import ValueOutputTable, ValueRule
from naughtynodes.encoded.lowering import config_evidence
from naughtynodes.encoded.lowering.scalar import encode
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.scalar import domain_types
from naughtynodes.encoded.value_output import LAYOUT, STORAGE, ValueLayout
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, SourceMap
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.native import to_integer
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.config import WORD_CONCAT, WORD_EMPTY, WORD_SINGLE, expression_kind
from naughtynodes.machine.config_opt import normalize_relation
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import Selection

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.register-output"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(WORD_FUNCTION),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    return source.schema.terminal == DefinitionKey("naughtynodes", "register-final-output")


def lower(source: MachineIR) -> EncodedIR:
    if not supports(source):
        raise MissingImplementation("Expected register value-output semantics.")

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        before = evaluation.snapshot(source)
        relation = before.body.relation
        if not isinstance(relation, RegisterOutputRelation):
            raise MissingImplementation("No value-expression encoder for this representation.")
        relation = normalize_relation(relation, evaluation)
        encoded_source = (
            before if relation is before.body.relation else evaluation.snapshot(MachineIR.from_relation(relation))
        )
        config = relation.program
        outputs = (*relation.emissions, *relation.terminals)
        program, registers, integer_bytes, origins, terminal = encode(
            config, evaluation, relation.output_domain, terminal=relation.terminal
        )
        words: list[tuple[int, ...] | None] = []
        for output in outputs:
            if output is None:
                words.append(None)
            else:
                evaluation.consume(bytes=16)
                pending = [output.value.index]
                output_roots: list[int] = []
                while pending:
                    evaluation.consume(operations=1)
                    expression = config.region.operations[pending.pop()]
                    kind = expression_kind(expression.definition)
                    if kind == WORD_EMPTY:
                        continue
                    if kind == WORD_SINGLE:
                        evaluation.consume(bytes=8)
                        output_roots.append(registers[expression.operands[0]])
                    elif kind == WORD_CONCAT:
                        evaluation.consume(bytes=16)
                        pending.extend(reversed(expression.operands))
                    else:
                        raise MissingImplementation("Native scalar output requires statically constructed words.")
                evaluation.consume(bytes=8 * len(output_roots))
                words.append(tuple(output_roots))
        rules: list[ValueRule] = []
        roots = sum(len(word) for word in words if word is not None)
        for rule, emission in zip(config.rules, words[: len(config.rules)], strict=True):
            assert emission is not None
            evaluation.consume(operations=len(rule.updates) + 1, bytes=48 + 4 * (len(rule.updates) + len(emission)))
            rules.append(
                ValueRule(
                    rule.source,
                    rule.target,
                    registers[rule.guard.index],
                    tuple(registers[v.index] for v in rule.updates),
                    emission,
                )
            )
            roots += len(rule.updates)
        fields = tuple(to_integer(int(value), evaluation) for value in config.scalar_initial)
        integer_bytes += sum(4 * len(value.limbs) for value in fields)
        evaluation.ensure_available(
            states=config.locations,
            transitions=len(rules),
            bytes=ValueOutputTable.storage_size(
                len(fields), len(program.instructions), config.locations, len(rules), roots, integer_bytes
            ),
        )
        table = ValueOutputTable(
            source.context.native,
            config.domain.identity,
            config.initial.location,
            fields,
            relation.selection is Selection.PRIORITY,
            program,
            2 + domain_types(source.schema, relation.output_domain).index(relation.output_domain),
            terminal,
            rules,
            words[len(rules) :],
        )
        payload = ValueLayout(table)
        owner = STORAGE.publish((source.schema, relation.output_domain), payload, trusted_native=True)
        owner.observe(evaluation)
        snapshot = evaluation.snapshot(
            EncodedIR.from_body(
                EncodedBody(owner, SourceMap(origins, tuple(range(len(rules))), config.fields)), evaluation=evaluation
            )
        )
        config_evidence.record(encoded_source, snapshot)
        return snapshot

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=LAYOUT)
