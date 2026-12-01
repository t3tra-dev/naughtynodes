"""Ordered prefix recognizers become one token-selection table through a dedicated adapter."""

from naughtynodes._native import LexerTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lexer import LAYOUT, STORAGE
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.lexical import STAGE as SOURCE_STAGE
from naughtynodes.lexical import LexicalIR
from naughtynodes.semantics.lexical import TOKENIZATION

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.lexical"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(TOKENIZATION),
    materializes=True,
)


def lower(source: LexicalIR) -> EncodedIR:
    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        body = evaluation.snapshot(source).body
        absent = (1 << 32) - 1
        evaluation.consume(operations=len(body.rules), bytes=64 + 16 * len(body.rules))
        patterns = tuple(rule.pattern for rule in body.rules)
        transitions: list[list[dict[int, int]]] = []
        for pattern in patterns:
            evaluation.consume(bytes=32 + 8 * len(pattern.rows))
            copied: list[dict[int, int]] = []
            for source_row in pattern.rows:
                evaluation.consume(operations=1 + len(source_row), bytes=64 + 32 * len(source_row))
                copied.append(dict(source_row))
            transitions.append(copied)
        evaluation.consume(operations=len(patterns), states=1, bytes=192 + 16 * len(patterns))
        start = tuple(pattern.initial for pattern in patterns)
        configurations = [start]
        indices = {start: 0}
        rows: list[dict[int, int]] = []
        accepting: list[int] = []
        for config in configurations:
            evaluation.consume(operations=len(config), bytes=80)
            row: dict[int, int] = {}
            chosen = min((i for i, q in enumerate(config) if q in patterns[i].finals), default=absent)
            accepting.append(chosen)
            event_set: set[int] = set()
            for i, q in enumerate(config):
                evaluation.consume(operations=1)
                if q >= 0:
                    for event in transitions[i][q]:
                        evaluation.consume(operations=1)
                        if event not in event_set:
                            evaluation.consume(bytes=32)
                            event_set.add(event)
            evaluation.consume(
                operations=len(event_set) * max(1, len(event_set).bit_length()),
                bytes=8 * len(event_set),
            )
            events = sorted(event_set)
            for event in events:
                evaluation.consume(operations=len(config) + 1, transitions=1, bytes=48 + 8 * len(config))
                following = tuple(-1 if q < 0 else transitions[i][q].get(event, -1) for i, q in enumerate(config))
                if following not in indices:
                    evaluation.consume(states=1, bytes=64)
                    indices[following] = len(configurations)
                    configurations.append(following)
                row[event] = indices[following]
            rows.append(row)
        evaluation.consume(bytes=104)
        offsets = [0]
        labels: list[int] = []
        targets: list[int] = []
        for row in rows:
            evaluation.consume(operations=1 + len(row) * max(1, len(row).bit_length()), bytes=8 + 24 * len(row))
            for event, target in sorted(row.items()):
                evaluation.consume(operations=1, bytes=16)
                labels.append(event)
                targets.append(target)
            offsets.append(len(labels))
        evaluation.consume(operations=len(body.rules), bytes=64 + 40 * len(body.rules))
        names = FiniteSymbols(tuple(rule.name for rule in body.rules), context=source.context)
        evaluation.ensure_available(bytes=LexerTable.storage_size(len(rows), len(labels), len(body.rules)))
        table = LexerTable(
            source.context.native,
            body.domain.identity,
            offsets,
            labels,
            targets,
            accepting,
            [int(rule.skip) for rule in body.rules],
        )
        storage = STORAGE.publish((source.schema, names.type), table, trusted_native=True)
        storage.observe(evaluation)
        return evaluation.snapshot(EncodedIR.from_body(EncodedBody(storage), evaluation=evaluation))

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=LAYOUT)
