"""Encoded pair lookup and native global-priority rewrite execution."""

from naughtynodes._native import RankedPair, RankedTable
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, array_values, index_value, object_fields
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.native import charge, limits, native_errors, validate_word
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.rewrite import ranked_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT, TOTAL_WORD_RESULT
from naughtynodes.transition import MachineSchema

LAYOUT = DefinitionKey("naughtynodes.encoded", "ranked-pair-table")
REWRITE = DefinitionKey("naughtynodes.encoded", "ranked-rewrite")


def _validate(binding: LayoutBinding, table: RankedTable) -> None:
    schema, output = binding
    if (
        schema != ranked_schema(schema.input)
        or output != schema.input
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
    ):
        raise ContractError("Ranked pair layout requires global-rank semantics and the same token domain.")


STORAGE = StorageContract(
    LAYOUT,
    RankedTable,
    _validate,
    lambda table: (Resident(("native", table.identity), transitions=table.rule_count, bytes=table.byte_count),),
    Ownership.SHARED_NATIVE,
)


def kernels() -> Kernels[EncodedBody, tuple[int, ...], tuple[int, ...]]:
    registry = Kernels[EncodedBody, tuple[int, ...], tuple[int, ...]](
        REWRITE, STAGE, result=TOTAL_WORD_RESULT, inputs=INDEX_WORD_INPUT
    )

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...]:
        table = snapshot.body.data
        assert isinstance(table, RankedTable)
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = table.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        evaluation.consume(operations=len(result.output))
        return tuple(result.output)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "ranked-pairs"),
            lambda snapshot: snapshot.body.layout == LAYOUT and snapshot.body.storage.contract is STORAGE,
            run,
        )
    )
    return registry


def _schema(
    domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext
) -> MachineSchema:
    evaluation = archive.evaluation
    record = object_fields(model, {"selection"})
    evaluation.consume(operations=1)
    if output != domain or record["selection"] != "global-rank-leftmost":
        raise ContractError("Ranked artifacts require one shared vocabulary and global-rank-leftmost selection.")
    return ranked_schema(domain)


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    table = body.data
    if not isinstance(table, RankedTable):
        raise ContractError("Ranked codec requires native pair storage.")
    evaluation.consume(operations=table.rule_count, bytes=16 * table.rule_count)
    return {"rules": [[rule.left, rule.right, rule.output, rule.rank] for rule in table.rules]}


def _decode(binding: LayoutBinding, payload: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, _output = binding
    rows = array_values(object_fields(payload, {"rules"})["rules"])
    if len(rows) >= 1 << 32:
        raise ContractError("Ranked artifact exceeds native rule capacity.")
    width = schema.input.context.domain_size(schema.input)
    assert width is not None
    evaluation.ensure_available(transitions=len(rows), bytes=RankedTable.storage_size(len(rows)))
    rules: list[RankedPair] = []
    for row in rows:
        evaluation.consume(operations=1, bytes=16)
        fields = array_values(row)
        if len(fields) != 4:
            raise ContractError("Ranked rules need left, right, output and rank.")
        rules.append(
            RankedPair(
                index_value(fields[0], width - 1),
                index_value(fields[1], width - 1),
                index_value(fields[2], width - 1),
                index_value(fields[3]),
            )
        )
    evaluation.ensure_available(bytes=RankedTable.storage_size(len(rows)))
    evaluation.consume(operations=len(rows) * max(1, len(rows).bit_length()))
    table = RankedTable(schema.input.context.native, schema.input.identity, rules)
    owner = STORAGE.publish(binding, table, trusted_native=True)
    return EncodedBody(owner)


CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "ranked-pairs"),
    LAYOUT,
    _schema,
    _encode,
    _decode,
    describe=lambda _body, _evaluation: {"selection": "global-rank-leftmost"},
)
