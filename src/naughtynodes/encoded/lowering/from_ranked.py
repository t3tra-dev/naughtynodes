"""Ranked programs lower directly to their own layout, preserving global application order."""

from naughtynodes._native import RankedPair, RankedTable
from naughtynodes.encoded.ranked import LAYOUT, STORAGE
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.ranked import STAGE as SOURCE_STAGE
from naughtynodes.ranked import RankedIR
from naughtynodes.semantics.rewrite import RANKED_REWRITE

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.ranked-rewrite"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(RANKED_REWRITE),
    materializes=True,
)


def lower(source: RankedIR) -> EncodedIR:
    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        body = evaluation.snapshot(source).body
        if len(body.rules) >= 1 << 32:
            raise ResourceLimit("Ranked rule table capacity exceeded.")
        evaluation.consume(operations=1 + len(body.rules) * max(1, len(body.rules).bit_length()))
        # Only rank order and equality are observable; arbitrary natural ranks fit a finite ordinal table.
        ranks = {rank: index for index, rank in enumerate(sorted({rule.rank for rule in body.rules}))}
        evaluation.ensure_available(bytes=RankedTable.storage_size(len(body.rules)))
        table = RankedTable(
            source.context.native,
            body.domain.identity,
            tuple(RankedPair(rule.left, rule.right, rule.output, ranks[rule.rank]) for rule in body.rules),
        )
        owner = STORAGE.publish((source.schema, body.domain), table, trusted_native=True)
        owner.observe(evaluation)
        return evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=LAYOUT)
