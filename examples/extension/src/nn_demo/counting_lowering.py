"""An external Machine representation lowered to the native natural-weight layout."""

from functools import partial

from naughtynodes._native import Integer, NaturalTable
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.weighted import LAYOUT, STORAGE
from naughtynodes.foundation import Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import LoweringContract, Obligation
from naughtynodes.foundation.native import to_integer
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.properties import Checkers, EpsilonFree, default_checkers, require
from naughtynodes.semantics.weights import WEIGHTED_RELATION, natural_weight_schema
from nn_demo.counting import CountingRelation
from nn_demo.counting_epsilon import ELIMINATE, EpsilonAcyclic, eliminate
from nn_demo.counting_epsilon import install as install_checkers

CONTRACT = LoweringContract(
    DefinitionKey("nn_demo", "lower.counting-to-encoded"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping(frozenset({WEIGHTED_RELATION}), requires=frozenset({EpsilonFree.definition})),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    return source.context.domain_size(source.schema.input) is not None and source.schema == natural_weight_schema(
        source.schema.input
    )


def lower(source: MachineIR, *, checkers: Checkers | None = None) -> EncodedIR:
    if not supports(source):
        raise MissingImplementation("Counting lowering requires natural path-aggregation semantics.")
    analyses = default_checkers() if checkers is None else checkers
    install_checkers(analyses)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        relation = evaluation.snapshot(source).body.relation
        if not isinstance(relation, CountingRelation):
            raise MissingImplementation("No natural-weight encoder for this Machine representation.")
        edges = sum(map(len, relation.rows))
        if max(len(relation.rows), edges) > (1 << 32) - 1:
            raise ResourceLimit("Natural-weight table control index capacity exceeded.")
        integer_bytes = 0
        for row, final in zip(relation.rows, relation.finals, strict=True):
            evaluation.consume(operations=1)
            integer_bytes += ((final.bit_length() + 31) // 32) * 4
            for arc in row:
                evaluation.consume(operations=1)
                integer_bytes += ((arc.weight.bit_length() + 31) // 32) * 4
        evaluation.ensure_available(
            states=len(relation.rows),
            transitions=edges,
            bytes=NaturalTable.storage_size(len(relation.rows), edges, integer_bytes),
        )
        offsets = [0]
        targets: list[int] = []
        inputs: list[int] = []
        weights: list[Integer] = []
        for row in relation.rows:
            evaluation.consume(operations=1)
            # Stable label ordering enables indexed native execution, retaining multiplicity.
            evaluation.consume(operations=len(row) * len(row).bit_length())
            for arc in sorted(row, key=lambda arc: -1 if arc.label is None else arc.label):
                evaluation.consume(operations=1)
                assert arc.label is not None
                targets.append(arc.target)
                inputs.append(arc.label)
                weights.append(to_integer(arc.weight, evaluation))
            offsets.append(len(targets))
        table = NaturalTable(
            source.context.native,
            relation.domain.identity,
            relation.initial,
            offsets,
            targets,
            inputs,
            weights,
            tuple(to_integer(weight, evaluation) for weight in relation.finals),
        )
        storage = STORAGE.publish((source.schema, None), table, trusted_native=True)
        storage.observe(evaluation)
        body = EncodedBody(storage)
        return evaluation.snapshot(EncodedIR.from_body(body, evaluation=evaluation))

    return EncodedIR.plan(
        source,
        CONTRACT,
        execute,
        schema=source.schema,
        layout=LAYOUT,
        obligations=(Obligation(EpsilonFree.definition, lambda e: require(source, EpsilonFree, analyses, e)),),
    )


def install(pipeline: Compiler) -> None:
    install_checkers(pipeline.checkers)
    pipeline.planner.register_preparation(
        ELIMINATE,
        partial(eliminate, checkers=pipeline.checkers),
        requires=(EpsilonAcyclic,),
        establishes=(EpsilonFree,),
        supports=supports,
    )
    pipeline.planner.register(CONTRACT, partial(lower, checkers=pipeline.checkers), supports=supports)
