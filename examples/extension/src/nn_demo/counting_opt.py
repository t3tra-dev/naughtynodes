"""Combine parallel natural-weight arcs using distributivity, never idempotent addition."""

from naughtynodes.algebra.semiring import NATURAL, SEMIRING
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.properties import Checkers, FiniteConfigurations, FiniteControl, Passes, Transformation
from naughtynodes.semantics.weights import WEIGHTED_RELATION
from nn_demo.counting import CountingRelation, WeightedArc

ARCS = DefinitionKey("nn_demo.counting", "arcs")
COALESCE = OptimizationContract(
    DefinitionKey("nn_demo.counting", "coalesce"),
    (STAGE,),
    STAGE,
    preserves=frozenset({FiniteControl.definition, FiniteConfigurations.definition}),
    effects=frozenset({ARCS}),
    semantic_mapping=SemanticMapping.preserve(WEIGHTED_RELATION),
)


def _coalesce(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
    relation = snapshot.body.relation
    if not isinstance(relation, CountingRelation):
        raise MissingImplementation("Coalescing requires natural-weight path aggregation.")
    NATURAL.require(SEMIRING)  # (a * x) + (b * x) = (a + b) * x; no idempotence is assumed.
    rows: list[tuple[WeightedArc, ...]] = []
    for row in relation.rows:
        evaluation.consume(operations=1)
        combined = NATURAL.coalesce((((arc.label, arc.target), arc.weight) for arc in row), evaluation)
        rows.append(tuple(WeightedArc(label, target, weight) for (label, target), weight in combined.items()))
    # Construction validates all references before publishing the new snapshot.
    result = CountingRelation(relation.domain, relation.initial, relation.finals, tuple(rows))
    return evaluation.snapshot(MachineIR.from_relation(result))


_passes = Passes[MachineBody]()
_passes.register(Transformation(COALESCE, _coalesce), trusted=True)


def coalesce(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    return MachineIR(
        _passes.plan(
            source,
            COALESCE.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )
