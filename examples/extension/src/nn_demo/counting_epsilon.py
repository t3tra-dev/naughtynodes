"""Eliminate acyclic epsilon paths with finite sums; no star or idempotence is assumed."""

from naughtynodes.algebra.semiring import NATURAL, SEMIRING
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.properties import (
    Analysis,
    Assessment,
    Checker,
    Checkers,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Passes,
    Property,
    Scope,
    Transformation,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.weights import WEIGHTED_RELATION
from nn_demo.counting import CountingRelation, WeightedArc, epsilon_order


class EpsilonAcyclicTag:
    """The epsilon-only control graph has no cycle, including unreachable controls."""


ARCS = DefinitionKey("nn_demo.counting", "arcs")
EpsilonAcyclic = Property(DefinitionKey("nn_demo.counting", "epsilon-acyclic"), EpsilonAcyclicTag, frozenset({ARCS}))


def _relation(snapshot: Snapshot[object]) -> CountingRelation:
    body = snapshot.body
    if not isinstance(body, MachineBody) or not isinstance(body.relation, CountingRelation):
        raise MissingImplementation("Epsilon path analysis requires the natural-weight representation.")
    return body.relation


ORDER = Analysis(
    DefinitionKey("nn_demo.counting", "epsilon-order"),
    STAGE,
    lambda snapshot, _options, evaluation: epsilon_order(_relation(snapshot), evaluation),
)


def install(checkers: Checkers) -> None:
    for property_ in (EpsilonAcyclic, *(EpsilonFree.within(scope) for scope in Scope)):
        definition = DefinitionKey("nn_demo.counting.check", f"{property_.definition.name}.{property_.scope.name}")
        if checkers.contains(definition):
            continue

        def inspect(
            snapshot: Snapshot[object], evaluation: Evaluation, property_: Property[object] = property_
        ) -> Assessment:
            if property_ == EpsilonAcyclic:
                acyclic = checkers.analyze(ORDER, snapshot, evaluation) is not None
                return Assessment(
                    Verdict.PROVEN if acyclic else Verdict.REFUTED,
                    "" if acyclic else "Epsilon cycle; finite DAG aggregation is inapplicable.",
                )
            relation = _relation(snapshot)
            evaluation.consume(bytes=32 + 40 * (1 if property_.scope is Scope.REACHABLE else len(relation.rows)))
            pending = [relation.initial] if property_.scope is Scope.REACHABLE else list(range(len(relation.rows)))
            seen = set(pending)
            while pending:
                state = pending.pop()
                evaluation.consume(operations=1, states=1)
                for arc in relation.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label is None:
                        return Assessment(Verdict.REFUTED, "An input-epsilon edge exists.", (state, arc.target))
                    if arc.target not in seen:
                        evaluation.consume(bytes=40)
                        seen.add(arc.target)
                        pending.append(arc.target)
            return Assessment(Verdict.PROVEN)

        checkers.register(
            Checker(
                definition,
                property_,
                STAGE,
                inspect,
                supports=lambda snapshot: (
                    isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, CountingRelation)
                ),
            ),
            trusted=True,
        )


ELIMINATE = OptimizationContract(
    DefinitionKey("nn_demo.counting", "eliminate-epsilon"),
    (STAGE,),
    STAGE,
    preserves=frozenset({FiniteControl.definition, FiniteConfigurations.definition}),
    effects=frozenset({ARCS}),
    semantic_mapping=SemanticMapping(frozenset({WEIGHTED_RELATION}), requires=frozenset({EpsilonAcyclic.definition})),
    materializes=True,
)


def eliminate(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    analyses = default_checkers() if checkers is None else checkers
    install(analyses)

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = _relation(snapshot)
        order = analyses.analyze(ORDER, snapshot, evaluation)
        if order is None:
            raise PreconditionError("Epsilon elimination requires a finite DAG closure.")
        NATURAL.require(SEMIRING)
        if all(arc.label is not None for row in relation.rows for arc in row):
            return snapshot
        evaluation.consume(bytes=40 * len(relation.rows))
        rows: list[dict[tuple[int, int], int]] = [{} for _ in relation.rows]
        finals = list(relation.finals)

        def multiply(left: int, right: int) -> int:
            return NATURAL.multiply(left, right, evaluation)

        def add(left: int, right: int) -> int:
            return NATURAL.add(left, right, evaluation)

        # Pre-event epsilon closure belongs to each edge. Terminal closure belongs
        # to final weights. Adding closure on both ends would count paths twice.
        for state in reversed(order):
            evaluation.consume(operations=1, states=1)
            row = rows[state]
            for arc in relation.rows[state]:
                evaluation.consume(operations=1)
                if arc.label is None:
                    finals[state] = add(finals[state], multiply(arc.weight, finals[arc.target]))
                    entries = ((key, multiply(arc.weight, weight)) for key, weight in rows[arc.target].items())
                else:
                    entries = iter((((arc.label, arc.target), arc.weight),))
                for key, weight in entries:
                    if key not in row:
                        evaluation.consume(transitions=1, bytes=48)
                    row[key] = add(row.get(key, 0), weight)
        result = CountingRelation(
            relation.domain,
            relation.initial,
            tuple(finals),
            tuple(tuple(WeightedArc(label, target, weight) for (label, target), weight in row.items()) for row in rows),
        )
        return evaluation.snapshot(MachineIR.from_relation(result))

    passes = Passes[MachineBody]()
    passes.register(Transformation(ELIMINATE, execute, (EpsilonAcyclic,)), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            ELIMINATE.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=analyses,
        ),
        source.schema,
    )
