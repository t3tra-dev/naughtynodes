"""Machine adapters from weighted paths to shared word-support analysis."""

from dataclasses import replace
from typing import Protocol

from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.algebra.semiring import NO_ZERO_DIVISORS, SEMIRING, ZERO_SUM_FREE, Semiring
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.ir import Attributes
from naughtynodes.machine.paths import PathGraph
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.properties import Analysis, Assessment, Checker, Checkers, Functional, Sequential, Unambiguous
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.word_analysis import (
    OutputArc,
    OutputGraph,
    PairedRuns,
    functional,
    paired_runs,
    sequential,
    unambiguous,
)


class OutputSource(Protocol):
    def read(self, evaluation: Evaluation) -> OutputGraph: ...


def install(registry: Checkers, capability: Capability[object, OutputSource], *, trusted: bool = False) -> None:
    family = DefinitionKey("naughtynodes.output-analysis", "support")
    for provider in capability.registrations:
        definition = registry.register_provider(family, provider, trusted=trusted)
        if definition is not None:
            _install_provider(registry, provider, definition, family, trusted=trusted)


def _install_provider(
    registry: Checkers,
    capability: Capability[object, OutputSource],
    definition: DefinitionKey,
    family: DefinitionKey,
    *,
    trusted: bool,
) -> None:

    def compute(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> OutputGraph:
        graph = capability.require(snapshot).read(evaluation)
        if (
            not isinstance(snapshot.body, MachineBody)
            or graph.domain != snapshot.body.schema.input
            or graph.output_domain != symbols_of(snapshot.body.schema.output)
        ):
            raise ContractError("Output support does not match the snapshot's observation domains.")
        return graph

    graphs = Analysis(definition.derive(DefinitionKey("naughtynodes.output-analysis", "graph")), STAGE, compute)

    def pairs(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> PairedRuns:
        return paired_runs(registry.analyze(graphs, snapshot, evaluation), evaluation)

    analysis = Analysis(definition, STAGE, pairs)
    for property_, name in ((Functional, "functional"), (Unambiguous, "unambiguous")):

        def inspect(snapshot: Snapshot[object], evaluation: Evaluation, name: str = name) -> Assessment:
            result = registry.analyze(analysis, snapshot, evaluation)
            value = functional(result, evaluation) if name == "functional" else unambiguous(result, evaluation)
            return replace(value, assumptions=(capability.definition,))

        registry.register(
            Checker(
                DefinitionKey(definition.namespace, definition.name + "." + name),
                property_,
                STAGE,
                inspect,
                capabilities=(capability,),
            ),
            trusted=trusted,
            family=family,
        )

    def inspect_sequential(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        return replace(
            sequential(registry.analyze(graphs, snapshot, evaluation), evaluation), assumptions=(capability.definition,)
        )

    registry.register(
        Checker(
            definition.derive(Sequential.definition),
            Sequential,
            STAGE,
            inspect_sequential,
            capabilities=(capability,),
            supports=lambda s: (
                isinstance(s.body, MachineBody)
                and s.body.observation is not None
                and s.body.observation.meaning == WORD_FUNCTION
                and s.body.observation.result == s.body.schema.output
                and s.body.schema.aggregation is None
            ),
        ),
        trusted=trusted,
        family=family,
    )


def support_graph[W](
    domain: Type[object],
    output: Type[object],
    initial: int,
    graph: PathGraph[W],
    weights: Semiring[W],
    evaluation: Evaluation,
) -> OutputGraph:
    """Project nonzero paths only when cancellation and zero divisors cannot erase them."""
    weights.require(SEMIRING, ZERO_SUM_FREE, NO_ZERO_DIVISORS)
    rows: list[tuple[OutputArc, ...]] = []
    terminals: list[tuple[tuple[int, ...], ...]] = []
    for row, finals in zip(graph.rows, graph.finals, strict=True):
        evaluation.consume(operations=1, bytes=24)
        arcs: list[OutputArc] = []
        for arc in row:
            if weights.is_zero(arc.weight, evaluation):
                continue
            if arc.label is None:
                raise MissingImplementation("Output uniqueness currently requires epsilon-free paths.")
            evaluation.consume(bytes=32)
            arcs.append(OutputArc(arc.label, arc.output, arc.target))
        choices: list[tuple[int, ...]] = []
        for word, weight in finals:
            if weights.is_zero(weight, evaluation):
                continue
            evaluation.consume(operations=1, bytes=8)
            choices.append(word)
        rows.append(tuple(arcs))
        terminals.append(tuple(choices))
    return OutputGraph(domain, output, initial, tuple(rows), tuple(terminals))
