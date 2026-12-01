"""Layout checks for encoded snapshots; control locations are not necessarily configs."""

from naughtynodes._native import AcceptorTable, RegisterTable, ValueOutputTable, WeightedOutputTable, WeightedOutputView
from naughtynodes.encoded.acceptor import FINITE_STORAGE
from naughtynodes.encoded.registers import STORAGE as REGISTER_STORAGE
from naughtynodes.encoded.repr import STAGE, EncodedBody
from naughtynodes.encoded.scalar import bindings
from naughtynodes.encoded.transducer import RELABELLED_STORAGE, SUBSEQUENTIAL_STORAGE, SUBSEQUENTIAL_TABLE
from naughtynodes.encoded.value_output import STORAGE as VALUE_STORAGE
from naughtynodes.encoded.value_output import ValueLayout
from naughtynodes.encoded.weighted import STORAGE as NATURAL_STORAGE
from naughtynodes.encoded.weighted_output import STORAGE as WEIGHTED_STORAGE
from naughtynodes.encoded.weighted_output import VIEW_STORAGE, view_schema
from naughtynodes.encoded.word_pipeline import STORAGE as PIPELINE_STORAGE
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation.evaluation import Evaluation, IRHandle, Ref
from naughtynodes.foundation.ir import Attributes, Snapshot
from naughtynodes.foundation.native import from_integer
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.graph_analysis import FiniteGraph, GraphFacts
from naughtynodes.graph_analysis import analyze as analyze_graph
from naughtynodes.graph_analysis import install_checkers as install_graph_checkers
from naughtynodes.properties import (
    Analysis,
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Deterministic,
    Enumerable,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Premise,
    Property,
    Scope,
    Sequential,
    Terminating,
    Unambiguous,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.weights import weighted_output_schema
from naughtynodes.word_analysis import OutputArc, OutputGraph, PairedRuns, functional, paired_runs, unambiguous

_BUILTINS = (
    FINITE_STORAGE,
    SUBSEQUENTIAL_STORAGE,
    REGISTER_STORAGE,
    VALUE_STORAGE,
    NATURAL_STORAGE,
    RELABELLED_STORAGE,
)


def _pipeline_correspondence(
    sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
) -> bool:
    if not isinstance(target.body, EncodedBody) or target.body.storage.contract is not PIPELINE_STORAGE:
        return False
    payload = target.body.data
    assert isinstance(payload, WordPipeline)
    evaluation.consume(operations=len(sources))
    return len(sources) == len(payload.factors) and all(
        source is factor for source, factor in zip(sources, payload.factors, strict=True)
    )


def _weighted(snapshot: Snapshot[object]) -> bool:
    body = snapshot.body
    return (
        isinstance(body, EncodedBody)
        and any(body.storage.contract is c for c in (WEIGHTED_STORAGE, VIEW_STORAGE))
        and body.output_symbols is not None
        and body.schema
        == (
            view_schema(body.schema.input, body.output_symbols)
            if body.storage.contract is VIEW_STORAGE
            else weighted_output_schema(body.schema.input, body.output_symbols)
        )
        and isinstance(body.data, (WeightedOutputTable, WeightedOutputView))
    )


def _outputs(snapshot: Snapshot[object], _options: object, evaluation: Evaluation) -> tuple[PairedRuns, ...]:
    body = snapshot.body
    assert isinstance(body, EncodedBody) and body.output_symbols is not None
    data = body.data
    assert isinstance(data, (WeightedOutputTable, WeightedOutputView))
    tables = tuple(data.factors) if isinstance(data, WeightedOutputView) else (data,)
    results: list[PairedRuns] = []
    for table in tables:
        domain = body.schema.input.context.lookup_type(table.domain_id)
        output = body.schema.input.context.lookup_type(table.output_domain_id)
        rows: list[tuple[OutputArc, ...]] = []
        finals: list[tuple[tuple[int, ...], ...]] = []
        evaluation.consume(operations=table.state_count + table.transition_count, bytes=table.byte_count)
        for row, terminal in zip(table.rows, table.finals, strict=True):
            arcs: list[OutputArc] = []
            words: list[tuple[int, ...]] = []
            for arc in row:
                evaluation.consume(operations=1 + len(arc.weight.limbs), bytes=32 + 8 * len(arc.output))
                if from_integer(arc.weight):
                    arcs.append(OutputArc(arc.input, tuple(arc.output), arc.target))
            for choice in terminal:
                evaluation.consume(operations=1 + len(choice.weight.limbs), bytes=24 + 8 * len(choice.output))
                if from_integer(choice.weight):
                    words.append(tuple(choice.output))
            rows.append(tuple(arcs))
            finals.append(tuple(words))
        results.append(paired_runs(OutputGraph(domain, output, table.initial, tuple(rows), tuple(finals)), evaluation))
    return tuple(results)


OUTPUTS = Analysis(DefinitionKey("naughtynodes.encoded", "word-support"), STAGE, _outputs)


def _topology(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> GraphFacts:
    assert isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, AcceptorTable)
    table = snapshot.body.data
    evaluation.consume(
        operations=table.state_count + table.transition_count,
        bytes=96 + 64 * (table.state_count + 1) + 64 * table.transition_count,
    )
    offsets, targets, inputs, final_flags = table.offsets, table.targets, table.inputs, table.finals
    rows: list[tuple[int, ...]] = []
    epsilon: list[tuple[int, ...]] = []
    finals: set[int] = set()
    for state in range(table.state_count):
        start, stop = offsets[state], offsets[state + 1]
        evaluation.consume(operations=1 + 2 * (stop - start), bytes=64 + 24 * (stop - start))
        rows.append(tuple(targets[start:stop]))
        epsilon.append(tuple(targets[e] for e in range(start, stop) if inputs[e] == (1 << 32) - 1))
        if final_flags[state]:
            evaluation.consume(bytes=16)
            finals.add(state)
    evaluation.consume(bytes=96 + 8 * (2 * len(rows) + len(finals)))
    return analyze_graph(FiniteGraph(table.initial, tuple(rows), frozenset(finals), epsilon=tuple(epsilon)), evaluation)


FINITE_TOPOLOGY = Analysis(DefinitionKey("naughtynodes.encoded", "finite-topology"), STAGE, _topology)


def _deterministic(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
    body = snapshot.body
    assert isinstance(body, EncodedBody)
    if body.layout == SUBSEQUENTIAL_TABLE:
        # Its constructor validates real-time, disjoint input guards on every row.
        return Assessment(Verdict.PROVEN)
    table = body.data
    assert isinstance(table, AcceptorTable)
    evaluation.consume(operations=table.state_count + table.transition_count)
    offsets, inputs, targets = table.offsets, table.inputs, table.targets
    for state in range(table.state_count):
        successors: dict[int, int] = {}
        for edge in range(offsets[state], offsets[state + 1]):
            evaluation.consume(operations=1)
            label, target = inputs[edge], targets[edge]
            if label == (1 << 32) - 1:
                return Assessment(Verdict.REFUTED, "Epsilon transition.", state)
            if successors.setdefault(label, target) != target:
                return Assessment(Verdict.REFUTED, "Multiple successors for the same input.", state)
    return Assessment(Verdict.PROVEN)


def _enumerable_table(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
    # Published tables expose every row and finite symbol guards. Iterating rows
    # enumerates the whole graph; a finite graph search enumerates its reachable part.
    evaluation.consume(operations=1)
    return Assessment(Verdict.PROVEN)


def install_checkers(registry: Checkers | None = None) -> None:
    registry = default_checkers() if registry is None else registry
    for scope in Scope:
        definition = DefinitionKey("naughtynodes.encoded", f"enumerable.{scope.name}")
        if not registry.contains(definition):
            registry.register(
                Checker(
                    definition,
                    Enumerable.within(scope),
                    STAGE,
                    _enumerable_table,
                    supports=lambda s: (
                        isinstance(s.body, EncodedBody)
                        and s.body.storage.contract in (FINITE_STORAGE, SUBSEQUENTIAL_STORAGE, NATURAL_STORAGE)
                    ),
                ),
                trusted=True,
            )
    install_graph_checkers(
        registry,
        FINITE_TOPOLOGY,
        supports=lambda s: isinstance(s.body, EncodedBody) and s.body.storage.contract is FINITE_STORAGE,
        trusted=True,
    )
    for scope in Scope:
        definition = DefinitionKey("naughtynodes.encoded", f"epsilon-free.{scope.name}")
        if registry.contains(definition):
            continue

        def epsilon_free(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            body = snapshot.body
            assert isinstance(body, EncodedBody)
            evaluation.consume(operations=1)
            if body.storage.contract in (NATURAL_STORAGE, SUBSEQUENTIAL_STORAGE):
                # Publication validates one input event per edge. Final output
                # and zero weights do not change that layout guarantee.
                return Assessment(Verdict.PROVEN)
            table = body.data
            assert isinstance(table, AcceptorTable)
            evaluation.consume(
                operations=table.state_count + table.transition_count,
                bytes=32 * (table.state_count + 1) + 64 * table.transition_count,
            )
            offsets, inputs, targets = table.offsets, table.inputs, table.targets
            if scope is Scope.ALL_CONFIGS:
                for state in range(table.state_count):
                    evaluation.consume(operations=1, states=1)
                    for edge in range(offsets[state], offsets[state + 1]):
                        evaluation.consume(operations=1)
                        if inputs[edge] == (1 << 32) - 1:
                            return Assessment(Verdict.REFUTED, "An input-epsilon edge exists.", (state, targets[edge]))
            else:
                evaluation.consume(states=1, bytes=64)
                pending, seen = [table.initial], {table.initial}
                while pending:
                    state = pending.pop()
                    evaluation.consume(operations=1)
                    for edge in range(offsets[state], offsets[state + 1]):
                        evaluation.consume(operations=1)
                        target = targets[edge]
                        if inputs[edge] == (1 << 32) - 1:
                            return Assessment(
                                Verdict.REFUTED, "A reachable input-epsilon edge exists.", (state, target)
                            )
                        if target not in seen:
                            evaluation.consume(states=1, bytes=40)
                            seen.add(target)
                            pending.append(target)
            return Assessment(Verdict.PROVEN)

        registry.register(
            Checker(
                definition,
                EpsilonFree.within(scope),
                STAGE,
                epsilon_free,
                supports=lambda s: (
                    isinstance(s.body, EncodedBody)
                    and s.body.storage.contract in (FINITE_STORAGE, NATURAL_STORAGE, SUBSEQUENTIAL_STORAGE)
                ),
            ),
            trusted=True,
        )
    properties = (
        Functional,
        Sequential,
        *(p.within(scope) for p in (FiniteControl, FiniteConfigurations, Terminating) for scope in Scope),
    )
    for property_ in properties:
        definition = DefinitionKey(
            "naughtynodes.encoded", f"pipeline-{property_.definition.name}.{property_.scope.name}"
        )
        if registry.contains(definition):
            continue
        registry.register_derivation(
            Derivation(
                definition, property_, STAGE, (Premise(STAGE, (property_,)),), _pipeline_correspondence, repeated=True
            ),
            trusted=True,
        )

        def inspect_pipeline(
            snapshot: Snapshot[object], evaluation: Evaluation, *, definition: DefinitionKey = definition
        ) -> Assessment | Derive:
            assert isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, WordPipeline)
            factors = snapshot.body.data.factors
            evaluation.consume(operations=len(factors), bytes=64 * (len(factors) + 1))
            sources = tuple(IRHandle(Ref.ready(s.context, s.stage, s, lambda _: None)) for s in factors)
            target = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, sources, target)

        registry.register(
            Checker(
                definition,
                property_,
                STAGE,
                inspect_pipeline,
                supports=lambda s: isinstance(s.body, EncodedBody) and s.body.storage.contract is PIPELINE_STORAGE,
            ),
            trusted=True,
        )
    for property_ in (Sequential, *(Terminating.within(scope) for scope in Scope)):
        definition = DefinitionKey(
            "naughtynodes.encoded", f"real-time-{property_.definition.name}.{property_.scope.name}"
        )
        if not registry.contains(definition):
            registry.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: (
                        isinstance(s.body, EncodedBody)
                        and s.body.storage.contract in (SUBSEQUENTIAL_STORAGE, RELABELLED_STORAGE)
                    ),
                ),
                trusted=True,
            )
    for output_property, name in ((Functional, "functional"), (Unambiguous, "unambiguous")):
        definition = DefinitionKey("naughtynodes.encoded", name)
        if registry.contains(definition):
            continue

        def inspect_output(snapshot: Snapshot[object], evaluation: Evaluation, *, name: str = name) -> Assessment:
            assert isinstance(snapshot.body, EncodedBody)
            if snapshot.body.storage.contract in (SUBSEQUENTIAL_STORAGE, RELABELLED_STORAGE, VALUE_STORAGE):
                return Assessment(Verdict.PROVEN)
            if name == "unambiguous" and isinstance(snapshot.body.data, WeightedOutputView):
                return Assessment(Verdict.UNKNOWN, "Composition storage does not promise preservation of path choices.")
            runs = registry.analyze(OUTPUTS, snapshot, evaluation)
            if name == "unambiguous":
                return unambiguous(runs[0], evaluation)
            results = tuple(functional(run, evaluation) for run in runs)
            if isinstance(snapshot.body.data, WeightedOutputTable):
                return results[0]
            return (
                Assessment(Verdict.PROVEN)
                if all(r.verdict is Verdict.PROVEN for r in results)
                else Assessment(Verdict.UNKNOWN, "Factor functionality does not establish this composition.")
            )

        registry.register(
            Checker(
                definition,
                output_property,
                STAGE,
                inspect_output,
                supports=lambda s, name=name: (
                    isinstance(s.body, EncodedBody)
                    and (
                        s.body.storage.contract in (SUBSEQUENTIAL_STORAGE, RELABELLED_STORAGE)
                        or name == "functional"
                        and s.body.storage.contract is VALUE_STORAGE
                        or _weighted(s)
                    )
                ),
            ),
            trusted=True,
        )
    for scope in Scope:
        for property_ in (FiniteControl.within(scope), FiniteConfigurations.within(scope)):
            definition = DefinitionKey("naughtynodes.encoded", f"{property_.definition.name}.{scope.name}")
            if registry.contains(definition):
                continue

            def inspect(
                snapshot: Snapshot[object], evaluation: Evaluation, *, property_: Property[object] = property_
            ) -> Assessment:
                assert isinstance(snapshot.body, EncodedBody)
                if property_.definition == FiniteConfigurations.definition and any(
                    snapshot.body.storage.contract is c for c in (REGISTER_STORAGE, VALUE_STORAGE)
                ):
                    payload = snapshot.body.data
                    table = payload.table if isinstance(payload, ValueLayout) else payload
                    assert isinstance(table, (RegisterTable, ValueOutputTable))
                    domains = bindings(snapshot.body.schema, table.program, snapshot.body.output_symbols)
                    finite = all(k == 1 or k >= 2 and domains[k - 2].finite for k in table.program.kinds)
                    if finite:
                        return Assessment(Verdict.PROVEN)
                    if property_.scope is Scope.REACHABLE:
                        return Assessment(Verdict.UNKNOWN, "Finite control does not bound reachable field values.")
                    return Assessment(Verdict.REFUTED, "Config fields include an unbounded domain.")
                return Assessment(Verdict.PROVEN)

            registry.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    inspect,
                    supports=lambda snapshot: (
                        isinstance(snapshot.body, EncodedBody)
                        and (any(snapshot.body.storage.contract is c for c in _BUILTINS) or _weighted(snapshot))
                    ),
                ),
                trusted=True,
            )
    definition = DefinitionKey("naughtynodes.encoded", "deterministic")
    if not registry.contains(definition):
        registry.register(
            Checker(
                definition,
                Deterministic,
                STAGE,
                _deterministic,
                supports=lambda snapshot: (
                    isinstance(snapshot.body, EncodedBody)
                    and any(snapshot.body.storage.contract is c for c in (FINITE_STORAGE, SUBSEQUENTIAL_STORAGE))
                ),
            ),
            trusted=True,
        )
