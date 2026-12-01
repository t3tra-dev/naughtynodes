"""Weighted Machine emissions become an independent Encoded native table."""

from uuid import UUID

from naughtynodes._native import (
    WeightedOutputArc,
    WeightedOutputCursor,
    WeightedOutputTable,
    WeightedOutputView,
    WordWeight,
)
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.lowering import output_evidence
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.weighted_output import LAYOUT, STORAGE, VIEW_LAYOUT, VIEW_STORAGE, kernels, view_schema
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import closing
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import LoweringContract, Subject
from naughtynodes.foundation.native import charge, from_integer, limits, native_errors, to_integer
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.weighted_output import (
    WEIGHTED_CONFIGS,
    WEIGHTED_ENUMERATION,
    TableConfigs,
    WeightedComposition,
    WeightedConfigSource,
    WeightedOutputRelation,
    eliminate_epsilon,
    eliminate_relation,
    execution_kernels,
    factor_occurrences,
    materialize,
    open_configs,
    table_multiplicities,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers
from naughtynodes.semantics.weights import WEIGHTED_WORDS, WeightedOutputs, weighted_output_schema

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.weighted-output"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(WEIGHTED_WORDS),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    return source.observation is not None and source.observation.meaning == WEIGHTED_WORDS


def encode_table(relation: WeightedOutputRelation, evaluation: Evaluation) -> WeightedOutputTable:
    if not relation.epsilon_free:
        raise PreconditionError("Native weighted tables require epsilon elimination.")
    count = sum(map(len, relation.rows))
    if max(len(relation.rows), count) > (1 << 32) - 1:
        raise ResourceLimit("Weighted output control capacity exceeded.")
    symbols = integer_bytes = 0
    for row, finals in zip(relation.rows, relation.finals, strict=True):
        evaluation.consume(operations=1 + len(row) * max(1, len(row).bit_length()))
        for item in (*row, *finals):
            symbols += len(item.emission.word.indices)
            integer_bytes += 4 * ((item.weight.bit_length() + 31) // 32)
    evaluation.ensure_available(
        states=len(relation.rows),
        transitions=count,
        bytes=WeightedOutputTable.storage_size(
            len(relation.rows), count, sum(map(len, relation.finals)), symbols, integer_bytes
        ),
    )
    evaluation.consume(operations=symbols)
    rows: list[list[WeightedOutputArc]] = []
    for row in relation.rows:
        encoded: list[WeightedOutputArc] = []
        for arc in row:
            assert arc.input is not None
            encoded.append(
                WeightedOutputArc(arc.input, arc.target, arc.emission.word.indices, to_integer(arc.weight, evaluation))
            )
        rows.append(encoded)
    finals = tuple(
        tuple(WordWeight(final.emission.word.indices, to_integer(final.weight, evaluation)) for final in row)
        for row in relation.finals
    )
    table = WeightedOutputTable(
        relation.domain.context.native,
        relation.domain.identity,
        relation.output_domain.identity,
        relation.initial,
        rows,
        finals,
    )
    return table


def lower(
    source: MachineIR,
    *,
    enumeration: Capability[object, WeightedConfigSource] = WEIGHTED_ENUMERATION,
    planner: Planner | None = None,
) -> EncodedIR:
    if not supports(source):
        raise MissingImplementation("Weighted output lowering requires weighted-word observations.")
    schema = weighted_output_schema(source.schema.input, symbols_of(source.schema.output))
    if planner is not None:
        enumeration = planner.providers.extend(SOURCE_STAGE, enumeration)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        before = evaluation.snapshot(source)
        relation = materialize(before, evaluation, capability=enumeration)
        table = encode_table(relation, evaluation)
        owner = STORAGE.publish((schema, relation.output_domain), table, trusted_native=True)
        owner.observe(evaluation)
        after = evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))
        output_evidence.record(before, after)
        return after

    return EncodedIR.plan(source, CONTRACT, execute, schema=schema, layout=LAYOUT)


VIEW_CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.weighted-output-view"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(WEIGHTED_WORDS),
)


def lower_view(source: MachineIR, *, checkers: Checkers | None = None) -> EncodedIR:
    if not supports(source):
        raise MissingImplementation("Weighted views require weighted-word observations.")
    prepared = eliminate_epsilon(source, checkers=checkers)
    schema = view_schema(source.schema.input, symbols_of(source.schema.output))

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        before = evaluation.snapshot(prepared)
        relation = before.body.relation
        if isinstance(relation, WeightedComposition):
            provider = relation
        elif isinstance(relation, WeightedOutputRelation):
            provider = TableConfigs(relation)
        else:
            raise MissingImplementation("No native factor encoder for this weighted representation.")
        encoded: dict[UUID, WeightedOutputTable] = {}
        tables: list[WeightedOutputTable] = []
        for occurrence in factor_occurrences(provider, evaluation):
            if not isinstance(occurrence, TableConfigs):
                raise MissingImplementation("No native factor encoder for this weighted provider.")
            factor = occurrence.relation
            evaluation.consume(operations=1, bytes=16)
            if factor.identity not in encoded:
                table = encode_table(eliminate_relation(factor, evaluation), evaluation)
                STORAGE.publish((factor.schema, factor.output_domain), table, trusted_native=True).observe(evaluation)
                encoded[factor.identity] = table
            tables.append(encoded[factor.identity])
        evaluation.ensure_available(bytes=64 + 16 * len(tables))
        view = WeightedOutputView(tables)
        output = provider.output_domain
        owner = VIEW_STORAGE.publish((schema, output), view, trusted_native=True)
        owner.observe(evaluation)
        after = evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))
        output_evidence.record(before, after)
        return after

    return EncodedIR.plan(
        source, VIEW_CONTRACT, execute, schema=schema, layout=VIEW_LAYOUT, preparations=(prepared.reference,)
    )


def config_kernels(
    capability: Capability[object, WeightedConfigSource] = WEIGHTED_CONFIGS,
) -> Kernels[MachineBody, tuple[int, ...], WeightedOutputs]:
    """Adapter from semantic config providers to request-local native aggregation.

    Providers retain their immutable owners and compute only requested rows. Native
    code owns the output/weight frontier; no finite enumeration claim is needed.
    """
    registry = execution_kernels(capability)

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> WeightedOutputs:
        source = capability.require(snapshot)
        if snapshot.body.schema != source.schema:
            raise ContractError("Weighted traversal does not match its snapshot observation.")
        width = source.domain.context.domain_size(source.domain)
        output_width = source.output_domain.context.domain_size(source.output_domain)
        assert width is not None and output_width is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < width:
                message = "Weighted output input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        with closing(open_configs(source, evaluation), evaluation) as traversal:
            handles: list[int] = []
            indices: dict[int, int] = {}

            def intern(config: int) -> int:
                evaluation.consume(operations=1 + (config.bit_length() + 31) // 32)
                index = indices.get(config)
                if index is None:
                    if len(handles) >= 1 << 32:
                        raise ResourceLimit("Native weighted query config capacity exceeded.")
                    evaluation.consume(states=1, bytes=32 + (config.bit_length() + 7) // 8)
                    index = len(handles)
                    indices[config] = index
                    handles.append(config)
                return index

            def terminal_word(output: tuple[int, ...], weight: int) -> WordWeight:
                evaluation.consume(
                    operations=1 + len(output), bytes=32 + 4 * len(output) + (weight.bit_length() + 7) // 8
                )
                return WordWeight(output, to_integer(weight, evaluation))

            evaluation.consume(bytes=64)
            cursor = WeightedOutputCursor(output_width)
            initial = intern(traversal.initial)
            with native_errors(evaluation):
                step = cursor.start(initial, limits(evaluation))
            charge(evaluation, step.usage)
            for label in word:
                rows: list[list[WeightedOutputArc]] = []
                for index in step.configs:
                    evaluation.consume(operations=1, bytes=24)
                    row: list[WeightedOutputArc] = []
                    for arc in traversal.successors(handles[index], label, evaluation):
                        value = terminal_word(arc.emission.word.indices, arc.weight)
                        evaluation.consume(bytes=16)
                        row.append(WeightedOutputArc(label, intern(arc.target), value.output, value.weight))
                    rows.append(row)
                with native_errors(evaluation):
                    step = cursor.advance(label, rows, limits(evaluation))
                charge(evaluation, step.usage)
            finals: list[list[WordWeight]] = []
            for index in step.configs:
                evaluation.consume(operations=1, bytes=24)
                finals.append(
                    [
                        terminal_word(t.emission.word.indices, t.weight)
                        for t in traversal.terminal(handles[index], evaluation)
                    ]
                )
            with native_errors(evaluation):
                result = cursor.finish(finals, limits(evaluation))
            charge(evaluation, result.usage)
            entries: list[tuple[tuple[int, ...], int]] = []
            for entry in result.outputs:
                evaluation.consume(operations=1 + len(entry.output) + len(entry.weight.limbs))
                entries.append((tuple(entry.output), from_integer(entry.weight)))
            return WeightedOutputs(source.output_domain, tuple(entries))

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "weighted-config-frontier"),
            lambda _: True,
            run,
            capabilities=(capability,),
            priority=10,
        )
    )
    return registry


def install_execution(
    result: Execution[tuple[int, ...], WeightedOutputs],
    capability: Capability[object, WeightedConfigSource] = WEIGHTED_CONFIGS,
    *,
    enumeration: Capability[object, WeightedConfigSource] = WEIGHTED_ENUMERATION,
) -> None:
    def factors_of(source: Subject[object], evaluation: Evaluation) -> tuple[tuple[WeightedOutputRelation, int], ...]:
        body = evaluation.snapshot(source).body
        if not isinstance(body, MachineBody):
            return ()
        relation = body.relation
        if isinstance(relation, WeightedOutputRelation):
            evaluation.consume(operations=1, bytes=16)
            return ((relation, 1),)
        if isinstance(relation, WeightedComposition):
            return table_multiplicities(relation, evaluation) or ()
        return ()

    def provider_cost(
        _source: Subject[object], target: MachineIR, word: tuple[int, ...], _workload: Workload, evaluation: Evaluation
    ) -> CostEstimate:
        factors = factors_of(target, evaluation)
        if not factors:
            return CostEstimate()  # Extension providers need their own cost model, not a fictitious zero.
        depth = sum(count for _, count in factors)
        return CostEstimate(0, (len(word) + 1) * depth * 64, 64 * depth)

    result.register(
        DefinitionKey("naughtynodes.execution", "weighted-config-output"),
        MachineIR,
        config_kernels(capability),
        estimate=provider_cost,
    )

    reachable: dict[UUID, tuple[WeightedOutputRelation, int]] = {}

    def reachable_counts(factors: dict[UUID, WeightedOutputRelation], evaluation: Evaluation) -> dict[UUID, int | None]:
        evaluation.consume(operations=len(factors), bytes=32 * len(factors))
        counts: dict[UUID, int | None] = {
            identity: reachable[identity][1] if identity in reachable else None for identity in factors
        }
        remaining = evaluation.remaining
        # One bounded allowance for the entire candidate, not a fresh allowance per factor.
        trial = Evaluation(
            ResourceBudget(
                max_operations=min(4096, remaining.max_operations // 8)
                if remaining.max_operations is not None
                else 4096,
                max_states=min(256, remaining.max_states // 8) if remaining.max_states is not None else 256,
                max_bytes=min(65536, remaining.max_bytes // 8) if remaining.max_bytes is not None else 65536,
            )
        )
        try:
            for identity, factor in factors.items():
                if counts[identity] is not None:
                    continue
                trial.consume(states=1, bytes=48)
                pending, seen = [factor.initial], {factor.initial}
                for state in pending:
                    trial.consume(operations=1)
                    for arc in factor.rows[state]:
                        trial.consume(operations=1)
                        if arc.weight and arc.target not in seen:
                            trial.consume(states=1, bytes=48)
                            seen.add(arc.target)
                            pending.append(arc.target)
                reachable[identity] = factor, len(seen)
                counts[identity] = len(seen)
        except ResourceLimit:
            pass  # An unfinished size bound cannot exclude the candidate.
        finally:
            usage = trial.usage
            evaluation.consume(operations=usage.operations, states=usage.states, bytes=usage.bytes)
            evaluation.record(
                Diagnostic(
                    "cost-reachability",
                    "Bounded factor reachability analysis",
                    (
                        ("complete", str(all(v is not None for v in counts.values()))),
                        ("operations", str(usage.operations)),
                        ("states", str(usage.states)),
                        ("bytes", str(usage.bytes)),
                    ),
                )
            )
        return counts

    def estimate(
        source: Subject[object], target: EncodedIR, word: tuple[int, ...], workload: Workload, evaluation: Evaluation
    ) -> CostEstimate:
        cached = target.reference.cached
        if cached:
            body = evaluation.snapshot(target).body
            depth = len(body.data.factors) if isinstance(body.data, WeightedOutputView) else 1
            return CostEstimate(0, (len(word) + 1) * depth * (8 if target.layout == VIEW_LAYOUT else 4), 0)
        factors = factors_of(source, evaluation)
        if not factors:
            if target.layout == VIEW_LAYOUT:
                raise MissingImplementation("No native factor encoder for this weighted representation.")
            enumeration.require(evaluation.snapshot(source))
            return CostEstimate()
        unique = {factor.identity: factor for factor, _ in factors}
        depth = sum(count for _, count in factors)
        if target.layout == VIEW_LAYOUT:
            states = sum(len(factor.rows) for factor in unique.values())
            edges = sum(sum(map(len, factor.rows)) for factor in unique.values())
            setup, query = 16 * (states + edges), (len(word) + 1) * depth * 8
            allocation = sum(factor.byte_count for factor in unique.values()) + 64 + depth * 16
        else:
            enumeration.require(evaluation.snapshot(source))
            # An upper bound on finite product controls; reachability may make the actual table smaller.
            counts = reachable_counts(unique, evaluation) if workload.queries > 1 else {}
            states = 1
            for factor, count in factors:
                evaluation.consume(operations=1)
                size = counts.get(factor.identity) or len(factor.rows)
                # A shared definition may have exponentially many occurrences. Avoid
                # constructing a doubly exponential integer just to rank a candidate.
                bits = states.bit_length() + count * (size - 1).bit_length()
                if bits > 4096:
                    evaluation.record(
                        Diagnostic("unknown-cost", "Weighted Cartesian bound exceeds estimator precision.")
                    )
                    return CostEstimate(query_operations=(len(word) + 1) * 4)
                evaluation.consume(operations=bits, bytes=(bits + 7) // 8)
                states *= size**count
            width = source.context.domain_size(factors[0][0].domain)
            assert width is not None
            setup, query = states * max(1, width) * depth * 64, (len(word) + 1) * 4
            allocation = states * (64 + 40 * width)
        return CostEstimate(setup, query, allocation, state_upper_bound=states)

    # Distinct consumers keep both placements visible to cooperative candidate discovery.
    def preparation_budget(available: ResourceBudget) -> ResourceBudget:
        # Placement speculation is a policy of this consumer. Execution retains
        # interrupted candidates and retries them when alternatives do not work.
        def share(value: int | None) -> int | None:
            return None if value is None else value // 2

        return ResourceBudget(
            share(available.max_operations),
            share(available.max_states),
            share(available.max_transitions),
            share(available.max_bytes),
        )

    for layout, name in ((VIEW_LAYOUT, "weighted-word-view"), (LAYOUT, "weighted-word-table")):
        result.register(
            DefinitionKey("naughtynodes.execution", name),
            EncodedIR,
            kernels(),
            supports=lambda target, layout=layout: target.layout == layout,
            priority=10 if layout == VIEW_LAYOUT else -10,
            estimate=estimate,
            preparation_budget=preparation_budget,
        )
