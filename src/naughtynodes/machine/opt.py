"""Language-preserving finite machine transformations within the MachineIR stage."""

from collections.abc import Callable

from naughtynodes._native import FiniteAcceptor, Limits, StorageResult
from naughtynodes._native import determinize as native_determinize
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import Call, Evaluation, OptimizationContract, Ref
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import (
    CONFIGURATION,
    STAGE,
    TERMINALS,
    TRANSITIONS,
    FiniteRelation,
    MachineBody,
    MachineIR,
    validate_snapshot,
)
from naughtynodes.machine.rewriting import MachineRewriter
from naughtynodes.planning import PlanCache, Planner, RouteCandidate
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Checkers,
    Coaccessible,
    Deterministic,
    EpsilonFree,
    Passes,
    Property,
    Terminating,
    Transformation,
    default_checkers,
    require,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema

__all__ = [
    "DETERMINIZE",
    "MATERIALIZE_TABLE",
    "MINIMIZE",
    "TRIM",
    "TRIM_USEFUL",
    "determinize",
    "finite_kernels",
    "finite_table",
    "minimize",
    "trim",
    "trim_useful",
]

DETERMINIZE = OptimizationContract(
    DefinitionKey("naughtynodes", "machine.determinize"),
    (STAGE,),
    STAGE,
    preserves=frozenset({Deterministic.definition, EpsilonFree.definition}),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)
MINIMIZE = OptimizationContract(
    DefinitionKey("naughtynodes", "machine.minimize"),
    (STAGE,),
    STAGE,
    preserves=frozenset({Deterministic.definition, EpsilonFree.definition}),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
    objective=DefinitionKey("naughtynodes.acceptance", "minimum-partial-dfa-states"),
)
TRIM = OptimizationContract(
    DefinitionKey("naughtynodes.machine", "trim-unreachable"),
    (STAGE,),
    STAGE,
    preserves=frozenset(
        p.definition for p in (Deterministic, EpsilonFree, Acyclic, Accessible, Coaccessible, Terminating)
    ),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)

TRIM_USEFUL = OptimizationContract(
    DefinitionKey("naughtynodes.machine", "trim-useful"),
    (STAGE,),
    STAGE,
    preserves=frozenset(
        p.definition for p in (Deterministic, EpsilonFree, Acyclic, Accessible, Coaccessible, Terminating)
    ),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)

MATERIALIZE_TABLE = OptimizationContract(
    DefinitionKey("naughtynodes.machine", "materialize-table"),
    (STAGE,),
    STAGE,
    preserves=frozenset(
        p.definition for p in (Deterministic, EpsilonFree, Acyclic, Accessible, Coaccessible, Terminating)
    ),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


def finite_table(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    from naughtynodes.machine.operations import materialize

    def execute(_snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(MachineIR.from_storage(source.schema.input, materialize(source, evaluation)))

    passes = Passes[MachineBody]()
    passes.register(Transformation(MATERIALIZE_TABLE, execute), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            MATERIALIZE_TABLE.definition,
            lambda s: validate_snapshot(s, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )


def trim(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    """Remove unreachable locations; preserve the empty language and its initial location."""
    return _prune(source, TRIM, checkers)


def trim_useful(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    """Keep reachable productive locations; an empty language cannot meet this contract."""
    return _prune(source, TRIM_USEFUL, checkers)


def _prune(source: MachineIR, contract: OptimizationContract, checkers: Checkers | None) -> MachineIR:
    from naughtynodes.machine.analysis import FINITE_TOPOLOGY
    from naughtynodes.machine.operations import materialize
    from naughtynodes.machine.repr import FINITE_TABLE

    analyses = default_checkers() if checkers is None else checkers

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        explicit = source
        if FINITE_TABLE.resolve(snapshot) is None:
            explicit = MachineIR.from_storage(source.schema.input, materialize(source, evaluation))
        facts = analyses.analyze(FINITE_TOPOLOGY, evaluation.snapshot(explicit), evaluation)
        retained = facts.reachable
        if contract is TRIM_USEFUL:
            if facts.graph.initial not in facts.productive:
                raise PreconditionError("An empty accepted language cannot retain an initial coaccessible location.")
            evaluation.consume(operations=len(retained), bytes=32 + 8 * len(retained))
            retained = retained & facts.productive
        with MachineRewriter(explicit, evaluation) as rewriter:
            rewriter.retain_locations(rewriter.location(state) for state in retained)
            return evaluation.snapshot(rewriter.commit())

    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, execute), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            contract.definition,
            lambda value: validate_snapshot(value, source.context, source.schema),
            checkers=analyses,
        ),
        source.schema,
    )


def finite_kernels(
    contract: OptimizationContract,
    kernel: Callable[[FiniteAcceptor, Limits], StorageResult],
) -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    """A registry can add alternative representations or higher-priority kernels."""
    from naughtynodes.machine.predicate_product import finite_product, materialize_finite

    registry = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)

    def run(snapshot: Snapshot[MachineBody], argument: None, evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        storage = relation.storage if isinstance(relation, FiniteRelation) else materialize_finite(snapshot, evaluation)
        with native_errors(evaluation):
            result = kernel(storage, limits(evaluation))
        charge(evaluation, result.usage)
        return evaluation.snapshot(MachineIR.from_storage(snapshot.body.schema.input, result.storage))

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", contract.definition.name),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation) or finite_product(snapshot),
            run,
            (Deterministic,) if contract == MINIMIZE else (),
        )
    )
    return registry


def determinization_kernels() -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    return _boolean_kernels(DETERMINIZE)


def _boolean_kernels(contract: OptimizationContract) -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    from naughtynodes.machine.labels import (
        FINITE_BUILDER,
        FINITE_ENUMERATION,
        install_determinizer,
        install_minimizer,
    )

    if contract == MINIMIZE:
        from naughtynodes.machine.minimization import native_kernels

        dispatch = native_kernels()
    else:
        dispatch = finite_kernels(contract, native_determinize)
    install = install_minimizer if contract == MINIMIZE else install_determinizer
    install(dispatch, FINITE_ENUMERATION, FINITE_BUILDER, priority=-10)
    return dispatch


def _transform(
    source: MachineIR,
    contract: OptimizationContract,
    requires: tuple[Property[object], ...] = (),
    *,
    checkers: Checkers | None = None,
    kernels: Kernels[MachineBody, None, Snapshot[MachineBody]] | None = None,
    planner: Planner | None = None,
) -> MachineIR:
    schema = acceptor_schema(source.schema.input)
    if source.observation != schema.observation:
        raise ContractError("This transformation requires Boolean acceptance observation.")

    analyses = checkers if checkers is not None else default_checkers()
    dispatch = _boolean_kernels(contract) if kernels is None else kernels.copy()
    if kernels is None and planner is not None:
        dispatch = planner.kernels.extend(dispatch)
    if dispatch.operation != contract.definition or dispatch.stage != STAGE:
        raise ContractError("Kernel registry does not implement this transformation contract.")
    cache = PlanCache()

    def validate(snapshot: Snapshot[MachineBody]) -> None:
        validate_snapshot(snapshot, source.context, schema)

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        prepared = (
            source if planner is None else _prepare(source, dispatch, planner, analyses, requires, evaluation, cache)
        )

        def run(_snapshot: Snapshot[MachineBody], request: Evaluation) -> Snapshot[MachineBody]:
            return dispatch.run(prepared, None, request, checkers=analyses)

        # Prerequisites and evidence transfer belong to the actual prepared
        # snapshot. Its config type need not be the finite result's config type.
        return analyses.apply(
            Transformation(contract, run, requires),
            prepared,
            evaluation,
            validate,
            trusted=kernels is None and (planner is None or not planner.kernels.contains(contract.definition, STAGE)),
        )

    return MachineIR(
        Ref.deferred(
            Call(source.context, contract, (source.reference,), execute, validate, observation=schema.observation)
        ),
        schema,
    )


def _prepare(
    source: MachineIR,
    kernels: Kernels[MachineBody, None, Snapshot[MachineBody]],
    planner: Planner,
    checkers: Checkers,
    requires: tuple[Property[object], ...],
    evaluation: Evaluation,
    cache: PlanCache,
) -> MachineIR:
    """Select the actual input before the transformation's prerequisite boundary.

    Selection verifies each candidate without running its kernel. Preparations
    preserve input values and observation, while config representations may
    change. The caller declares and validates its result schema independently.
    """
    reasons: list[str] = []
    for group in planner.search(
        source,
        MachineIR,
        evaluation,
        requirements=tuple(dict.fromkeys((*requires, *kernels.requirements))),
        checkers=checkers,
        cache=cache,
        stage=STAGE,
    ):
        applicable: list[RouteCandidate[MachineIR]] = []
        for candidate in group:
            if candidate.target.observation != source.observation or any(
                b.inputs is not None or b.results is not None or b.observer is not None or b.query is not None
                for b in candidate.bindings
            ):
                message = "Transformation preparation requires unchanged value and observation domains."
                reasons.append(message)
                evaluation.record(Diagnostic("excluded-transform-preparation", message))
                continue
            try:
                candidate.verify(source, checkers, evaluation)
                for property_ in requires:
                    require(candidate.target, property_, checkers, evaluation)
                kernels.select(candidate.target, None, evaluation, checkers=checkers)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                reasons.append(str(error))
                evaluation.record(Diagnostic("excluded-transform-preparation", str(error)))
                continue
            applicable.append(candidate)
        if len(applicable) > 1:
            raise ContractError("Ambiguous transformation preparation routes.")
        if applicable:
            applicable[0].record_selection(evaluation)
            return applicable[0].target
    raise MissingImplementation("No applicable transformation preparation: " + "; ".join(reasons))


def determinize(
    source: MachineIR,
    *,
    checkers: Checkers | None = None,
    kernels: Kernels[MachineBody, None, Snapshot[MachineBody]] | None = None,
    planner: Planner | None = None,
) -> MachineIR:
    """Plan epsilon-closure subset construction into a reachable partial DFA."""
    return _transform(source, DETERMINIZE, checkers=checkers, kernels=kernels, planner=planner)


def minimize(
    source: MachineIR,
    *,
    checkers: Checkers | None = None,
    kernels: Kernels[MachineBody, None, Snapshot[MachineBody]] | None = None,
    planner: Planner | None = None,
) -> MachineIR:
    """Plan partial-DFA minimization, requiring evidence for this exact input snapshot."""
    return _transform(
        source,
        MINIMIZE,
        (Deterministic,),
        checkers=checkers,
        kernels=kernels,
        planner=planner,
    )
