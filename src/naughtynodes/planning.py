"""Deferred lowering routes selected by representation and semantic capabilities."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, replace
from typing import cast

from naughtynodes.algorithms import KernelExtensions
from naughtynodes.foundation.capabilities import Capability, Providers
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import (
    Call,
    Evaluation,
    IRFacade,
    IRHandle,
    LoweringContract,
    OptimizationContract,
    Ref,
    ResourceBudget,
    Subject,
    validate_mapping,
)
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.foundation.registry import DefinitionKey, callable_types
from naughtynodes.foundation.semantics import SemanticBinding, SemanticMapping, observation_of
from naughtynodes.properties import Checkers, Property, Transformation, default_checkers, require


@dataclass(frozen=True, slots=True)
class Route:
    contract: LoweringContract
    supports: Callable[[Subject[object]], bool]
    apply: Callable[[Subject[object]], Subject[object]]
    priority: int
    preserves: frozenset[Property[object]]
    provides: tuple[Capability[object, object], ...]


@dataclass(frozen=True, slots=True)
class Preparation:
    contract: OptimizationContract
    supports: Callable[[Subject[object]], bool]
    apply: Callable[[Subject[object]], Subject[object]]
    requires: frozenset[Property[object]]
    establishes: frozenset[Property[object]]
    priority: int
    provides: tuple[Capability[object, object], ...]


type PreparationSteps = tuple[tuple[Preparation | Route, Subject[object]], ...]


def _verify_before(
    step: Preparation | Route, source: Subject[object], checkers: Checkers, evaluation: Evaluation
) -> None:
    if isinstance(step, Preparation):
        for property_ in step.requires:
            require(source, property_, checkers, evaluation)


def _verify_after(
    step: Preparation | Route, target: Subject[object], checkers: Checkers, evaluation: Evaluation
) -> None:
    completed = evaluation.snapshot(target)
    if isinstance(step, Preparation):
        for property_ in step.establishes:
            require(target, property_, checkers, evaluation)
    for capability in step.provides:
        capability.require(completed)
    evaluation.record(
        Diagnostic(
            "verified-preparation" if isinstance(step, Preparation) else "verified-lowering",
            str(step.contract.definition),
        )
    )


def _defer_checks(
    step: Preparation | Route, source: Subject[object], target: Subject[object], checkers: Checkers
) -> Subject[object]:
    """Bind registration promises to the actual Call, before its body and before publication."""
    if target is source or (
        isinstance(source, IRHandle) and isinstance(target, IRHandle) and source.reference is target.reference
    ):
        return target
    if not isinstance(step, Preparation) and not step.provides:
        return target
    if not isinstance(target, IRHandle) or target.reference.plan is None:
        raise ContractError("Deferred preparation verification requires a typed IR handle with a Call.")
    call = target.reference.plan

    def before(evaluation: Evaluation) -> None:
        _verify_before(step, source, checkers, evaluation)

    def after(snapshot: Snapshot[object], evaluation: Evaluation) -> None:
        # Check the completed snapshot without resolving the still-active result Ref.
        ready = replace(target, reference=Ref.ready(target.context, target.stage, snapshot, call.validate))
        _verify_after(step, ready, checkers, evaluation)

    return replace(
        target,
        reference=Ref.deferred(
            replace(
                call,
                prerequisites=(*call.prerequisites, before),
                postconditions=(*call.postconditions, after),
            )
        ),
    )


def validate_application(
    contract: LoweringContract | OptimizationContract, source: Subject[object], target: Subject[object]
) -> SemanticBinding:
    """A registration names the executed plan, including its exact prerequisite subject."""
    mapping = contract.semantic_mapping
    assert mapping is not None
    plan = target.reference.plan if isinstance(target, IRHandle) else None
    if plan is not None:
        if plan.contract != contract or not isinstance(source, IRHandle) or plan.inputs != (source.reference,):
            raise ContractError("Registered transformation and returned Call must have the same contract and input.")
    elif mapping.requires:
        raise ContractError("A conditional transformation requires a Call with bound executable obligations.")
    return validate_mapping(mapping, source, target)


@dataclass(frozen=True, slots=True)
class RouteCandidate[T: Subject[object]]:
    target: T
    rank: tuple[int, int]
    bindings: tuple[SemanticBinding, ...]
    steps: PreparationSteps = ()
    promised_properties: frozenset[Property[object]] = frozenset()
    promised_capabilities: tuple[Capability[object, object], ...] = ()

    @property
    def executable(self) -> bool:
        return all(binding.executable for binding in self.bindings)

    def verify(self, source: Subject[object], checkers: Checkers, evaluation: Evaluation) -> None:
        """Promises are verified on actual snapshots, never issued during cost estimation."""
        for step, following in self.steps:
            _verify_before(step, source, checkers, evaluation)
            _verify_after(step, following, checkers, evaluation)
            source = following

    def record_selection(self, evaluation: Evaluation) -> None:
        for step, _ in self.steps:
            evaluation.record(
                Diagnostic(
                    "selected-preparation" if isinstance(step, Preparation) else "selected-lowering",
                    str(step.contract.definition),
                )
            )


class PlanCache:
    """Share exact registered applications, retaining their registration and input for the query lifetime."""

    def __init__(self, *, checkers: Checkers | None = None, evidence: tuple[Subject[object], ...] = ()) -> None:
        self._plans: dict[tuple[int, int], tuple[Preparation | Route, Subject[object], Subject[object]]] = {}
        self._checkers = checkers
        self._evidence = evidence

    def apply(self, step: Preparation | Route, source: Subject[object]) -> Subject[object]:
        def construct() -> Subject[object]:
            target = step.apply(source)
            if self._checkers is None:
                return target
            target = _defer_checks(step, source, target, self._checkers)
            if isinstance(target, IRHandle) and target.reference.plan is not None:
                for view in self._evidence:
                    ir = view.ir if isinstance(view, IRFacade) else view
                    if isinstance(ir, IRHandle) and isinstance(source, IRHandle) and ir.reference is source.reference:
                        target = self._checkers.bind_inputs(target, view)
            return target

        if not step.contract.pure or (isinstance(source, IRHandle) and not source.reference.pure):
            return construct()
        identity = source.reference if isinstance(source, IRHandle) else source
        key = id(identity), id(step)
        if key not in self._plans:
            # Independent registrations may share a definition name. Keep both
            # owners alive so neither identity can be reused during this query.
            self._plans[key] = step, source, construct()
        return self._plans[key][2]


class Search[T: Subject[object]](Iterator[tuple[RouteCandidate[T], ...]]):
    """One search, with optional cooperative checkpoints between expansion steps."""

    def __init__(self, events: Iterator[tuple[RouteCandidate[T], ...] | None]) -> None:
        self._events = events

    def advance(self) -> tuple[RouteCandidate[T], ...] | None:
        return next(self._events)

    def __next__(self) -> tuple[RouteCandidate[T], ...]:
        while True:
            group = self.advance()
            if group is not None:
                return group


class Planner:
    def __init__(self) -> None:
        self.kernels = KernelExtensions()
        self.providers = Providers()
        self._routes: dict[tuple[type[Subject[object]], type[Subject[object]]], list[Route]] = {}
        self._definitions: set[DefinitionKey] = set()
        self._preparations: list[Preparation] = []

    def register_preparation[S: Subject[object], B](
        self,
        declaration: OptimizationContract | Transformation[B],
        transform: Callable[[S], S],
        *,
        establishes: tuple[Property[object], ...] = (),
        provides: tuple[Capability[object, object], ...] = (),
        requires: tuple[Property[object], ...] | None = None,
        supports: Callable[[S], bool] | None = None,
        priority: int = 0,
    ) -> None:
        """Register a condition repair; postconditions describe its complete planning purpose."""
        if isinstance(declaration, Transformation):
            if requires is not None:
                raise ContractError("A transformation already declares its required properties.")
            contract, requirements = declaration.contract, declaration.requires
        else:
            contract = declaration
            requirements = () if requires is None else requires
        parameters, result_type = callable_types(transform, arity=1)
        source_type = cast(type[S], parameters[0])
        if not issubclass(result_type, source_type):
            raise ContractError("Preparation annotations must preserve the representation type.")
        if (
            contract.definition in self._definitions
            or not (establishes or provides)
            or contract.semantic_mapping is None
        ):
            raise ContractError("Preparation requires a unique definition, observation mapping, and postconditions.")
        mapping = contract.semantic_mapping
        if not mapping.requires <= {property_.definition for property_ in requirements}:
            raise ContractError("Preparation observation preconditions must be bound to required properties.")

        def capable(source: Subject[object]) -> bool:
            return (
                isinstance(source, source_type)
                and source.stage == contract.output
                and mapping.accepts(observation_of(source))
                and (supports is None or supports(source))
            )

        def apply(source: Subject[object]) -> Subject[object]:
            if not isinstance(source, source_type):
                raise ContractError("Preparation source has the wrong representation.")
            result = transform(source)
            if (
                not isinstance(result, source_type)
                or result.stage != source.stage
                or result.context is not source.context
            ):
                raise ContractError("Preparation changed its representation, context, or IR stage.")
            if result is not source:
                validate_application(contract, source, result)
            elif mapping.requires:
                raise ContractError("A conditional preparation requires its own bound Call.")
            return result

        self._preparations.append(
            Preparation(contract, capable, apply, frozenset(requirements), frozenset(establishes), priority, provides)
        )
        self._definitions.add(contract.definition)

    def prepare[S: Subject[object]](
        self,
        source: S,
        requirements: tuple[Property[object], ...],
        checkers: Checkers,
        evaluation: Evaluation,
        *,
        capabilities: tuple[Capability[object, object], ...] = (),
    ) -> S:
        return self.satisfy(
            source, type(source), requirements, checkers, evaluation, capabilities=capabilities, stage=source.stage
        )

    def satisfy[T: Subject[object]](
        self,
        source: Subject[object],
        to: type[T],
        requirements: tuple[Property[object], ...],
        checkers: Checkers,
        evaluation: Evaluation,
        *,
        capabilities: tuple[Capability[object, object], ...] = (),
        stage: Stage | None = None,
    ) -> T:
        """Search the entire route, then verify every promised condition on executed snapshots."""
        reasons: list[str] = []
        for candidates in self.search(
            source, to, evaluation, requirements=requirements, capabilities=capabilities, checkers=checkers, stage=stage
        ):
            applicable: list[RouteCandidate[T]] = []
            for candidate in candidates:
                try:
                    candidate.verify(source, checkers, evaluation)
                    for property_ in requirements:
                        require(candidate.target, property_, checkers, evaluation)
                    for capability in capabilities:
                        capability.require(evaluation.snapshot(candidate.target))
                except (PreconditionError, MissingImplementation) as error:
                    error.raise_if_cleanup_failed()
                    reasons.append(str(error))
                    evaluation.record(Diagnostic("excluded-preparation", str(error)))
                else:
                    applicable.append(candidate)
            if len(applicable) > 1:
                raise ContractError("Ambiguous preparation plans at the same length and priority.")
            if applicable:
                applicable[0].record_selection(evaluation)
                return applicable[0].target
        message = "No meaning-preserving preparation has proven prerequisites: " + "; ".join(reasons)
        raise PreconditionError(message, diagnostic=Diagnostic("missing-preparation", message))

    def register[S: Subject[object], T: Subject[object]](
        self,
        contract: LoweringContract,
        lower: Callable[[S], T],
        *,
        supports: Callable[[S], bool] | None = None,
        priority: int = 0,
        preserves: tuple[Property[object], ...] = (),
        provides: tuple[Capability[object, object], ...] = (),
    ) -> None:
        """Register an annotated source-to-target function and its semantic contract."""
        parameters, result_type = callable_types(lower, arity=1)
        source_type, target_type = cast(type[S], parameters[0]), cast(type[T], result_type)
        key = (source_type, target_type)
        if source_type is target_type or contract.definition in self._definitions:
            raise ContractError("A lowering route must have a unique definition and connect different representations.")
        assert contract.output is not None and contract.inputs[0] is not None
        if self._reachable(contract.output, contract.inputs[0]):
            raise ContractError("A lowering route cannot introduce a cycle between IR representations.")

        def capable(source: Subject[object]) -> bool:
            return (
                isinstance(source, source_type)
                and source.stage == contract.inputs[0]
                and contract.semantic_mapping.accepts(observation_of(source))
                and (supports is None or supports(source))
            )

        def apply(source: Subject[object]) -> Subject[object]:
            if not isinstance(source, source_type) or source.stage != contract.inputs[0]:
                raise ContractError("Lowering source does not satisfy its declared contract.")
            result = lower(source)
            if not isinstance(result, target_type) or result.stage != contract.output:
                raise ContractError("Lowering returned the wrong representation or IR stage.")
            if result.context is not source.context:
                raise ContractError("Lowering changed the context without an explicit import operation.")
            validate_application(contract, source, result)
            return result

        self._routes.setdefault(key, []).append(
            Route(contract, capable, apply, priority, frozenset(preserves), provides)
        )
        self._definitions.add(contract.definition)

    def _reachable(self, source: Stage, target: Stage) -> bool:
        pending = [source]
        seen: set[Stage] = set()
        while pending:
            current = pending.pop()
            if current == target:
                return True
            if current not in seen:
                seen.add(current)
                for routes in self._routes.values():
                    for route in routes:
                        assert route.contract.output is not None
                        if route.contract.inputs[0] == current:
                            pending.append(route.contract.output)
        return False

    def search[T: Subject[object]](
        self,
        source: Subject[object],
        to: type[T],
        evaluation: Evaluation,
        *,
        accept: Callable[[T], bool] = lambda _: True,
        preparations: bool = True,
        requirements: tuple[Property[object], ...] = (),
        capabilities: tuple[Capability[object, object], ...] = (),
        cache: PlanCache | None = None,
        checkers: Checkers | None = None,
        stage: Stage | None = None,
    ) -> Search[T]:
        return Search(
            self._search(
                source, to, evaluation, accept, preparations, requirements, capabilities, cache, checkers, stage
            )
        )

    def _search[T: Subject[object]](
        self,
        source: Subject[object],
        to: type[T],
        evaluation: Evaluation,
        accept: Callable[[T], bool],
        preparations: bool,
        requirements: tuple[Property[object], ...],
        capabilities: tuple[Capability[object, object], ...],
        cache: PlanCache | None,
        checkers: Checkers | None,
        stage: Stage | None,
    ) -> Iterator[tuple[RouteCandidate[T], ...] | None]:
        """Yield one rank at a time; expand further only when the caller needs alternatives.

        Postconditions guide expansion but never constitute evidence. Opaque
        supports predicates retain a conservative fallback to other preparations.
        No-op results and exact shared applications do not create new paths.
        """

        def excluded(step: Preparation | Route, phase: str, error: MissingImplementation | PreconditionError) -> None:
            error.raise_if_cleanup_failed()
            evaluation.record(
                Diagnostic(
                    "excluded-preparation" if isinstance(step, Preparation) else "excluded-lowering",
                    str(step.contract.definition),
                    (("phase", phase), ("reason", str(error))),
                )
            )

        def accepts(candidate: T) -> bool:
            try:
                return accept(candidate)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                evaluation.record(
                    Diagnostic(
                        "excluded-candidate",
                        str(error),
                        (("stage", str(candidate.stage.definition)), ("representation", type(candidate).__name__)),
                    )
                )
                return False

        plans = PlanCache() if cache is None else cache
        evaluation.consume(operations=1, bytes=64)
        if isinstance(source, to) and (stage is None or source.stage == stage) and accepts(source):
            yield (RouteCandidate(source, (0, 0), ()),)
        else:
            yield None
        # Report search records, not Python allocator/peak RSS. Charge before construction.
        evaluation.consume(
            operations=1 + len(self._preparations) * max(1, len(self._preparations).bit_length()),
            bytes=64 + 24 * (len(self._routes) + len(self._preparations)),
        )
        yield None
        # Stage contracts are exact. Declared Python classes are lower bounds on
        # possible results: two unrelated bases may have a common subtype, even
        # one created by the adapter. Check types on actual candidates, never use
        # absence of a direct subclass relation to discard a route.
        reverse: dict[Stage, set[Stage]] = {}
        forward: dict[Stage, set[Stage]] = {}
        for group in self._routes.values():
            for route in group:
                origin, destination = route.contract.inputs[0], route.contract.output
                assert origin is not None and destination is not None
                evaluation.consume(operations=1, bytes=32)
                reverse.setdefault(destination, set()).add(origin)
                forward.setdefault(origin, set()).add(destination)
                yield None
        accessible: set[Stage] = {source.stage}
        pending = [source.stage]
        while pending:
            current = pending.pop()
            for destination in forward.get(current, ()):
                evaluation.consume(operations=1)
                if destination not in accessible:
                    accessible.add(destination)
                    pending.append(destination)
                yield None
        reachable = set(accessible) if stage is None else {stage}
        pending = [] if stage is None else [stage]
        while pending:
            current = pending.pop()
            for origin in reverse.get(current, ()):
                evaluation.consume(operations=1)
                if origin not in reachable:
                    reachable.add(origin)
                    pending.append(origin)
                yield None
        frontier: list[RouteCandidate[Subject[object]]] = [RouteCandidate(source, (0, 0), ())]
        routes: list[Route] = []
        for group in self._routes.values():
            evaluation.consume(operations=1 + len(group))
            routes.extend(
                route
                for route in group
                if route.contract.inputs[0] in accessible and route.contract.output in reachable
            )
            yield None
        stages = {source.stage, *(route.contract.output for route in routes)}
        repairs = [step for step in self._preparations if preparations and step.contract.output in stages]
        wanted = set(requirements)
        # Prerequisites of relevant repairs are useful before their consumers.
        changed = bool(wanted or capabilities)
        while changed:
            changed = False
            for step in repairs:
                evaluation.consume(operations=1)
                if (step.establishes & wanted or any(cap in capabilities for cap in step.provides)) and not (
                    step.requires <= wanted
                ):
                    wanted.update(step.requires)
                    changed = True
                yield None

        def relevant(step: Preparation) -> bool:
            return bool(step.establishes & wanted) or any(cap in capabilities for cap in step.provides)

        # Try known requirements, then representation changes. Repairs whose
        # purpose is hidden in supports remain available as a later fallback.
        steps: list[Preparation | Route] = [
            *(step for step in repairs if relevant(step)),
            *routes,
            *(step for step in repairs if not relevant(step)),
        ]
        seen: set[tuple[int, tuple[DefinitionKey, ...]]] = set()
        while frontier:
            matches: dict[tuple[int, int], list[RouteCandidate[T]]] = {}
            for candidate in frontier:
                evaluation.consume(operations=1)
                if (
                    candidate.steps
                    and isinstance(candidate.target, to)
                    and (stage is None or candidate.target.stage == stage)
                    and accepts(candidate.target)
                ):
                    matches.setdefault(candidate.rank, []).append(
                        RouteCandidate(
                            candidate.target,
                            candidate.rank,
                            candidate.bindings,
                            candidate.steps,
                            candidate.promised_properties,
                            candidate.promised_capabilities,
                        )
                    )
                yield None
            for rank in sorted(matches):
                yield tuple(matches[rank])
            following_frontier: list[RouteCandidate[Subject[object]]] = []
            for candidate in frontier:
                if candidate.target.stage not in reachable:
                    continue
                for step in steps:
                    evaluation.consume(operations=1)
                    try:
                        supported = step.supports(candidate.target)
                    except (MissingImplementation, PreconditionError) as error:
                        excluded(step, "applicability", error)
                        yield None
                        continue
                    if not supported:
                        continue
                    yield None
                    if (
                        isinstance(step, Preparation)
                        and step.establishes <= candidate.promised_properties
                        and all(cap in candidate.promised_capabilities for cap in step.provides)
                    ):
                        evaluation.record(
                            Diagnostic(
                                "excluded-preparation",
                                str(step.contract.definition),
                                (
                                    (
                                        "reason",
                                        "purpose already planned; promises still require execution and verification",
                                    ),
                                ),
                            )
                        )
                        continue
                    # Existing facts can discharge a repair's entire purpose.
                    # Do not start analysis or materialization merely to prune search.
                    if (
                        isinstance(step, Preparation)
                        and checkers is not None
                        and isinstance(candidate.target, IRHandle)
                        and candidate.target.reference.cached
                    ):
                        completed = evaluation.snapshot(candidate.target)
                        try:
                            satisfied = all(cap.resolve(completed) is not None for cap in step.provides)
                            if satisfied:
                                for property_ in step.establishes:
                                    if checkers.known(completed, property_, evaluation) is None:
                                        satisfied = False
                                        break
                        except (MissingImplementation, PreconditionError) as error:
                            error.raise_if_cleanup_failed()
                            # Failure to establish a repair's purpose means the
                            # repair is still needed, not that it is inapplicable.
                            satisfied = False
                            evaluation.record(
                                error.diagnostic.with_context(
                                    transformation=str(step.contract.definition), phase="postconditions"
                                )
                            )
                        if satisfied:
                            evaluation.record(
                                Diagnostic(
                                    "excluded-preparation",
                                    str(step.contract.definition),
                                    (("reason", "declared postconditions already hold"),),
                                )
                            )
                            continue
                    evaluation.consume(bytes=64 + 24 * (len(candidate.steps) + 1))
                    try:
                        following = plans.apply(step, candidate.target)
                    except (MissingImplementation, PreconditionError) as error:
                        excluded(step, "construction", error)
                        yield None
                        continue
                    identity = following.reference if isinstance(following, IRHandle) else following
                    # A repair may be needed again after another step invalidates its
                    # purpose. Only revisiting the same input is an actual cycle;
                    # fresh representations remain subject to the search budget.
                    evaluation.consume(operations=1 + len(candidate.steps))
                    ancestors = (source, *(previous for _, previous in candidate.steps))
                    if any(
                        identity is (previous.reference if isinstance(previous, IRHandle) else previous)
                        for previous in ancestors
                    ):
                        evaluation.record(Diagnostic("excluded-cycle", str(step.contract.definition)))
                        continue
                    assert step.contract.semantic_mapping is not None
                    binding = validate_mapping(step.contract.semantic_mapping, candidate.target, following)
                    path = (*candidate.steps, (step, following))
                    key = id(identity), tuple(previous.contract.definition for previous, _ in path)
                    if key in seen:
                        continue
                    seen.add(key)
                    following_frontier.append(
                        RouteCandidate(
                            following,
                            (candidate.rank[0] + 1, candidate.rank[1] - step.priority),
                            (*candidate.bindings, binding),
                            path,
                            (
                                frozenset(
                                    p
                                    for p in candidate.promised_properties
                                    if p.definition in step.contract.preserves
                                    or step.contract.preserves_dependencies(p.dependencies)
                                )
                                | step.establishes
                                if isinstance(step, Preparation)
                                else candidate.promised_properties & step.preserves
                            ),
                            step.provides,
                        )
                    )
            frontier = following_frontier

    def lower[T: Subject[object]](
        self,
        source: Subject[object],
        to: type[T],
        *,
        preserve_query: bool = False,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
        checkers: Checkers | None = None,
    ) -> T:
        evaluation = Evaluation.request(budget, evaluation)
        checks = default_checkers() if checkers is None else checkers
        checks.adopt_view(source, evaluation)
        plans = PlanCache(checkers=checks, evidence=(source,))
        source = source.ir if isinstance(source, IRFacade) else source
        for group in self.search(source, to, evaluation, cache=plans):
            candidates = [candidate for candidate in group if not preserve_query or candidate.executable]
            if candidates:
                return self._deferred_choice(source, to, tuple(candidates), plans, preserve_query)
        raise MissingImplementation(
            f"No lowering route from {type(source).__name__} to {to.__name__} has matching capabilities."
        )

    def _deferred_choice[T: Subject[object]](
        self,
        source: Subject[object],
        to: type[T],
        initial: tuple[RouteCandidate[T], ...],
        plans: PlanCache,
        preserve_query: bool,
    ) -> T:
        first = initial[0]
        target = first.target

        def incompatible() -> None:
            raise ContractError(
                "Lowering candidates have different declarations; use an explicit intermediate representation."
            )

        def identity(route: RouteCandidate[T]) -> bool:
            return observation_of(route.target) == observation_of(source) and all(
                b.source == b.target
                and b.inputs is None
                and b.results is None
                and b.observer is None
                and b.query is None
                for b in route.bindings
            )

        # Different observation correspondences need an explicit adapter, not
        # a run-time change of the declaration already handed to the caller.
        if (
            not first.steps
            or not isinstance(source, IRHandle)
            or not isinstance(target, IRHandle)
            or not target.reference.pure
            or not identity(first)
        ):
            if len(initial) > 1:
                incompatible()
            return target
        # Pin the registry for this immutable plan. Requests share constructed
        # applications, but restart the search under their own resource budget.
        planner = Planner()
        planner._routes = {key: list(value) for key, value in self._routes.items()}
        planner._preparations = list(self._preparations)
        planner._definitions = self._definitions.copy()

        def compatible(route: RouteCandidate[T]) -> bool:
            value = route.target
            return (
                isinstance(value, IRHandle)
                and type(value) is type(target)
                and value.reference.pure
                and identity(route)
                and all(
                    getattr(value, part.name) == getattr(target, part.name)
                    for part in fields(target)
                    if part.name != "reference"
                )
                and (not preserve_query or route.executable)
            )

        if not all(compatible(route) for route in initial):
            incompatible()

        def execute(request: Evaluation) -> Snapshot[object]:
            failure: MissingImplementation | PreconditionError | None = None
            attempted: set[int] = set()

            def attempt(route: RouteCandidate[T]) -> Snapshot[object] | None:
                nonlocal failure
                assert isinstance(route.target, IRHandle)
                reference = id(route.target.reference)
                if reference in attempted:
                    return None
                request.consume(operations=1, bytes=16)
                attempted.add(reference)
                try:
                    result = request.snapshot(route.target)
                except (MissingImplementation, PreconditionError) as error:
                    error.raise_if_cleanup_failed()
                    if failure is None:
                        failure = error
                    request.record(Diagnostic("excluded-lowering", str(error)))
                    return None
                return result

            def choose(group: tuple[RouteCandidate[T], ...]) -> Snapshot[object] | None:
                selected: Snapshot[object] | None = None
                chosen: RouteCandidate[T] | None = None
                for route in group:
                    if not compatible(route):
                        request.record(
                            Diagnostic(
                                "excluded-lowering", "Candidate changes the published representation or observation."
                            )
                        )
                        continue
                    completed = attempt(route)
                    if completed is not None:
                        if selected is not None:
                            raise ContractError("Multiple verified lowering routes have the same rank.")
                        selected = completed
                        chosen = route
                if selected is not None:
                    assert chosen is not None
                    chosen.record_selection(request)
                    return selected
                return None

            completed = choose(initial)
            if completed is not None:
                return completed
            for group in planner.search(source, to, request, cache=plans):
                completed = choose(group)
                if completed is not None:
                    return completed
            assert failure is not None
            raise failure

        assert source.observation is not None
        key = DefinitionKey("naughtynodes.planner", "lower")
        mapping = SemanticMapping.preserve(source.observation.meaning)
        contract = (
            OptimizationContract(key, (source.stage,), target.stage, semantic_mapping=mapping)
            if source.stage == target.stage
            else LoweringContract(key, (source.stage,), target.stage, mapping)
        )
        call = Call(
            source.context,
            contract,
            (source.reference,),
            execute,
            # Each attempted handle already checked its actual transformation
            # and publication boundary. Another candidate's validator does not apply.
            lambda _: None,
            observation=target.observation,
            candidates=tuple(cast(IRHandle[object], route.target).reference for route in initial),
        )
        return cast(T, replace(target, reference=Ref.deferred(call)))
