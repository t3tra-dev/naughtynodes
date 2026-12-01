"""Typed, memoized dependency evaluation, independent of concrete IR stages."""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol, cast, runtime_checkable

from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import (
    ContextMismatch,
    ContractError,
    Diagnostic,
    DiagnosticError,
    MissingImplementation,
    ResourceLimit,
)
from naughtynodes.foundation.ir import Attribute, AttributeKey, Snapshot, Stage, attribute_key
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import (
    Correspondence,
    InputCorrespondence,
    Observation,
    QueryInterpretation,
    SemanticBinding,
    SemanticMapping,
    observation_of,
)


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    max_operations: int | None = None
    max_states: int | None = None
    max_transitions: int | None = None
    max_bytes: int | None = None

    def __post_init__(self) -> None:
        if any(
            value is not None and value < 0
            for value in (self.max_operations, self.max_states, self.max_transitions, self.max_bytes)
        ):
            raise ContractError("Resource limits must be nonnegative.")


@dataclass(frozen=True, slots=True)
class OperationContract:
    definition: DefinitionKey
    inputs: tuple[Stage | None, ...]
    output: Stage | None
    pure: bool = field(default=True, kw_only=True)
    materializes: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.inputs) is not tuple:
            raise ContractError("Operation inputs require an immutable tuple of stages.")
        if (
            not isinstance(cast(object, self.definition), DefinitionKey)
            or any(
                stage is not None and not isinstance(cast(object, stage), Stage)
                for stage in (*self.inputs, self.output)
            )
            or type(self.pure) is not bool
            or type(self.materializes) is not bool
        ):
            raise ContractError("Invalid operation identity, stages or execution declarations.")


@dataclass(frozen=True, slots=True)
class AnalysisContract(OperationContract):
    def __post_init__(self) -> None:
        OperationContract.__post_init__(self)
        if self.output is not None:
            raise ContractError("Analysis produces a result, not another IR stage.")


@dataclass(frozen=True, slots=True)
class OptimizationContract(OperationContract):
    preserves: frozenset[DefinitionKey] = field(default=frozenset(), kw_only=True)
    effects: frozenset[DefinitionKey] | None = field(default=None, kw_only=True)
    unchanged: frozenset[DefinitionKey] = field(default=frozenset(), kw_only=True)
    semantic_mapping: SemanticMapping | None = field(default=None, kw_only=True)
    # Nominal result guarantee, independent of the algorithm and preservation.
    # A declaration alone never establishes property Evidence.
    objective: DefinitionKey | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        OperationContract.__post_init__(self)
        if self.output is None or self.inputs != (self.output,):
            raise ContractError("Optimization must preserve the IR stage.")
        if self.objective is not None and type(self.objective) is not DefinitionKey:
            raise ContractError("Optimization objectives require a nominal definition.")
        for parts in (self.preserves, self.unchanged, *(() if self.effects is None else (self.effects,))):
            if type(parts) is not frozenset or any(type(key) is not DefinitionKey for key in parts):
                raise ContractError("Optimization declarations must be immutable sets of definition keys.")
        if self.effects is not None and not self.effects.isdisjoint(self.unchanged):
            raise ContractError("An optimization cannot change and retain the same component.")

    def preserves_dependencies(self, dependencies: frozenset[DefinitionKey] | None) -> bool:
        """Unknown components are not implicitly retained by an open set of effects."""
        return dependencies is not None and dependencies <= self.unchanged


@dataclass(frozen=True, slots=True)
class LoweringContract(OperationContract):
    semantic_mapping: SemanticMapping

    def __post_init__(self) -> None:
        OperationContract.__post_init__(self)
        if len(self.inputs) != 1 or self.inputs[0] is None or self.output is None or self.inputs[0] == self.output:
            raise ContractError("Lowering must map one IR stage to a different stage.")
        if not isinstance(cast(object, self.semantic_mapping), SemanticMapping):
            raise ContractError("Lowering must declare its semantic mapping.")


@dataclass(frozen=True, slots=True)
class LegalizationContract(LoweringContract):
    """A target adapter declares the observation semantics it preserves."""


@runtime_checkable
class Dependency(Hashable, Protocol):
    @property
    def pure(self) -> bool: ...

    @property
    def context(self) -> Context: ...

    @property
    def stage(self) -> Stage | None: ...

    @property
    def dependencies(self) -> tuple[Dependency, ...]: ...

    def execute(self, evaluation: Evaluation) -> object: ...


@dataclass(frozen=True, slots=True)
class Obligation:
    definition: DefinitionKey
    verify: Callable[[Evaluation], None]

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.definition), DefinitionKey) or not callable(self.verify):
            raise ContractError("An obligation needs a definition and an executable verifier.")


@dataclass(frozen=True, slots=True)
class Call[T]:
    context: Context
    contract: OperationContract
    inputs: tuple[Dependency, ...]
    execute: Callable[[Evaluation], T] | None
    validate: Callable[[T], None]
    prerequisites: tuple[Callable[[Evaluation], None], ...] = ()
    options: tuple[tuple[str, Attribute], ...] = field(default=(), compare=False)
    options_key: AttributeKey = field(init=False, repr=False)
    observation: Observation | None = field(default=None, kw_only=True)
    input_mapping: InputCorrespondence | None = field(default=None, kw_only=True)
    result_mapping: Correspondence | None = field(default=None, kw_only=True)
    result_observer: Correspondence | None = field(default=None, kw_only=True)
    reference_query: QueryInterpretation | None = field(default=None, kw_only=True)
    obligations: tuple[Obligation, ...] = field(default=(), kw_only=True)
    preparations: tuple[Dependency, ...] = field(default=(), kw_only=True)
    # Alternatives are explained and retained, but only the executor chooses
    # which one to evaluate. They are not eager dependency prerequisites.
    candidates: tuple[Dependency, ...] = field(default=(), kw_only=True)
    postconditions: tuple[Callable[[T, Evaluation], None], ...] = field(default=(), kw_only=True)
    binding: SemanticBinding | None = field(default=None, kw_only=True)
    semantic_steps: tuple[Dependency, ...] = field(default=(), kw_only=True)
    semantics: SemanticBinding | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        for name in (
            "inputs",
            "prerequisites",
            "obligations",
            "preparations",
            "candidates",
            "postconditions",
            "semantic_steps",
            "options",
        ):
            if type(getattr(self, name)) is not tuple:
                raise ContractError(f"Planned {name} require an immutable tuple.")
        if not isinstance(cast(object, self.contract), OperationContract):
            raise ContractError("A Call requires an operation contract.")
        if any(
            not isinstance(cast(object, part), Dependency)
            for part in (*self.inputs, *self.preparations, *self.semantic_steps, *self.candidates)
        ):
            raise ContractError("Planned dependencies must implement the dependency contract.")
        if (
            any(not isinstance(cast(object, item), Obligation) for item in self.obligations)
            or any(not callable(item) for item in self.prerequisites)
            or any(not callable(item) for item in self.postconditions)
            or (self.execute is not None and not callable(self.execute))
            or not callable(self.validate)
        ):
            raise ContractError("Planned conditions and execution must be executable declarations.")
        if any(
            type(option) is not tuple or len(option) != 2 or type(option[0]) is not str or not option[0]
            for option in self.options
        ):
            raise ContractError("Planned options require immutable pairs with nonempty string names.")
        object.__setattr__(self, "options_key", attribute_key(self.options))
        if len({name for name, _ in self.options}) != len(self.options):
            raise ContractError("Planned options cannot contain duplicate names.")
        if len(self.inputs) != len(self.contract.inputs):
            raise ContractError("Incorrect planned operation arity.")
        for operand, stage in zip(self.inputs, self.contract.inputs, strict=True):
            if operand.context is not self.context:
                raise ContextMismatch("A plan cannot combine independent contexts.")
            if operand.stage != stage:
                raise ContractError("Planned operand has the wrong IR stage.")
        if any(part.context is not self.context for part in self.preparations):
            raise ContextMismatch("Internal plans must share the call's context.")
        if any(part.context is not self.context or part.stage != self.contract.output for part in self.candidates):
            raise ContractError("Candidate declarations must share the result context and stage.")
        if isinstance(self.contract, (LoweringContract, OptimizationContract)):
            mapping = self.contract.semantic_mapping
            origin = observation_of(self.inputs[0])
            if mapping is None or origin is None:
                raise ContractError("A transformation requires a structured mapping and a source observation.")
            destination = self.observation or (origin if self.binding is None else self.binding.target)
            object.__setattr__(self, "observation", destination)
            if self.binding is None:
                binding = mapping.bind(
                    origin,
                    destination,
                    inputs=self.input_mapping,
                    results=self.result_mapping,
                    query=self.reference_query,
                    observer=self.result_observer,
                )
                object.__setattr__(self, "semantics", binding)
            elif (
                any(
                    p is not None
                    for p in (self.input_mapping, self.result_mapping, self.result_observer, self.reference_query)
                )
                or self.binding.mapping != mapping
                or self.binding.source != origin
                or self.binding.target != destination
            ):
                raise ContractError("A bound observation route must match the Call's contract and endpoints.")
            else:
                object.__setattr__(self, "semantics", self.binding)
            if not mapping.requires <= {obligation.definition for obligation in self.obligations}:
                raise ContractError("Semantic mapping prerequisites must be bound to executable obligations.")
        elif self.binding is not None:
            raise ContractError("Only transformations bind observation correspondences.")
        if self.semantic_steps:
            binding = self.semantics
            if binding is None or not binding.parts or len(self.semantic_steps) != len(binding.parts):
                raise ContractError("Composed transformations need one original Call per observation boundary.")
            if self.execute is not None:
                raise ContractError(
                    "A composed transformation publishes its last semantic step, without another executor."
                )
            previous = self.inputs[0]
            for step, part in zip(self.semantic_steps, binding.parts, strict=True):
                if not isinstance(step, Ref):
                    raise ContractError("Composed semantic steps must retain the original transformation Calls.")
                plan = cast(Ref[object], step).plan
                if (
                    plan is None
                    or len(plan.inputs) != 1
                    or plan.inputs[0] is not previous
                    or plan.semantics is not part
                ):
                    raise ContractError(
                        "Composed semantic steps must connect the exact input and bound Calls in order."
                    )
                previous = cast(Ref[object], step)
            if previous.stage != self.contract.output:
                raise ContractError("Composed semantic steps must reach the declared output stage.")
        elif self.semantics is not None and any(part.conditional for part in self.semantics.parts):
            raise ContractError("Conditional observation boundaries require their original semantic steps.")

    @property
    def preparation_dependencies(self) -> tuple[Dependency, ...]:
        # The last step depends on the preceding steps. The common DAG evaluator
        # checks each Call's obligations against its own actual input snapshot.
        return (*self.preparations, *self.semantic_steps[-1:])


@dataclass(frozen=True, slots=True)
class _Ready[T]:
    value: T


def _validate_result(value: object, context: Context, stage: Stage | None) -> None:
    if isinstance(value, Snapshot):
        snapshot = cast(Snapshot[object], value)
        if snapshot.context is not context or snapshot.stage != stage:
            raise ContractError("A result snapshot must match its declared context and IR stage.")
        snapshot.stage.validate_body(snapshot.body)
    elif stage is not None:
        raise ContractError("An IR operation must return a completed snapshot.")


def _result_observation(value: object) -> Observation | None:
    return observation_of(cast(Snapshot[object], value).body) if isinstance(value, Snapshot) else None


class Ref[T]:
    """The expression stays fixed; only successfully validated results are memoized."""

    def __init__(self, context: Context, stage: Stage | None, source: _Ready[T] | Call[T]) -> None:
        if isinstance(source, Call) and (source.context is not context or source.contract.output != stage):
            raise ContractError("Reference metadata disagrees with its computation plan.")
        if isinstance(source, _Ready):
            _validate_result(source.value, context, stage)
        self._context = context
        self._stage = stage
        self._source = source
        self._result: _Ready[T] | None = source if isinstance(source, _Ready) else None
        self._pure = isinstance(source, _Ready) or (
            source.contract.pure
            and all(operand.pure for operand in (*source.inputs, *source.preparation_dependencies, *source.candidates))
        )
        self._observation = source.observation if isinstance(source, Call) else _result_observation(source.value)

    @staticmethod
    def ready[R](context: Context, stage: Stage | None, value: R, validate: Callable[[R], None]) -> Ref[R]:
        validate(value)
        return Ref(context, stage, _Ready(value))

    @staticmethod
    def deferred[R](call: Call[R]) -> Ref[R]:
        return Ref(call.context, call.contract.output, call)

    @property
    def context(self) -> Context:
        return self._context

    @property
    def stage(self) -> Stage | None:
        return self._stage

    @property
    def pure(self) -> bool:
        return self._pure

    @property
    def observation(self) -> Observation | None:
        return self._observation

    @property
    def plan(self) -> Call[T] | None:
        return self._source if isinstance(self._source, Call) else None

    @property
    def cached(self) -> bool:
        return self._result is not None

    def peek(self) -> T | None:
        """Inspect completion metadata without executing or observing the result's resources."""
        return None if self._result is None else self._result.value

    def resolve(self, evaluation: Evaluation) -> T:
        return evaluation.resolve(self)

    def evaluate(self, evaluation: Evaluation) -> T:
        return evaluation.resolve(self)

    @property
    def dependencies(self) -> tuple[Dependency, ...]:
        if self._result is not None or isinstance(self._source, _Ready):
            return ()
        return self._source.inputs

    def prepare(self, evaluation: Evaluation) -> tuple[Dependency, ...]:
        """Evaluator hook: validate semantic operands before scheduling internal work."""
        if self._result is not None or isinstance(self._source, _Ready):
            return ()
        call = self._source
        for prerequisite in call.prerequisites:
            prerequisite(evaluation)
        for obligation in call.obligations:
            obligation.verify(evaluation)
        if call.execute is None and not call.semantic_steps:
            raise MissingImplementation(f"No kernel implemented for {call.contract.definition}.")
        return call.preparation_dependencies

    def execute(self, evaluation: Evaluation) -> T:
        """Evaluator hook; operands, obligations and internal plans have completed."""
        if self._result is not None:
            return self._result.value
        call = self._source
        if isinstance(call, _Ready):
            return call.value
        evaluation.consume(operations=1)
        if call.contract.materializes:
            evaluation.record(
                Diagnostic(
                    "materialization",
                    str(call.contract.definition),
                    (("stage", str(self.stage.definition) if self.stage is not None else "value"),),
                )
            )
        if call.semantic_steps:
            value = evaluation.resolve(cast(Ref[T], call.semantic_steps[-1]))
        else:
            assert call.execute is not None
            value = call.execute(evaluation)
        _validate_result(value, self.context, self.stage)
        call.validate(value)
        if self.stage is not None and self.observation is not None:
            if _result_observation(value) != self.observation:
                raise ContractError("Kernel result changed the declared observation semantics.")
        for postcondition in call.postconditions:
            postcondition(value, evaluation)
        if self.pure:
            evaluation.consume(bytes=16)
            self._result = _Ready(value)
        return value


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    operations: int = 0
    states: int = 0
    transitions: int = 0
    bytes: int = 0


@dataclass(frozen=True, slots=True)
class Request[T]:
    """A request-local computation that suspends while explicitly named dependencies run.

    Keys identify the same computation within one Evaluation. This is execution
    state, not an IR stage or a persistently memoized Call.
    """

    key: Hashable
    run: Callable[[Evaluation], Generator[Request[object], object, T]] = field(compare=False, hash=False)
    reusable: Callable[[object], bool] = field(default=lambda _: True, compare=False, hash=False)

    def __iter__(self) -> Generator[Request[object], object, T]:
        """Suspend a request callback with ``yield from dependency``, retaining its result type.

        Evaluation sends back only this exact request's completed result. The
        heterogeneous scheduler boundary is confined here, not at every caller.
        """
        return cast(T, (yield self))


@dataclass(slots=True)
class _Resume:
    routine: Generator[Request[object], object, object]
    dependency: Request[object] | None = None


class Evaluation:
    """One result request owns budgets and transient work, never an IR snapshot."""

    @staticmethod
    def request(budget: ResourceBudget | None = None, evaluation: Evaluation | None = None) -> Evaluation:
        """Use the caller's request or create one, rejecting conflicting resource settings."""
        if budget is not None and evaluation is not None:
            raise ContractError("Specify either a budget or an evaluation request.")
        return Evaluation(budget) if evaluation is None else evaluation

    def __init__(self, budget: ResourceBudget | None = None) -> None:
        self.budget = budget or ResourceBudget()
        self._active: set[Dependency | Request[object]] = set()
        self._results: dict[Dependency | Request[object], _Ready[object]] = {}
        self._observed: set[Hashable] = set()
        self._operations: int = 0
        self._states: int = 0
        self._transitions: int = 0
        self._bytes: int = 0
        self._diagnostics: list[Diagnostic] = []
        self._allowances: list[ResourceBudget] = []

    @contextmanager
    def allowance(self, budget: ResourceBudget) -> Generator[None]:
        """Bound additional work without losing request accounting, observations or completed dependencies."""
        usage = self.usage
        self._allowances.append(
            ResourceBudget(
                None if budget.max_operations is None else usage.operations + budget.max_operations,
                None if budget.max_states is None else usage.states + budget.max_states,
                None if budget.max_transitions is None else usage.transitions + budget.max_transitions,
                None if budget.max_bytes is None else usage.bytes + budget.max_bytes,
            )
        )
        try:
            yield
        finally:
            self._allowances.pop()

    def _limit(self, field: str) -> int | None:
        limits: list[int] = []
        for budget in (self.budget, *self._allowances):
            value: int | None = getattr(budget, field)
            if value is not None:
                limits.append(value)
        return min(limits) if limits else None

    def record(self, diagnostic: Diagnostic) -> None:
        self._diagnostics.append(diagnostic)

    @property
    def diagnostics(self) -> tuple[Diagnostic, ...]:
        return tuple(self._diagnostics)

    def completed[T](self, request: Request[T]) -> T | None:
        """Inspect completed request-local work without starting it."""
        result = self._results.get(request)
        return None if result is None else cast(T, result.value)

    def resolve[T](self, reference: Ref[T] | Request[T]) -> T:
        cached = self._results.get(reference)
        if cached is not None:
            # Entries are written only below, using this exact typed reference as the key.
            return cast(T, cached.value)
        # Operands -> obligations -> internal plans -> execution. All declared
        # work shares the same iterative scheduler, including nested preparations.
        # Bytes describe scheduler records, not allocator overhead or peak RSS.
        self.consume(bytes=64)
        pending: list[tuple[Dependency | Request[object], int | _Resume]] = []
        entered: set[Dependency | Request[object]] = set()
        routines: list[Generator[Request[object], object, object]] = []
        transient: list[Request[object]] = []

        def schedule(
            node: Dependency | Request[object],
            phase: int | _Resume,
            dependencies: tuple[Dependency | Request[object], ...] = (),
        ) -> None:
            self.consume(operations=len(dependencies), bytes=24 * (1 + len(dependencies)))
            pending.append((node, phase))
            pending.extend((operand, 0) for operand in reversed(dependencies))

        schedule(reference, 0)
        failure: BaseException | None = None
        try:
            while pending:
                node, phase = pending.pop()
                if node in self._results:
                    continue
                try:
                    if phase == 0:
                        if node in self._active:
                            raise ContractError("Cyclic evaluation dependency.")
                        self.consume(operations=1, bytes=64)
                        self._active.add(node)
                        entered.add(node)
                        if isinstance(node, Request):
                            self.consume(bytes=64)
                            routine = node.run(self)
                            routines.append(routine)
                            schedule(node, _Resume(routine))
                        else:
                            schedule(node, 1, node.dependencies)
                    elif isinstance(phase, _Resume):
                        assert isinstance(node, Request)
                        self.consume(operations=1)
                        try:
                            dependency = (
                                next(phase.routine)
                                if phase.dependency is None
                                else phase.routine.send(self._results[phase.dependency].value)
                            )
                        except StopIteration as completed:
                            value = cast(object, completed.value)
                            self.consume(bytes=32)
                            self._results[node] = _Ready(value)
                            if not node.reusable(value):
                                transient.append(node)
                            self._active.remove(node)
                            entered.remove(node)
                        else:
                            phase.dependency = dependency
                            schedule(node, phase, (dependency,))
                    elif phase == 1:
                        preparations = cast(Ref[object], node).prepare(self) if isinstance(node, Ref) else ()
                        schedule(cast(Dependency, node), 2, preparations)
                    else:
                        self.consume(bytes=32)
                        assert not isinstance(node, Request)
                        value = node.execute(self)
                        self._results[node] = _Ready(value)
                        self._active.remove(node)
                        entered.remove(node)
                except DiagnosticError as error:
                    if isinstance(node, Ref):
                        plan = cast(Ref[object], node).plan
                        if plan is not None:
                            from dataclasses import replace

                            error.diagnostic = replace(
                                error.diagnostic, path=(str(plan.contract.definition), *error.diagnostic.path)
                            )
                    self.record(error.diagnostic)
                    raise
            return cast(T, self._results[reference].value)
        except BaseException as error:
            failure = error
            raise
        finally:
            self._active.difference_update(entered)
            try:
                close_all(reversed(routines), self, failure=failure)
            finally:
                for request in transient:
                    self._results.pop(request, None)

    def snapshot[B](self, subject: Subject[B]) -> Snapshot[B]:
        snapshot = subject.inspect_snapshot(self)
        if snapshot.context is not subject.context or snapshot.stage != subject.stage:
            raise ContractError("Subject returned a snapshot outside its declared context or stage.")
        snapshot.stage.validate_body(snapshot.body)
        return snapshot

    @property
    def usage(self) -> ResourceUsage:
        return ResourceUsage(self._operations, self._states, self._transitions, self._bytes)

    @property
    def remaining(self) -> ResourceBudget:
        """Pass the current request's remaining limits to batch/native kernels."""

        def remaining(field: str, spent: int) -> int | None:
            limit = self._limit(field)
            return None if limit is None else limit - spent

        return ResourceBudget(
            remaining("max_operations", self._operations),
            remaining("max_states", self._states),
            remaining("max_transitions", self._transitions),
            remaining("max_bytes", self._bytes),
        )

    def ensure_available(self, *, operations: int = 0, states: int = 0, transitions: int = 0, bytes: int = 0) -> None:
        """Preflight bounded materialization before allocating its output."""
        if min(operations, states, transitions, bytes) < 0:
            raise ContractError("Resource usage cannot be negative.")
        counts = (
            self._operations + operations,
            self._states + states,
            self._transitions + transitions,
            self._bytes + bytes,
        )
        limits = (
            self._limit("max_operations"),
            self._limit("max_states"),
            self._limit("max_transitions"),
            self._limit("max_bytes"),
        )
        for name, count, limit in zip(("operations", "states", "transitions", "bytes"), counts, limits, strict=True):
            if limit is not None and count > limit:
                raise ResourceLimit(f"Resource budget exceeded: {name} ({count} > {limit}).")

    def consume(self, *, operations: int = 0, states: int = 0, transitions: int = 0, bytes: int = 0) -> None:
        self.ensure_available(operations=operations, states=states, transitions=transitions, bytes=bytes)
        self._operations += operations
        self._states += states
        self._transitions += transitions
        self._bytes += bytes

    def has_observed(self, identity: Hashable) -> bool:
        return identity in self._observed

    def observe(self, identity: Hashable, *, states: int = 0, transitions: int = 0, bytes: int = 0) -> None:
        if identity not in self._observed:
            self.consume(states=states, transitions=transitions, bytes=bytes)
            self._observed.add(identity)


class Subject[B](Protocol):
    @property
    def context(self) -> Context: ...

    @property
    def stage(self) -> Stage: ...

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[B]: ...


@runtime_checkable
class IRFacade(Protocol):
    """A model exposes its representation without registration in the compiler."""

    @property
    def ir(self) -> Subject[object]: ...


@dataclass(frozen=True, slots=True)
class IRHandle[B]:
    reference: Ref[Snapshot[B]]

    @property
    def observation(self) -> Observation | None:
        return self.reference.observation

    @property
    def context(self) -> Context:
        return self.reference.context

    @property
    def stage(self) -> Stage:
        stage = self.reference.stage
        if stage is None:
            raise ContractError("An IR handle requires an IR stage.")
        return stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[B]:
        snapshot = self.reference.resolve(evaluation)
        if snapshot.context is not self.context or snapshot.stage != self.stage:
            raise ContractError("Kernel returned a snapshot outside the declared context or stage.")
        return snapshot


def validate_mapping(mapping: SemanticMapping, source: object, target: object) -> SemanticBinding:
    from dataclasses import replace

    origin, destination = observation_of(source), observation_of(target)
    if origin is None or destination is None:
        raise ContractError("A transformation must expose both observation contracts.")
    binding = None
    if isinstance(target, IRHandle):
        plan = cast(IRHandle[object], target).reference.plan
        binding = plan.semantics if plan is not None else None
    return (
        mapping.bind(origin, destination)
        if binding is None
        else replace(binding, mapping=mapping, source=origin, target=destination)
    )


@dataclass(frozen=True, slots=True)
class PlanStep:
    index: int
    definition: DefinitionKey | None
    stage: Stage | None
    dependencies: tuple[int, ...]
    cached: bool
    materializes: bool
    observation: Observation | None
    prerequisites: tuple[DefinitionKey, ...]
    preparations: tuple[int, ...]
    candidates: tuple[int, ...] = ()


def explain[B](source: IRHandle[B] | Ref[B]) -> tuple[PlanStep, ...]:
    """Inspect the original Call DAG without evaluation, even after results have been cached."""
    root = source.reference if isinstance(source, IRHandle) else source
    pending: list[tuple[Dependency, bool]] = [(root, False)]
    active: set[int] = set()
    indices: dict[int, int] = {}
    steps: list[PlanStep] = []
    while pending:
        node, expanded = pending.pop()
        if id(node) in indices:
            continue
        reference = _as_reference(node)
        call = reference.plan if reference is not None else None
        inputs = call.inputs if call is not None else node.dependencies
        preparations = call.preparation_dependencies if call is not None else ()
        candidates = call.candidates if call is not None else ()
        dependencies = (*inputs, *preparations, *candidates)
        if not expanded:
            if id(node) in active:
                raise ContractError("Cyclic plan explanation.")
            active.add(id(node))
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(dependencies))
        else:
            index = len(steps)
            steps.append(
                PlanStep(
                    index,
                    call.contract.definition if call is not None else None,
                    node.stage,
                    tuple(indices[id(child)] for child in inputs),
                    reference.cached if reference is not None else False,
                    call.contract.materializes if call is not None else False,
                    observation_of(node),
                    tuple(item.definition for item in call.obligations) if call is not None else (),
                    tuple(indices[id(child)] for child in preparations),
                    tuple(indices[id(child)] for child in candidates),
                )
            )
            indices[id(node)] = index
            active.remove(id(node))
    return tuple(steps)


def _as_reference(node: object) -> Ref[object] | None:
    return cast(Ref[object], node) if isinstance(node, Ref) else None
