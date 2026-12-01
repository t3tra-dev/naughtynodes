"""Inspectable explicit pipelines and host-bound reproducers, over existing IRs.

Recipes name registered transformations; they are not a new IR or executable
Python serialization. Debug execution materializes each boundary using the same
Evaluation and never substitutes sampling for semantic proof.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal, cast

from naughtynodes.foundation import assembly
from naughtynodes.foundation.capabilities import Capability, validate_capabilities
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, DiagnosticError
from naughtynodes.foundation.evaluation import (
    Evaluation,
    LoweringContract,
    OptimizationContract,
    ResourceBudget,
    ResourceUsage,
    Subject,
)
from naughtynodes.foundation.ir import Attribute, Attributes, Snapshot, validate_attribute
from naughtynodes.foundation.registry import DefinitionKey, Registry, callable_types
from naughtynodes.planning import validate_application
from naughtynodes.properties import Checkers, Property, require


@dataclass(frozen=True, slots=True)
class StepOptions:
    values: Attributes = ()

    def __post_init__(self) -> None:
        validate_attribute(self.values)
        if type(self.values) is not tuple or any(
            type(item) is not tuple or len(item) != 2 or type(item[0]) is not str for item in self.values
        ):
            raise ContractError("Pipeline options must be immutable name/value pairs.")
        if len({name for name, _ in self.values}) != len(self.values):
            raise ContractError("Pipeline option names must be distinct.")


@dataclass(frozen=True, slots=True)
class Invocation:
    definition: DefinitionKey
    options: StepOptions = StepOptions()

    def __post_init__(self) -> None:
        if type(self.definition) is not DefinitionKey or type(self.options) is not StepOptions:
            raise ContractError("Pipeline invocations require a definition key and immutable options.")


@dataclass(frozen=True, slots=True)
class Recipe:
    steps: tuple[Invocation, ...]

    def __post_init__(self) -> None:
        if type(self.steps) is not tuple or any(type(step) is not Invocation for step in self.steps):
            raise ContractError("A pipeline recipe requires immutable invocations.")

    def data(self) -> Attribute:
        return tuple((assembly.key_data(step.definition), step.options.values) for step in self.steps)

    @classmethod
    def from_data(cls, data: Attribute) -> Recipe:
        steps: list[Invocation] = []
        for item in assembly.tuple_data(data):
            key, options = assembly.tuple_data(item, 2)
            steps.append(Invocation(assembly.read_key(key), StepOptions(cast(Attributes, options))))
        return cls(tuple(steps))


@dataclass(frozen=True, slots=True)
class _Operation:
    contract: LoweringContract | OptimizationContract
    source: type[Subject[object]]
    target: type[Subject[object]]
    apply: Callable[[Subject[object], StepOptions, Evaluation], Subject[object]]
    requires: tuple[Property[object], ...]
    establishes: tuple[Property[object], ...]
    provides: tuple[Capability[object, object], ...]


class PipelineRegistry:
    def __init__(self) -> None:
        self._operations = Registry[_Operation]()

    def register[S: Subject[object], T: Subject[object]](
        self,
        contract: LoweringContract | OptimizationContract,
        transform: Callable[[S, StepOptions, Evaluation], T],
        *,
        requires: tuple[Property[object], ...] = (),
        establishes: tuple[Property[object], ...] = (),
        provides: tuple[Capability[object, object], ...] = (),
    ) -> None:
        parameters, result = callable_types(transform, arity=3)
        if parameters[1:] != (StepOptions, Evaluation):
            raise ContractError("Pipeline functions require (source, StepOptions, Evaluation) annotations.")
        if contract.semantic_mapping is None:
            raise ContractError("Pipeline transformations require an observation mapping.")
        if any(type(items) is not tuple for items in (requires, establishes, provides)):
            raise ContractError("Pipeline conditions must be immutable tuples.")
        if any(not isinstance(cast(object, p), Property) for p in (*requires, *establishes)):
            raise ContractError("Pipeline conditions must be declared properties.")
        validate_capabilities(provides)
        if not contract.semantic_mapping.requires <= {p.definition for p in requires}:
            raise ContractError("Pipeline semantic prerequisites must be bound to required properties.")
        self._operations.register(
            contract.definition,
            _Operation(
                contract,
                cast(type[Subject[object]], parameters[0]),
                cast(type[Subject[object]], result),
                cast(Callable[[Subject[object], StepOptions, Evaluation], Subject[object]], transform),
                requires,
                establishes,
                provides,
            ),
        )

    def contains(self, definition: DefinitionKey) -> bool:
        return self._operations.get(definition) is not None

    def resolve(self, source: Subject[object], recipe: Recipe, evaluation: Evaluation) -> tuple[_Operation, ...]:
        current_type, current_stage = type(source), source.stage
        result: list[_Operation] = []
        for step in recipe.steps:
            evaluation.consume(operations=1, bytes=16)
            operation = self._operations.require(step.definition)
            if not issubclass(current_type, operation.source) or operation.contract.inputs != (current_stage,):
                raise ContractError(f"Pipeline endpoints do not connect at {step.definition}.")
            assert operation.contract.output is not None
            current_type, current_stage = operation.target, operation.contract.output
            result.append(operation)
        return tuple(result)


@dataclass(frozen=True, slots=True)
class StepTrace:
    invocation: Invocation
    before: Snapshot[object] | None
    after: Snapshot[object] | None
    elapsed_ns: int
    usage: ResourceUsage
    diagnostics: tuple[Diagnostic, ...]
    failure: str | None = None
    before_metrics: Attributes = ()
    after_metrics: Attributes = ()


@dataclass(frozen=True, slots=True)
class TracePolicy:
    snapshots: Literal["all", "failures", "none"] = "all"
    retain: tuple[DefinitionKey, ...] = ()

    def __post_init__(self) -> None:
        if self.snapshots not in ("all", "failures", "none") or type(self.retain) is not tuple:
            raise ContractError("Invalid pipeline trace retention policy.")
        if any(type(key) is not DefinitionKey for key in self.retain):
            raise ContractError("Retained pipeline steps require definition keys.")

    def keeps(self, definition: DefinitionKey, failure: str | None) -> bool:
        return (
            self.snapshots == "all"
            or definition in self.retain
            or (self.snapshots == "failures" and failure is not None)
        )


class PipelineRunner:
    def __init__(
        self,
        registry: PipelineRegistry,
        checkers: Checkers,
        *,
        trace_policy: TracePolicy = TracePolicy(),
        measure: Callable[[Snapshot[object], Evaluation], Attributes] | None = None,
    ) -> None:
        self.registry, self.checkers = registry, checkers
        self.trace_policy, self.measure = trace_policy, measure
        self._trace: list[StepTrace] = []
        self._running = False

    @property
    def trace(self) -> tuple[StepTrace, ...]:
        """Boundaries from the last run; snapshots follow the configured retention policy."""
        return tuple(self._trace)

    def run(self, source: Subject[object], recipe: Recipe, evaluation: Evaluation) -> Subject[object]:
        if self._running:
            raise ContractError("A pipeline runner cannot be reentered.")
        self._trace.clear()
        operations = self.registry.resolve(source, recipe, evaluation)
        self._running = True
        current = source
        try:
            self.checkers.adopt_view(source, evaluation)
            for invocation, operation in zip(recipe.steps, operations, strict=True):
                before: Snapshot[object] | None = None
                after: Snapshot[object] | None = None
                failure: str | None = None
                before_metrics: Attributes = ()
                after_metrics: Attributes = ()
                started, usage = perf_counter_ns(), evaluation.usage
                diagnostic_start = len(evaluation.diagnostics)
                try:
                    evaluation.consume(operations=1, bytes=128)
                    before = evaluation.snapshot(current)
                    if self.measure is not None:
                        before_metrics = StepOptions(self.measure(before, evaluation)).values
                    for condition in operation.requires:
                        require(current, condition, self.checkers, evaluation)
                    following = operation.apply(current, invocation.options, evaluation)
                    if (
                        not isinstance(following, operation.target)
                        or following.context is not current.context
                        or following.stage != operation.contract.output
                    ):
                        raise ContractError("Pipeline transformation returned an invalid representation.")
                    validate_application(operation.contract, current, following)
                    after = evaluation.snapshot(following)
                    if self.measure is not None:
                        after_metrics = StepOptions(self.measure(after, evaluation)).values
                    for condition in operation.establishes:
                        require(following, condition, self.checkers, evaluation)
                    for capability in operation.provides:
                        capability.require(after)
                    current = following
                except BaseException as error:
                    failure = error.diagnostic.code if isinstance(error, DiagnosticError) else type(error).__name__
                    evaluation.record(
                        Diagnostic("failed-pipeline-step", str(invocation.definition), (("failure", failure),))
                    )
                    raise
                finally:
                    end = evaluation.usage
                    self._trace.append(
                        StepTrace(
                            invocation,
                            before if self.trace_policy.keeps(invocation.definition, failure) else None,
                            after if self.trace_policy.keeps(invocation.definition, failure) else None,
                            perf_counter_ns() - started,
                            ResourceUsage(
                                end.operations - usage.operations,
                                end.states - usage.states,
                                end.transitions - usage.transitions,
                                end.bytes - usage.bytes,
                            ),
                            evaluation.diagnostics[diagnostic_start:],
                            failure,
                            before_metrics,
                            after_metrics,
                        )
                    )
            return current
        finally:
            self._running = False


@dataclass(frozen=True, slots=True)
class InputCodec[S: Subject[object]]:
    definition: DefinitionKey
    source_type: type[S]
    encode: Callable[[S, Evaluation], Attribute]
    decode: Callable[[Attribute, Evaluation], S]


class InputCodecs:
    def __init__(self) -> None:
        self._codecs = Registry[InputCodec[Subject[object]]]()

    def register[S: Subject[object]](self, codec: InputCodec[S]) -> None:
        self._codecs.register(codec.definition, cast(InputCodec[Subject[object]], codec))

    def require(self, definition: DefinitionKey) -> InputCodec[Subject[object]]:
        return self._codecs.require(definition)


@dataclass(frozen=True, slots=True)
class Reproducer:
    codec: DefinitionKey
    payload: Attribute
    recipe: Recipe
    budget: ResourceBudget
    metadata: Attributes = ()

    def __post_init__(self) -> None:
        StepOptions(self.metadata)

    @classmethod
    def capture[S: Subject[object]](
        cls,
        source: S,
        recipe: Recipe,
        codec: InputCodec[S],
        evaluation: Evaluation,
        *,
        budget: ResourceBudget = ResourceBudget(),
        metadata: Attributes = (),
    ) -> Reproducer:
        if not isinstance(source, codec.source_type):
            raise ContractError("Pipeline input does not match its registered codec.")
        payload = codec.encode(source, evaluation)
        validate_attribute(payload, evaluation)
        return cls(codec.definition, payload, recipe, budget, metadata)

    def dumps(self, evaluation: Evaluation) -> str:
        budget = self.budget
        return assembly.dumps(
            (
                assembly.key_data(self.codec),
                self.payload,
                self.recipe.data(),
                (budget.max_operations, budget.max_states, budget.max_transitions, budget.max_bytes),
                self.metadata,
            ),
            evaluation,
        )

    @classmethod
    def loads(cls, text: str, evaluation: Evaluation) -> Reproducer:
        fields = assembly.tuple_data(assembly.loads(text, evaluation))
        if len(fields) not in (4, 5):
            raise ContractError("Malformed pipeline reproducer.")
        codec, payload, recipe, raw_budget = fields[:4]
        metadata = () if len(fields) == 4 else cast(Attributes, assembly.tuple_data(fields[4]))
        limits = assembly.tuple_data(raw_budget, 4)
        if any(value is not None and (type(value) is not int or value < 0) for value in limits):
            raise ContractError("Malformed reproducer resource budget.")
        budget = ResourceBudget(*cast(tuple[int | None, int | None, int | None, int | None], limits))
        return cls(assembly.read_key(codec), payload, Recipe.from_data(recipe), budget, metadata)

    def replay(
        self,
        runner: PipelineRunner,
        codecs: InputCodecs,
        *,
        evaluation: Evaluation | None = None,
        expected_metadata: Attributes | None = None,
    ) -> Subject[object]:
        request = Evaluation(self.budget) if evaluation is None else evaluation
        if expected_metadata is not None:
            from naughtynodes.foundation.ir import attribute_key

            StepOptions(expected_metadata)
            if attribute_key(expected_metadata, request) != attribute_key(self.metadata, request):
                raise ContractError("Reproducer metadata differs from the expected environment or inputs.")
        codec = codecs.require(self.codec)
        source = codec.decode(self.payload, request)
        if not isinstance(source, codec.source_type):
            raise ContractError("Pipeline input codec returned the wrong representation.")
        return runner.run(source, self.recipe, request)
