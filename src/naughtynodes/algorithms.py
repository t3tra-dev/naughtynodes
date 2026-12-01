"""Kernel dispatch by representation capabilities and proven prerequisites, independent of IR stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast

from naughtynodes.foundation.capabilities import Capability, validate_capabilities
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, IRHandle, Ref, ResourceBudget, Subject
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Continuation, Pending, ResultContract, observation_of
from naughtynodes.properties import Checkers, Property, default_checkers, require

type BindingCheck[B, A, R] = Callable[[Kernels[B, A, R]], None]


class KernelExtensions:
    """Host additions keyed by operation and IR stage; registration grants no proof authority."""

    def __init__(self) -> None:
        self._entries: dict[tuple[DefinitionKey, Stage], list[Kernels[object, object, object]]] = {}

    def register[B, A, R](self, kernels: Kernels[B, A, R]) -> None:
        key = kernels.operation, kernels.stage
        previous = self._entries.get(key, [])
        definitions = {entry.definition for group in previous for entry in group.implementations}
        if any(entry.definition in definitions for entry in kernels.implementations):
            raise ContractError("An operation kernel is already registered for this stage.")
        self._entries.setdefault(key, []).append(cast("Kernels[object, object, object]", kernels.copy()))

    def contains(self, operation: DefinitionKey, stage: Stage) -> bool:
        return bool(self._entries.get((operation, stage)))

    def extend[B, A, R](self, defaults: Kernels[B, A, R]) -> Kernels[B, A, R]:
        result = defaults.copy()
        for group in self._entries.get((defaults.operation, defaults.stage), ()):
            # The registered operation and stage identify one typed calling contract.
            result.extend(cast("Kernels[B, A, R]", group))
        return result


@dataclass(frozen=True, slots=True)
class StreamKernel[B, A, R]:
    """Explicit sequence contract; a batch argument predicate never proves stream applicability."""

    open: Callable[[Snapshot[B], Evaluation], Continuation[A, R]]
    supports: Callable[[Snapshot[B], Evaluation], bool] = lambda _s, _e: True
    check_chunk: Callable[[Snapshot[B], Continuation[A, R], A, bool, Evaluation], None] | None = None
    check_state: Callable[[Snapshot[B], Continuation[A, R], Evaluation], None] | None = None


class _CheckedStream[B, A, R]:
    def __init__(
        self,
        definition: DefinitionKey,
        contract: StreamKernel[B, A, R],
        snapshot: Snapshot[B],
        evaluation: Evaluation,
        result: ResultContract | None,
    ) -> None:
        self.definition, self.contract, self.snapshot, self.evaluation = definition, contract, snapshot, evaluation
        self.result = result
        self.query = None if result is None or result.query is None else result.query.open(evaluation)
        self.inner = contract.open(snapshot, evaluation)
        self._closed = False
        try:
            self._position = self.inner.position
            self._state("initial-state")
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def _failure(self, error: ContractError, phase: str) -> ContractError:
        diagnostic = error.diagnostic.with_context(kernel=str(self.definition), phase=phase)
        self.evaluation.record(diagnostic)
        return type(error)(str(error), diagnostic=diagnostic)

    def _state(self, phase: str) -> None:
        if (
            type(self.inner.position) is not int
            or self.inner.position < self._position
            or (phase == "initial-state" and self.inner.position != 0)
            or type(self.inner.pending_size) is not int
            or self.inner.pending_size < 0
        ):
            raise ContractError("Kernel continuation has invalid input progress.")
        if self.contract.check_state is not None:
            self.evaluation.consume(operations=1)
            try:
                self.contract.check_state(self.snapshot, self.inner, self.evaluation)
            except ContractError as error:
                raise self._failure(error, phase) from error

    @property
    def closed(self) -> bool:
        return self._closed or self.inner.closed

    @property
    def position(self) -> int:
        return self._position

    @property
    def pending_size(self) -> int:
        return 0 if self.closed else self.inner.pending_size

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_all((self.inner,), self.evaluation)

    def feed(self, value: A, *, final: bool = False) -> R | Pending:
        if self.closed:
            raise ContractError("Kernel stream is closed.")
        try:
            self._state("before-chunk")
            if self.query is not None:
                self.query.receive(value, self.evaluation)
            if self.contract.check_chunk is not None:
                self.evaluation.consume(operations=1)
                try:
                    self.contract.check_chunk(self.snapshot, self.inner, value, final, self.evaluation)
                except ContractError as error:
                    raise self._failure(error, "chunk") from error
            result = self.inner.feed(value, final=final)
            if isinstance(result, Pending) and (final or self.inner.closed):
                raise ContractError("A closed continuation must publish its terminal observation.")
            if self.result is not None and not isinstance(result, Pending):
                observation = observation_of(self.snapshot.body)
                if observation is None:
                    raise ContractError("A semantic result requires a declared observation.")
                self.result.check(observation.result, result, self.evaluation)
            if self.query is not None:
                self.query.publish(result, self.inner.position, final or self.inner.closed, self.evaluation)
            self._state("terminal-state" if final else "after-chunk")
            self._position = self.inner.position
            if final or self.inner.closed:
                self.close()
            return result
        except BaseException as error:
            close_all((self,), self.evaluation, failure=error)
            raise


@dataclass(frozen=True, slots=True)
class Kernel[B, A, R]:
    definition: DefinitionKey
    supports: Callable[[Snapshot[B]], bool]
    run: Callable[[Snapshot[B], A, Evaluation], R]
    requires: tuple[Property[object], ...] = ()
    priority: int = 0
    supports_argument: Callable[[Snapshot[B], A, Evaluation], bool] | None = None
    capabilities: tuple[Capability[B, object], ...] = ()
    stream: StreamKernel[B, A, R] | None = None
    estimate: Callable[[Snapshot[B], A, Evaluation], CostEstimate] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.requires) is not tuple or any(
            not isinstance(cast(object, item), Property) for item in self.requires
        ):
            raise ContractError("Kernel prerequisites require an immutable tuple of properties.")
        validate_capabilities(self.capabilities)
        if self.stream is not None and self.supports_argument is not None and self.stream.check_chunk is None:
            raise ContractError("An argument-restricted kernel needs an explicit streaming input contract.")

    def check_argument(self, snapshot: Snapshot[B], argument: A, evaluation: Evaluation, checkers: Checkers) -> bool:
        return self.supports_argument is None or self.supports_argument(snapshot, argument, evaluation)


@dataclass(frozen=True, slots=True)
class BinaryKernel[B, R](Kernel[B, Snapshot[B], R]):
    """A second snapshot has independent capabilities and prerequisites, checked before execution."""

    right_requires: tuple[Property[object], ...] = ()
    right_capabilities: tuple[Capability[B, object], ...] = ()

    def __post_init__(self) -> None:
        super(BinaryKernel, self).__post_init__()
        if type(self.right_requires) is not tuple or any(
            not isinstance(cast(object, item), Property) for item in self.right_requires
        ):
            raise ContractError("Right kernel prerequisites require an immutable tuple of properties.")
        validate_capabilities(self.right_capabilities)

    def check_argument(
        self, snapshot: Snapshot[B], argument: Snapshot[B], evaluation: Evaluation, checkers: Checkers
    ) -> bool:
        if argument.stage != snapshot.stage or argument.context is not snapshot.context:
            raise ContractError("Binary kernel operands must share their stage and context.")
        if not all(cap.resolve(argument) is not None for cap in self.right_capabilities):
            return False
        if not super(BinaryKernel, self).check_argument(snapshot, argument, evaluation, checkers):
            return False
        if self.right_requires:
            evaluation.consume(bytes=32)
            subject = IRHandle(Ref.ready(argument.context, argument.stage, argument, lambda _: None))
            for property_ in self.right_requires:
                require(subject, property_, checkers, evaluation)
        return True


class Kernels[B, A, R]:
    def __init__(
        self,
        operation: DefinitionKey,
        stage: Stage,
        *,
        inputs: DefinitionKey | Callable[[Snapshot[B], Evaluation], DefinitionKey] | None = None,
        result: ResultContract | Callable[[Snapshot[B], Evaluation], ResultContract] | None = None,
        prepare: Callable[[Kernels[B, A, R], Snapshot[B], Evaluation, BindingCheck[B, A, R]], Kernels[B, A, R]]
        | None = None,
    ) -> None:
        self.operation = operation
        self.stage = stage
        self.inputs = inputs
        self.result = result
        self._prepare = prepare
        self._entries: dict[DefinitionKey, Kernel[B, A, R]] = {}

    def extend(self, other: Kernels[B, A, R]) -> None:
        if (self.operation, self.stage, self.inputs, self.result, self._prepare) != (
            other.operation,
            other.stage,
            other.inputs,
            other.result,
            other._prepare,
        ):
            raise ContractError(
                "Kernel extensions must preserve the operation, stage and value representation contracts."
            )
        if self._entries.keys() & other._entries.keys():
            raise ContractError("An operation kernel is already registered for this stage.")
        self._entries.update(other._entries)

    def bind(
        self,
        snapshot: Snapshot[B],
        evaluation: Evaluation,
        accept: BindingCheck[B, A, R] = lambda _bound: None,
    ) -> Kernels[B, A, R]:
        """Prepare an applicable representation, retaining its contracts and executables together.

        Preparation may inspect providers, but must not open a continuation or run
        the requested algorithm. The returned registry belongs to this selection;
        its contracts and provider choices cannot change during execution.
        ``accept`` checks both representations and applicability, and may retain
        a selected executable without invoking it. It runs once per candidate.
        """
        if snapshot.stage != self.stage:
            raise ContractError("Kernel binding received the wrong IR stage.")
        checked: list[Kernels[B, A, R]] = []

        def check(bound: Kernels[B, A, R]) -> None:
            if bound.operation != self.operation or bound.stage != self.stage or bound._prepare is not None:
                raise ContractError("Kernel preparation must return a bound registry for the same operation and stage.")
            if callable(bound.inputs) or callable(bound.result):
                raise ContractError("Prepared kernel representations must be fixed for the selection.")
            accept(bound)
            evaluation.consume(bytes=8)
            checked[:] = [bound]

        if self._prepare is not None:
            bound = self._prepare(self, snapshot, evaluation, check)
        elif callable(self.result) or callable(self.inputs):
            bound = self.copy(evaluation=evaluation)
            bound.result = self.result_for(snapshot, evaluation)
            bound.inputs = self.inputs_for(snapshot, evaluation)
        else:
            bound = self
        if not checked or checked[0] is not bound:
            check(bound)
        return bound

    def result_for(self, snapshot: Snapshot[B], evaluation: Evaluation) -> ResultContract | None:
        """Bind representation-specific validation to the same snapshot the kernel executes."""
        if self._prepare is not None:
            return self.bind(snapshot, evaluation).result_for(snapshot, evaluation)
        contract = self.result
        return contract(snapshot, evaluation) if callable(contract) else contract

    def inputs_for(self, snapshot: Snapshot[B], evaluation: Evaluation) -> DefinitionKey | None:
        """Resolve the input interpretation declared by this snapshot's provider."""
        if self._prepare is not None:
            return self.bind(snapshot, evaluation).inputs_for(snapshot, evaluation)
        contract = self.inputs
        return contract(snapshot, evaluation) if callable(contract) else contract

    def register(self, kernel: Kernel[B, A, R]) -> None:
        if kernel.definition in self._entries:
            raise ContractError(f"Kernel already registered: {kernel.definition}.")
        self._entries[kernel.definition] = kernel

    @property
    def implementations(self) -> tuple[Kernel[B, A, R], ...]:
        return tuple(self._entries.values())

    @property
    def requirements(self) -> tuple[Property[object], ...]:
        """Search hints only; each selected kernel still verifies its own prerequisites."""
        return tuple(dict.fromkeys(property_ for entry in self._entries.values() for property_ in entry.requires))

    def copy(self, *, evaluation: Evaluation | None = None) -> Kernels[B, A, R]:
        if evaluation is not None:
            evaluation.consume(operations=len(self._entries), bytes=64 + 40 * len(self._entries))
        result = Kernels[B, A, R](
            self.operation, self.stage, inputs=self.inputs, result=self.result, prepare=self._prepare
        )
        result._entries.update(self._entries)
        return result

    @property
    def streamable(self) -> bool:
        return any(entry.stream is not None for entry in self._entries.values())

    def select_stream(
        self,
        source: Subject[B],
        evaluation: Evaluation,
        *,
        checkers: Checkers | None = None,
    ) -> Callable[[], Continuation[A, R]]:
        if self._prepare is not None:
            selected: Callable[[], Continuation[A, R]] | None = None

            def accept(bound: Kernels[B, A, R]) -> None:
                nonlocal selected
                selected = bound.select_stream(source, evaluation, checkers=checkers)

            self.bind(evaluation.snapshot(source), evaluation, accept)
            assert selected is not None
            return selected
        registry = Kernels[B, None, Continuation[A, R]](self.operation, self.stage)
        for entry in self._entries.values():
            if entry.stream is not None:
                contract = entry.stream

                def supports(snapshot: Snapshot[B], entry: Kernel[B, A, R] = entry) -> bool:
                    assert entry.stream is not None
                    evaluation.consume(operations=1)
                    return entry.supports(snapshot) and entry.stream.supports(snapshot, evaluation)

                def run(
                    snapshot: Snapshot[B],
                    _argument: None,
                    request: Evaluation,
                    contract: StreamKernel[B, A, R] = contract,
                    definition: DefinitionKey = entry.definition,
                ) -> Continuation[A, R]:
                    request.consume(bytes=64)
                    return _CheckedStream(definition, contract, snapshot, request, self.result_for(snapshot, request))

                registry.register(
                    Kernel(
                        entry.definition,
                        supports,
                        run,
                        entry.requires,
                        entry.priority,
                        capabilities=entry.capabilities,
                    )
                )
        return registry.select(source, None, evaluation, checkers=checkers)

    def select(
        self, source: Subject[B], argument: A, evaluation: Evaluation, *, checkers: Checkers | None = None
    ) -> Callable[[], R]:
        """Verify applicability without running the kernel; failures here allow another route."""
        if source.stage != self.stage:
            raise ContractError("Kernel dispatch received the wrong IR stage.")
        snapshot = evaluation.snapshot(source)
        if self._prepare is not None:
            selected_query: Callable[[], R] | None = None

            def accept(bound: Kernels[B, A, R]) -> None:
                nonlocal selected_query
                selected_query = bound.select(source, argument, evaluation, checkers=checkers)

            self.bind(snapshot, evaluation, accept)
            assert selected_query is not None
            return selected_query
        analyses = checkers if checkers is not None else default_checkers()
        reasons: list[str] = []
        unproven = False
        resource_shortfall = False
        for priority in sorted({entry.priority for entry in self._entries.values()}, reverse=True):
            applicable: list[Kernel[B, A, R]] = []
            for entry in self._entries.values():
                if entry.priority != priority:
                    continue
                evaluation.consume(operations=1)
                try:
                    if not (
                        entry.supports(snapshot)
                        and all(cap.resolve(snapshot) is not None for cap in entry.capabilities)
                    ):
                        continue
                    if not entry.check_argument(snapshot, argument, evaluation, analyses):
                        continue
                    for property_ in entry.requires:
                        require(source, property_, analyses, evaluation)
                except (MissingImplementation, PreconditionError) as error:
                    error.raise_if_cleanup_failed()
                    reasons.append(f"{entry.definition}: {error}")
                    unproven |= isinstance(error, PreconditionError)
                    evaluation.record(
                        error.diagnostic.with_context(kernel=str(entry.definition), phase="applicability")
                    )
                else:
                    applicable.append(entry)
            if any(entry.estimate is not None for entry in applicable):
                # Applicability is already established. Estimates cannot grant
                # properties, and an unknown estimate never removes a candidate.
                estimates: list[tuple[Kernel[B, A, R], CostEstimate]] = []
                for entry in applicable:
                    estimate = CostEstimate()
                    if entry.estimate is not None:
                        try:
                            with evaluation.allowance(ResourceBudget(max_operations=64, max_bytes=4096)):
                                estimate = entry.estimate(snapshot, argument, evaluation)
                        except (MissingImplementation, ResourceLimit) as error:
                            error.raise_if_cleanup_failed()
                            evaluation.record(
                                Diagnostic("kernel-estimate-unknown", str(entry.definition), (("reason", str(error)),))
                            )
                    if type(estimate) is not CostEstimate:
                        raise ContractError("Kernel estimators must return a CostEstimate.")
                    evaluation.record(
                        Diagnostic(
                            "estimated-kernel",
                            str(entry.definition),
                            (
                                ("operations", str(estimate.total(Workload()))),
                                ("additional_bytes", str(estimate.additional_bytes)),
                            ),
                        )
                    )
                    remaining = evaluation.remaining
                    if (
                        remaining.max_bytes is not None
                        and estimate.minimum_bytes > remaining.max_bytes
                        or remaining.max_states is not None
                        and estimate.minimum_states > remaining.max_states
                    ):
                        resource_shortfall = True
                        evaluation.record(
                            Diagnostic(
                                "excluded-kernel",
                                str(entry.definition),
                                (("reason", "required resource minimum exceeds the remaining budget"),),
                            )
                        )
                        continue
                    estimates.append((entry, estimate))
                if estimates:
                    best = min(estimate.rank(Workload()) for _, estimate in estimates)
                    applicable = [entry for entry, estimate in estimates if estimate.rank(Workload()) == best]
                else:
                    continue
            if len(applicable) > 1:
                raise ContractError(f"Ambiguous kernels for {self.operation} at priority {priority}.")
            if applicable:
                selected = applicable[0]

                def execute() -> R:
                    evaluation.record(
                        Diagnostic("selected-kernel", str(selected.definition), (("operation", str(self.operation)),))
                    )
                    contract = self.result_for(snapshot, evaluation)
                    query = None if contract is None or contract.query is None else contract.query.open(evaluation)
                    if query is not None:
                        query.receive(argument, evaluation)
                    result = selected.run(snapshot, argument, evaluation)
                    if contract is not None:
                        observation = observation_of(snapshot.body)
                        if observation is None:
                            raise ContractError("A semantic result requires a declared observation.")
                        contract.check(observation.result, result, evaluation)
                    if query is not None:
                        query.publish(result, None, True, evaluation)
                    return result

                return execute
        if resource_shortfall:
            raise ResourceLimit("Applicable kernels require more resources than remain.")
        if not unproven:
            message = "; ".join(reasons) or f"No kernel capabilities match {self.operation}."
            raise MissingImplementation(
                message,
                diagnostic=Diagnostic(
                    "missing-kernel",
                    message,
                    (("operation", str(self.operation)), ("stage", str(self.stage.definition))),
                ),
            )
        raise PreconditionError("No kernel has proven prerequisites: " + "; ".join(reasons))

    def run(self, source: Subject[B], argument: A, evaluation: Evaluation, *, checkers: Checkers | None = None) -> R:
        return self.select(source, argument, evaluation, checkers=checkers)()
