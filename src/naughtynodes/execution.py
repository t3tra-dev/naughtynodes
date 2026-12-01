"""Semantic queries select deferred representations, then dispatch stage-local kernels."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import cast

from naughtynodes.algorithms import Kernels
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    DiagnosticError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, IRFacade, ResourceBudget, Subject
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import (
    Continuation,
    InputContinuation,
    ObservedChunk,
    Pending,
    QueryContract,
    QueryValidation,
    ResultContinuation,
    ResultContract,
    SemanticBinding,
    binding_steps,
    observation_of,
    observe_failure,
    validate_adapted_input,
)
from naughtynodes.planning import PlanCache, Planner, RouteCandidate
from naughtynodes.properties import Checkers, default_checkers


@dataclass(frozen=True, slots=True)
class Query[A, R]:
    definition: DefinitionKey
    execute: Callable[[A, Evaluation], R]

    def run(self, argument: A, evaluation: Evaluation) -> R:
        evaluation.consume(operations=1)
        evaluation.record(Diagnostic("selected-execution", str(self.definition)))
        return self.execute(argument, evaluation)


@dataclass(frozen=True, slots=True)
class _Choice[A, R]:
    definition: DefinitionKey
    prepare: Callable[[A, Evaluation], Callable[[], R]]
    priority: int
    rank: tuple[int, int]
    estimate: Callable[[A, Workload, Evaluation], CostEstimate] | None
    preparation_budget: Callable[[ResourceBudget], ResourceBudget] | None


def _query_contracts(
    bindings: tuple[SemanticBinding, ...], result: ResultContract, evaluation: Evaluation
) -> list[QueryContract | None]:
    """Identity results inherit their contract, including across changed input coordinates."""
    contracts: list[QueryContract | None] = []
    for binding in reversed(bindings):
        evaluation.consume(operations=1, bytes=8)
        if binding.observer is not None:
            if binding.observer.accepts != result.definition:
                raise ContractError("Result observer received a disconnected value representation.")
            result = binding.observer.result
        contracts.append(result.query if binding.inputs is not None or binding.observer is not None else None)
    contracts.reverse()
    return contracts


def estimation_allowance(available: ResourceBudget) -> ResourceBudget:
    """Advisory work may use a bounded share; this never caps preparation or execution."""

    def limit(value: int | None, ceiling: int) -> int:
        return ceiling if value is None else min(ceiling, value // 8)

    return ResourceBudget(
        max_operations=limit(available.max_operations, 4096),
        max_states=limit(available.max_states, 256),
        max_transitions=limit(available.max_transitions, 1024),
        max_bytes=limit(available.max_bytes, 65536),
    )


class Execution[A, R]:
    def __init__(
        self,
        meaning: DefinitionKey,
        planner: Planner,
        *,
        inputs: DefinitionKey,
        result: DefinitionKey,
        checkers: Checkers | None = None,
        lookahead: int = 32,
        estimation_budget: Callable[[ResourceBudget], ResourceBudget] = estimation_allowance,
    ) -> None:
        if type(lookahead) is not int or lookahead < 0:
            raise ContractError("Search lookahead must be a nonnegative number of cooperative steps.")
        self.lookahead = lookahead
        self.estimation_budget = estimation_budget
        self.meaning = meaning
        self._inputs = inputs
        self._result = result
        self.planner = planner
        self.checkers = default_checkers() if checkers is None else checkers
        self._implementations: dict[
            DefinitionKey,
            Callable[
                [Subject[object], Evaluation, PlanCache, bool, DefinitionKey, DefinitionKey],
                Iterator[list[_Choice[A, object]] | None],
            ],
        ] = {}

    @property
    def inputs(self) -> DefinitionKey:
        return self._inputs

    @property
    def result(self) -> DefinitionKey:
        return self._result

    def require_representation(self, inputs: DefinitionKey, result: DefinitionKey) -> None:
        """Bind a caller's value representation before its surface encoding or decoding runs."""
        if self.inputs != inputs or self.result != result:
            raise ContractError("Execution and caller require different input or result representations.")

    def _check_representations(
        self,
        bindings: tuple[SemanticBinding, ...],
        inputs: DefinitionKey,
        result: ResultContract,
        evaluation: Evaluation,
        caller_inputs: DefinitionKey,
        caller_result: DefinitionKey,
    ) -> None:
        def connect(actual: DefinitionKey, expected: DefinitionKey, boundary: str) -> None:
            evaluation.consume(operations=1)
            if actual != expected:
                message = f"Disconnected {boundary} value representations: {actual} -> {expected}."
                raise MissingImplementation(
                    message,
                    diagnostic=Diagnostic(
                        "representation-mismatch", message, (("actual", str(actual)), ("expected", str(expected)))
                    ),
                )

        current = caller_inputs
        for binding in bindings:
            if binding.inputs is not None:
                connect(current, binding.inputs.accepts, "input correspondence")
                current = binding.inputs.produces
        connect(current, inputs, "kernel input")
        current = result.definition
        for binding in reversed(bindings):
            if binding.observer is not None:
                connect(current, binding.observer.accepts, "result observer")
                current = binding.observer.result.definition
        connect(current, caller_result, "query result")

    def register[B, S: Subject[object], I, O](
        self,
        definition: DefinitionKey,
        representation: type[S],
        kernels: Kernels[B, I, O],
        *,
        supports: Callable[[S], bool] = lambda _: True,
        priority: int = 0,
        estimate: Callable[[Subject[object], S, A, Workload, Evaluation], CostEstimate] | None = None,
        preparation_budget: Callable[[ResourceBudget], ResourceBudget] | None = None,
    ) -> None:
        if definition in self._implementations:
            raise ContractError("Execution implementation is already registered.")
        if kernels.result is None:
            raise ContractError("Semantic execution requires an explicit result representation contract.")
        if kernels.inputs is None:
            raise ContractError("Semantic execution requires an explicit input representation contract.")
        dispatch = kernels.copy()

        def prepare(
            source: Subject[object],
            evaluation: Evaluation,
            cache: PlanCache,
            streaming: bool,
            caller_inputs: DefinitionKey,
            caller_result: DefinitionKey,
        ) -> Iterator[list[_Choice[A, object]] | None]:
            if streaming and not dispatch.streamable:
                return
            search = self.planner.search(
                source,
                representation,
                evaluation,
                accept=supports,
                cache=cache,
                requirements=dispatch.requirements,
                checkers=self.checkers,
                stage=dispatch.stage,
            )
            while True:
                try:
                    candidates = search.advance()
                except StopIteration:
                    return
                if candidates is None:
                    yield None
                    continue
                choices: list[_Choice[A, object]] = []
                for candidate in candidates:
                    if not candidate.executable:
                        continue
                    if streaming and any(not b.streamable for b in candidate.bindings):
                        evaluation.record(
                            Diagnostic("excluded-stream", "Observation correspondence has no continuation.")
                        )
                        continue
                    if candidate.target.stage != dispatch.stage:
                        raise ContractError("Execution representation and kernel stages differ.")

                    def prepare_query(
                        argument: A, evaluation: Evaluation, candidate: RouteCandidate[S] = candidate
                    ) -> Callable[[], object]:
                        candidate.verify(source, self.checkers, evaluation)
                        snapshot = evaluation.snapshot(cast(Subject[B], candidate.target))
                        bindings = binding_steps(candidate.bindings, evaluation)

                        prepared_inputs: list[tuple[object, Attribute]] = []
                        execute_query: Callable[[], object] | None = None

                        def accept(selected_dispatch: Kernels[B, I, O]) -> None:
                            nonlocal execute_query
                            inputs = selected_dispatch.inputs_for(snapshot, evaluation)
                            result = selected_dispatch.result_for(snapshot, evaluation)
                            if inputs is None or result is None:
                                raise ContractError("Semantic kernel binding requires input and result contracts.")
                            self._check_representations(
                                bindings, inputs, result, evaluation, caller_inputs, caller_result
                            )
                            result_contract = result
                            if streaming:
                                selected_stream = selected_dispatch.select_stream(
                                    cast(Subject[B], candidate.target),
                                    evaluation,
                                    checkers=self.checkers,
                                )

                                def open_stream() -> Continuation[object, object]:
                                    candidate.record_selection(evaluation)
                                    return Session(
                                        candidate.bindings,
                                        cast(Continuation[object, object], selected_stream()),
                                        evaluation,
                                        result=result_contract,
                                    )

                                execute_query = open_stream
                                return
                            value: object = argument
                            provenance: list[Attribute] = []
                            validations: list[QueryValidation | None] = []
                            try:
                                contracts = _query_contracts(bindings, result_contract, evaluation)
                                for index, (binding, contract) in enumerate(zip(bindings, contracts, strict=True)):
                                    validation = None if contract is None else contract.open(evaluation)
                                    if validation is not None:
                                        validation.receive(value, evaluation)
                                    validations.append(validation)
                                    if index == len(prepared_inputs):
                                        prepared = binding.prepare_input(value, evaluation)
                                        evaluation.consume(bytes=16)
                                        prepared_inputs.append((prepared.value, prepared.provenance))
                                    value, trace = prepared_inputs[index]
                                    evaluation.consume(bytes=8)
                                    provenance.append(trace)
                                selected = selected_dispatch.select(
                                    cast(Subject[B], candidate.target),
                                    cast(I, value),
                                    evaluation,
                                    checkers=self.checkers,
                                )
                            except DiagnosticError as error:
                                observe_failure(error, bindings[: len(provenance)], tuple(provenance), evaluation)
                                raise

                            def execute() -> R:
                                candidate.record_selection(evaluation)
                                remaining = len(bindings)
                                try:
                                    result: object = selected()
                                    for binding, trace, validation in zip(
                                        reversed(bindings),
                                        reversed(provenance),
                                        reversed(validations),
                                        strict=True,
                                    ):
                                        result = binding.observe_result(result, trace, evaluation)
                                        if validation is not None:
                                            validation.publish(result, None, True, evaluation)
                                        remaining -= 1
                                    return cast(R, result)
                                except DiagnosticError as error:
                                    observe_failure(
                                        error, bindings[:remaining], tuple(provenance[:remaining]), evaluation
                                    )
                                    raise

                            execute_query = execute

                        dispatch.bind(snapshot, evaluation, accept)
                        assert execute_query is not None
                        return execute_query

                    def estimate_cost(
                        argument: A, workload: Workload, evaluation: Evaluation, target: S = candidate.target
                    ) -> CostEstimate:
                        assert estimate is not None
                        return estimate(source, target, argument, workload, evaluation)

                    choices.append(
                        _Choice(
                            definition,
                            prepare_query,
                            priority,
                            candidate.rank,
                            None if estimate is None or streaming else estimate_cost,
                            preparation_budget,
                        )
                    )
                yield choices or None

        self._implementations[definition] = prepare

    def plan(
        self,
        source: Subject[object],
        *,
        workload: Workload = Workload(),
        inputs: DefinitionKey | None = None,
        result: DefinitionKey | None = None,
    ) -> Query[A, R]:
        """Bind the caller's concrete value formats; registrations remain shared across queries."""
        query = self._plan(
            source, workload=workload, streaming=False, inputs=inputs or self.inputs, result=result or self.result
        )
        return Query(query.definition, lambda argument, evaluation: cast(R, query.execute(argument, evaluation)))

    def stream(
        self,
        source: Subject[object],
        evaluation: Evaluation,
        *,
        inputs: DefinitionKey | None = None,
        result: DefinitionKey | None = None,
    ) -> Continuation[A, R]:
        """Select once, then retain kernel and input correspondence continuations for the request."""
        # No input argument exists yet. Stream preparation does not inspect this placeholder.
        return cast(
            Continuation[A, R],
            self._plan(
                source, workload=Workload(), streaming=True, inputs=inputs or self.inputs, result=result or self.result
            ).run(cast(A, None), evaluation),
        )

    def _plan(
        self,
        source: Subject[object],
        *,
        workload: Workload,
        streaming: bool,
        inputs: DefinitionKey,
        result: DefinitionKey,
    ) -> Query[A, object]:
        view = source
        source = source.ir if isinstance(source, IRFacade) else source
        observation = observation_of(source)
        if observation is None or observation.meaning != self.meaning:
            raise ContractError("Execution query and source observations differ.")
        if not self._implementations:
            raise MissingImplementation(f"No executable representation for observation {self.meaning}.")
        cache = PlanCache()

        def execute(argument: A, evaluation: Evaluation) -> object:
            self.checkers.adopt_view(view, evaluation)
            # Source ownership is shared by every candidate. It is part of the
            # request, never a speculative preparation's additional allowance.
            evaluation.snapshot(source)
            estimation_left = self.estimation_budget(evaluation.remaining)
            streams = [
                prepare(source, evaluation, cache, streaming, inputs, result)
                for prepare in self._implementations.values()
            ]
            pending: dict[int, list[tuple[_Choice[A, object], CostEstimate]]] = {}
            deferred: list[tuple[int, tuple[_Choice[A, object], CostEstimate]]] = []
            retrying = False
            reasons: list[str] = []
            resource_failure: ResourceLimit | None = None

            active = set(range(len(streams)))

            def estimate_choice(choice: _Choice[A, object]) -> CostEstimate:
                nonlocal estimation_left
                if choice.estimate is None:
                    return CostEstimate()
                before = evaluation.usage
                try:
                    with evaluation.allowance(estimation_left):
                        return choice.estimate(argument, workload, evaluation)
                except ResourceLimit as error:
                    error.raise_if_cleanup_failed()
                    evaluation.record(
                        Diagnostic(
                            "estimation-cutoff",
                            str(choice.definition),
                            (("reason", "advisory allowance exhausted; cost unknown, candidate retained"),),
                        )
                    )
                    return CostEstimate()
                finally:
                    after = evaluation.usage

                    def remaining(name: str) -> int | None:
                        maximum: int | None = getattr(estimation_left, f"max_{name}")
                        spent: int = getattr(after, name) - getattr(before, name)
                        return None if maximum is None else max(0, maximum - spent)

                    estimation_left = ResourceBudget(
                        *(remaining(name) for name in ("operations", "states", "transitions", "bytes"))
                    )

            def advance(index: int) -> None:
                try:
                    choices = next(streams[index])
                except StopIteration:
                    active.remove(index)
                    return
                if choices is None:
                    return
                estimates: list[tuple[_Choice[A, object], CostEstimate]] = []
                for choice in choices:
                    evaluation.consume(operations=1)
                    try:
                        estimate = estimate_choice(choice)
                    except (PreconditionError, MissingImplementation) as error:
                        error.raise_if_cleanup_failed()
                        reasons.append(str(error))
                        evaluation.record(
                            Diagnostic("excluded-execution", str(choice.definition), (("reason", str(error)),))
                        )
                        continue
                    evaluation.record(
                        Diagnostic(
                            "estimated-execution",
                            str(choice.definition),
                            (
                                ("operations", str(estimate.total(workload))),
                                ("queries", str(workload.queries)),
                                ("additional_bytes", str(estimate.additional_bytes)),
                                ("state_upper_bound", str(estimate.state_upper_bound)),
                            ),
                        )
                    )
                    available = evaluation.remaining
                    if (available.max_bytes is not None and estimate.minimum_bytes > available.max_bytes) or (
                        available.max_states is not None and estimate.minimum_states > available.max_states
                    ):
                        evaluation.record(
                            Diagnostic(
                                "excluded-execution",
                                str(choice.definition),
                                (
                                    ("reason", "required minimum layout allocation exceeds remaining budget"),
                                    ("minimum_bytes", str(estimate.minimum_bytes)),
                                    ("remaining_bytes", str(available.max_bytes)),
                                    ("minimum_states", str(estimate.minimum_states)),
                                    ("remaining_states", str(available.max_states)),
                                ),
                            )
                        )
                    else:
                        estimates.append((choice, estimate))
                if estimates:
                    pending[index] = estimates
                    return

            def discover() -> None:
                # Once a candidate is available, spend a bounded number of further
                # checkpoints comparing alternatives. No claim of global optimality.
                spent = 0
                while active.difference(pending):
                    for index in sorted(active.difference(pending)):
                        if (pending or deferred) and spent >= self.lookahead:
                            evaluation.record(
                                Diagnostic(
                                    "search-cutoff",
                                    "Select among discovered candidates",
                                    (
                                        ("reason", "bounded cooperative lookahead"),
                                        ("steps", str(spent)),
                                        ("unfinished", str(len(active.difference(pending)))),
                                    ),
                                )
                            )
                            return
                        had_candidates = bool(pending or deferred)
                        try:
                            advance(index)
                        except ResourceLimit as error:
                            error.raise_if_cleanup_failed()
                            if not (pending or deferred):
                                raise
                            active.remove(index)
                            evaluation.record(
                                Diagnostic("search-cutoff", "Resource cutoff; retain discovered candidates")
                            )
                            return
                        if had_candidates:
                            spent += 1

            def rank(
                pair: tuple[_Choice[A, object], CostEstimate],
            ) -> tuple[tuple[bool, int, bool, int], int, tuple[int, int]]:
                return pair[1].rank(workload), -pair[0].priority, pair[0].rank

            discover()
            while pending or deferred:
                if not pending:
                    # A cutoff says nothing about applicability. Retry retained
                    # candidates under the remaining request budget once the
                    # alternatives have been ruled out.
                    retrying = True
                    for index, pair in deferred:
                        pending.setdefault(index, []).append(pair)
                    deferred.clear()
                best = min(rank(pair) for group in pending.values() for pair in group)
                applicable: list[tuple[_Choice[A, object], Callable[[], object]]] = []
                exhausted: list[int] = []
                for index, group in pending.items():
                    remaining: list[tuple[_Choice[A, object], CostEstimate]] = []
                    for pair in group:
                        choice, _ = pair
                        if rank(pair) != best:
                            remaining.append(pair)
                            continue
                        alternatives = sum(len(items) for items in pending.values()) > 1
                        available = evaluation.remaining
                        trial = alternatives and not retrying and choice.preparation_budget is not None
                        allowance = (
                            choice.preparation_budget(available)
                            if trial and choice.preparation_budget is not None
                            else available
                        )
                        before = evaluation.usage
                        try:
                            with evaluation.allowance(allowance):
                                prepared = choice.prepare(argument, evaluation)
                        except ResourceLimit as error:
                            error.raise_if_cleanup_failed()
                            resource_failure = error
                            if not trial:
                                raise
                            deferred.append((index, pair))
                            reasons.append(str(error))
                            after = evaluation.usage
                            evaluation.record(
                                Diagnostic(
                                    "preparation-cutoff",
                                    str(choice.definition),
                                    (
                                        ("reason", "trial allowance exhausted; candidate retained for retry"),
                                        ("operations", str(after.operations - before.operations)),
                                        ("states", str(after.states - before.states)),
                                        ("transitions", str(after.transitions - before.transitions)),
                                        ("bytes", str(after.bytes - before.bytes)),
                                    ),
                                )
                            )
                        except (PreconditionError, MissingImplementation) as error:
                            error.raise_if_cleanup_failed()
                            reasons.append(str(error))
                            evaluation.record(error.diagnostic.with_context(implementation=str(choice.definition)))
                            evaluation.record(
                                Diagnostic("excluded-execution", str(choice.definition), (("reason", str(error)),))
                            )
                        else:
                            applicable.append((choice, prepared))
                    pending[index] = remaining
                    if not remaining:
                        exhausted.append(index)
                if len(applicable) > 1:
                    raise ContractError("Ambiguous execution costs, priorities and route ranks.")
                if applicable:
                    choice, run = applicable[0]
                    evaluation.record(
                        Diagnostic(
                            "selected-execution",
                            str(choice.definition),
                            (
                                (
                                    "reason",
                                    "lowest discovered estimate after bounded cooperative lookahead",
                                ),
                            ),
                        )
                    )
                    return run()
                for index in exhausted:
                    pending.pop(index, None)
                discover()
            if resource_failure is not None:
                raise resource_failure
            raise MissingImplementation(
                "No execution candidate satisfies its resource and semantic conditions: " + "; ".join(reasons)
            )

        return Query(DefinitionKey("naughtynodes.execution", "selection"), execute)


class Session:
    """Selected sequence execution with source-coordinate progress and bounded provenance lifetime."""

    def __init__(
        self,
        bindings: tuple[SemanticBinding, ...],
        kernel: Continuation[object, object],
        evaluation: Evaluation,
        *,
        result: ResultContract,
    ) -> None:
        self.bindings: tuple[SemanticBinding, ...] = ()
        self.kernel = kernel
        self.evaluation = evaluation
        self.adapters: list[InputContinuation | None] = []
        self.observers: list[ResultContinuation | None] = []
        self.committed: list[int] = []
        self.input_positions: list[int] = []
        self.validations: list[QueryValidation | None] = []
        self._position = 0
        self._closed = False
        try:
            self.bindings = bindings = binding_steps(bindings, evaluation)
            contracts = _query_contracts(bindings, result, evaluation)
            for binding, contract in zip(bindings, contracts, strict=True):
                if not binding.streamable:
                    raise ContractError("Observation correspondence has no streaming contract.")
                evaluation.consume(operations=1, bytes=16)
                if binding.inputs is None:
                    self.adapters.append(None)
                else:
                    assert binding.inputs.stream is not None
                    self.adapters.append(binding.inputs.stream(evaluation))
                observer = binding.observer
                self.validations.append(None if contract is None else contract.open(evaluation))
                self.observers.append(
                    None if observer is None or observer.stream is None else observer.stream(evaluation)
                )
                self.committed.append(0)
                self.input_positions.append(0)
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def position(self) -> int:
        return self._position

    @property
    def pending_size(self) -> int:
        if self.closed:
            return 0
        for index, adapter in enumerate(self.adapters):
            if adapter is not None:
                return adapter.pending_size + self.input_positions[index] - self._position
        return self.kernel.pending_size + self.kernel.position - self._position

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        adapters, observers = self.adapters, self.observers
        self.adapters, self.observers = [], []
        close_all((self.kernel, *adapters, *observers), self.evaluation)

    def feed(self, value: object, *, final: bool = False) -> object:
        if self.closed:
            raise ContractError("Execution stream is closed.")
        request = self.evaluation
        traces: list[Attribute] = []
        remaining: int | None = None
        try:
            for adapter, validation in zip(self.adapters, self.validations, strict=True):
                request.consume(operations=1, bytes=8)
                if validation is not None:
                    validation.receive(value, request)
                if adapter is None:
                    traces.append(None)
                else:
                    prepared = validate_adapted_input(adapter.prepare(value, final, request), request)
                    value = prepared.value
                    traces.append(prepared.provenance)
            result = self.kernel.feed(value, final=final)
            terminal = self.kernel.closed or final
            remaining = len(traces)
            position = self.kernel.position
            for index in reversed(range(len(self.bindings))):
                binding, trace, adapter = self.bindings[index], traces[index], self.adapters[index]
                observer = self.observers[index]
                if observer is not None:
                    request.consume(operations=1)
                    observed = observer.observe(result, trace, position, terminal, request)
                    if (
                        not isinstance(cast(object, observed), ObservedChunk)
                        or type(observed.position) is not int
                        or type(observed.terminal) is not bool
                        or not self.committed[index] <= observed.position <= position
                    ):
                        raise ContractError("A result observer returned an invalid committed boundary.")
                    result, position = observed.value, observed.position
                    terminal = terminal or observed.terminal
                    if not isinstance(result, Pending):
                        assert binding.observer is not None
                        binding.observer.result.check(binding.source.result, result, request)
                elif not isinstance(result, Pending):
                    result = binding.observe_result(result, trace, request)
                if terminal and isinstance(result, Pending):
                    raise ContractError("A result continuation must publish its terminal observation.")
                self.committed[index] = position
                if adapter is not None:
                    position = adapter.release(position, request)
                validation = self.validations[index]
                if validation is not None:
                    validation.publish(result, position, terminal, request)
                self.input_positions[index] = position
                remaining -= 1
            if type(position) is not int or position < self._position:
                raise ContractError("A continuation returned a decreasing committed boundary.")
            self._position = position
            if terminal:
                self.close()
            return result
        except DiagnosticError as error:
            count = len(traces) if remaining is None else remaining
            observe_failure(error, self.bindings[:count], tuple(traces[:count]), request)
            close_all((self,), request, failure=error)
            raise
        except BaseException as error:
            close_all((self,), request, failure=error)
            raise
