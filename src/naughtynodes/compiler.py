"""Compiler orchestration: route selection, support checks, legalization, emission."""

from collections import deque
from collections.abc import Generator
from dataclasses import dataclass
from typing import Protocol

from naughtynodes.execution import Execution
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, IRFacade, ResourceBudget, Subject, validate_mapping
from naughtynodes.foundation.semantics import compose_bindings, observation_of
from naughtynodes.machine.config_analysis import ConfigTrust
from naughtynodes.machine.lowering.from_algebraic.rules import LanguageLowerings
from naughtynodes.planning import PlanCache, Planner, RouteCandidate
from naughtynodes.properties import Checkers, require
from naughtynodes.standard import configure
from naughtynodes.target_contracts import Backend, Support, backend_types


class _RuntimeFactory[A, R](Protocol):
    def __call__(self, *, planner: Planner, checkers: Checkers) -> Execution[A, R]: ...


@dataclass(frozen=True, slots=True)
class _Compilation[S: Subject[object], T: Subject[object]]:
    source: RouteCandidate[S]
    target: T
    tail: RouteCandidate[T] | None

    @property
    def rank(self) -> tuple[int, int]:
        tail = (1, 0) if self.tail is None else self.tail.rank
        return self.source.rank[0] + tail[0], self.source.rank[1] + tail[1]


class Compiler:
    def __init__(
        self,
        *,
        planner: Planner | None = None,
        checkers: Checkers | None = None,
        language_rules: LanguageLowerings | None = None,
        config_trust: ConfigTrust | None = None,
        lookahead: int = 32,
    ) -> None:
        if type(lookahead) is not int or lookahead < 0:
            raise ContractError("Search lookahead must be a nonnegative number of cooperative steps.")
        self.lookahead = lookahead
        self.planner, self.checkers = configure(
            planner=planner,
            checkers=checkers,
            language_rules=language_rules,
            config_trust=config_trust,
        )

    def runtime[A, R](self, factory: _RuntimeFactory[A, R]) -> Execution[A, R]:
        """Bind an observation runtime after installation; share the returned instance between models.

        The factory is called each time, without caching here. Standard factories
        capture provider alternatives now; rebind after adding more providers.
        """
        runtime = factory(planner=self.planner, checkers=self.checkers)
        if runtime.planner is not self.planner or runtime.checkers is not self.checkers:
            raise ContractError("A runtime factory must preserve the host's Planner and Checkers.")
        return runtime

    def lower[T: Subject[object]](
        self,
        source: Subject[object],
        *,
        to: type[T],
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> T:
        evaluation = Evaluation.request(budget, evaluation)
        return self.planner.lower(source, to, evaluation=evaluation, checkers=self.checkers)

    def compile[S: Subject[object], T: Subject[object], A](
        self,
        source: Subject[object],
        *,
        target: Backend[S, T, A],
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> A:
        source_type, target_type, artifact_type = backend_types(target)
        evaluation = Evaluation.request(budget, evaluation)
        self.checkers.adopt_view(source, evaluation)
        representation = source.ir if isinstance(source, IRFacade) else source
        cache = PlanCache()
        selected: _Compilation[S, T] | None = None
        unresolved: list[str] = []
        unsupported: list[str] = []
        conditions: list[PreconditionError | MissingImplementation] = []
        jobs: deque[Generator[_Compilation[S, T] | None, None, None]] = deque()

        def legalize(route: RouteCandidate[S]) -> Generator[_Compilation[S, T] | None, None, None]:
            candidate = route.target
            # Legalization connects distinct stages, so at least one target step remains.
            if selected is not None and route.rank[0] + 1 > selected.rank[0]:
                evaluation.record(Diagnostic("excluded-compilation", "The remaining target path is already longer."))
                return
            if target.legalization.inputs != (candidate.stage,):
                raise ContractError("Backend source does not match its legalization contract.")
            try:
                report = target.analyze_support(candidate, evaluation)
                if report.status is Support.UNKNOWN:
                    unresolved.append(report.reason)
                    return
                if report.status is Support.UNSUPPORTED:
                    unsupported.append(report.reason)
                    return
                yield None
                mapping = target.legalization.semantic_mapping
                if not mapping.requires <= {item.definition for item in report.obligations}:
                    raise PreconditionError("Backend semantic prerequisites have no bound legalization obligations.")

                def verify_target(result: T, tail: RouteCandidate[T] | None) -> None:
                    if (
                        not isinstance(result, target_type)
                        or result.context is not candidate.context
                        or result.stage != target.legalization.output
                    ):
                        raise ContractError("Backend legalization returned an invalid target representation.")
                    # Observation compatibility is a candidate condition. Errors in the
                    # implementation of a selected transform remain contract violations.
                    try:
                        if tail is None:
                            validate_mapping(mapping, candidate, result)
                        else:
                            origin, destination = observation_of(candidate), observation_of(result)
                            if origin is None or destination is None:
                                raise ContractError("Backend legalization must expose its observations.")
                            compose_bindings(mapping, origin, destination, tail.bindings, evaluation)
                    except ContractError as error:
                        error.raise_if_cleanup_failed()
                        raise PreconditionError(
                            f"Backend observation correspondence is incompatible: {error}"
                        ) from error
                    if tail is not None:
                        tail.verify(candidate, self.checkers, evaluation)
                    for property_ in report.target_requires:
                        require(result, property_, self.checkers, evaluation)
                    for capability in report.target_capabilities:
                        capability.require(evaluation.snapshot(result))
                    origin_snapshot, destination_snapshot = (
                        evaluation.snapshot(candidate),
                        evaluation.snapshot(result),
                    )
                    for obligation in report.obligations:
                        evaluation.consume(operations=1)
                        obligation.verify(origin_snapshot, destination_snapshot, evaluation)
                        evaluation.record(
                            Diagnostic(
                                "verified-legalization-obligation",
                                str(obligation.definition),
                                (
                                    ("source", str(origin_snapshot.identity)),
                                    ("target", str(destination_snapshot.identity)),
                                ),
                            )
                        )

                def verify_source() -> None:
                    route.verify(representation, self.checkers, evaluation)
                    for property_ in report.requires:
                        require(candidate, property_, self.checkers, evaluation)
                    for capability in report.capabilities:
                        capability.require(evaluation.snapshot(candidate))

                if report.status is not Support.NEEDS_LOWERING:
                    verify_source()
                    result = target.lower(candidate, evaluation)
                    verify_target(result, None)
                    yield _Compilation(route, result, None)
                    return
                tails = self.planner.search(
                    candidate,
                    target_type,
                    evaluation,
                    requirements=report.target_requires,
                    capabilities=report.target_capabilities,
                    cache=cache,
                    checkers=self.checkers,
                    stage=target.legalization.output,
                )
                failures: list[str] = []
                found = False
                had_candidates = False
                while True:
                    try:
                        group = tails.advance()
                    except StopIteration:
                        if not found:
                            if not had_candidates:
                                unresolved.append(
                                    f"Backend needs lowering ({report.reason}): no matching target route."
                                )
                                return
                            raise PreconditionError(
                                "Target conditions are not proven: " + "; ".join(failures)
                            ) from None
                        return
                    if group is None:
                        yield None
                        continue
                    if not had_candidates:
                        verify_source()
                    had_candidates = True
                    for tail in group:
                        try:
                            verify_target(tail.target, tail)
                        except (PreconditionError, MissingImplementation) as error:
                            error.raise_if_cleanup_failed()
                            failures.append(str(error))
                            evaluation.record(Diagnostic("excluded-legalization", str(error)))
                            yield None
                        else:
                            found = True
                            yield _Compilation(route, tail.target, tail)
                    if found:
                        return  # Other members of this rank were checked; longer paths cannot improve it.
            except (PreconditionError, MissingImplementation) as error:
                error.raise_if_cleanup_failed()
                conditions.append(error)
                evaluation.record(Diagnostic("excluded-compilation", str(error)))

        def discover() -> Generator[_Compilation[S, T] | None, None, None]:
            search = self.planner.search(
                representation,
                source_type,
                evaluation,
                cache=cache,
                checkers=self.checkers,
                stage=target.legalization.inputs[0],
            )
            while True:
                try:
                    group = search.advance()
                except StopIteration:
                    return
                if group is not None:
                    for route in group:
                        evaluation.consume(operations=1, bytes=64)
                        jobs.append(legalize(route))
                        yield None
                else:
                    yield None

        jobs.append(discover())
        extra = 0
        try:
            while jobs:
                if selected is not None and extra >= self.lookahead:
                    evaluation.record(
                        Diagnostic(
                            "bounded-compilation",
                            "Selected a verified target after bounded additional search.",
                            (("pending", str(len(jobs))), ("steps", str(extra)), ("rank", str(selected.rank))),
                        )
                    )
                    break
                job = jobs.popleft()
                if selected is not None:
                    extra += 1
                try:
                    candidate = next(job)
                except StopIteration:
                    continue
                except ResourceLimit as error:
                    error.raise_if_cleanup_failed()
                    if selected is None:
                        raise
                    evaluation.record(
                        Diagnostic(
                            "bounded-compilation",
                            "Stopped speculative search with a verified target available.",
                            (("reason", str(error)), ("rank", str(selected.rank))),
                        )
                    )
                    break
                jobs.append(job)
                if candidate is not None:
                    if selected is None or candidate.rank < selected.rank:
                        selected = candidate
                        extra = 0
                    elif candidate.rank == selected.rank:
                        raise ContractError("Ambiguous verified compilation routes at the same rank.")
        finally:
            for job in jobs:
                job.close()
        if selected is None:
            if conditions:
                message = "No compilation route has proven prerequisites: " + "; ".join(map(str, conditions))
                if any(isinstance(error, MissingImplementation) for error in conditions):
                    raise MissingImplementation(message)
                raise PreconditionError(message)
            if unresolved:
                raise MissingImplementation("Backend support is unresolved: " + "; ".join(unresolved))
            if unsupported:
                raise ContractError("Backend does not support this input: " + "; ".join(unsupported))
            raise MissingImplementation(
                f"No lowering route from {type(representation).__name__} to backend {source_type.__name__}."
            )
        selected.source.record_selection(evaluation)
        if selected.tail is not None:
            selected.tail.record_selection(evaluation)
        artifact = target.emit(selected.target, evaluation)
        if not isinstance(artifact, artifact_type):
            raise ContractError("Backend emission returned the wrong artifact type.")
        return artifact


def lower[T: Subject[object]](
    source: Subject[object],
    *,
    to: type[T],
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> T:
    return Compiler().lower(source, to=to, budget=budget, evaluation=evaluation)


def compile[S: Subject[object], T: Subject[object], A](
    source: Subject[object],
    *,
    target: Backend[S, T, A],
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> A:
    return Compiler().compile(source, target=target, budget=budget, evaluation=evaluation)
