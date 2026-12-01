"""Verified finite representations of an unchanged observation, chosen from registered preparations."""

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import cast

from naughtynodes.algorithms import BinaryKernel, Kernel, Kernels
from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticBinding
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.planning import PlanCache, Planner, RouteCandidate
from naughtynodes.properties import Checkers, FiniteConfigurations, Property, Scope, require

type BinaryAdapter = Callable[
    [MachineIR, tuple[SemanticBinding, ...], Evaluation], Callable[[MachineIR, Evaluation], MachineIR]
]


@dataclass(frozen=True, slots=True)
class _PreparedPair[R]:
    left: MachineIR
    right: MachineIR
    execute: Callable[[], R]
    rank: tuple[int, int, int]
    definition: DefinitionKey
    routes: tuple[RouteCandidate[MachineIR], RouteCandidate[MachineIR]]


def select_binary[R](
    left: MachineIR,
    right: MachineIR,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], R],
    planner: Planner,
    checkers: Checkers,
    evaluation: Evaluation,
    *,
    adapt: BinaryAdapter | None = None,
) -> tuple[MachineIR, MachineIR, Callable[[], R]]:
    """Plan each operand for one kernel, then verify the pair; execution happens after selection."""
    try:
        return left, right, kernels.select(left, evaluation.snapshot(right), evaluation, checkers=checkers)
    except (MissingImplementation, PreconditionError) as error:
        error.raise_if_cleanup_failed()
        initial_failure = error
    cache = PlanCache()

    def operands(
        source: MachineIR,
        requirements: tuple[Property[object], ...],
        capabilities: tuple[Capability[MachineBody, object], ...],
    ) -> Iterator[tuple[RouteCandidate[MachineIR], MachineIR] | None]:
        search = planner.search(
            source,
            MachineIR,
            evaluation,
            requirements=requirements,
            capabilities=cast(tuple[Capability[object, object], ...], capabilities),
            checkers=checkers,
            cache=cache,
            stage=STAGE,
        )
        while True:
            try:
                group = search.advance()
            except StopIteration:
                return
            if group is None:
                yield None
                continue
            for route in group:
                try:
                    restore = None
                    if route.target.observation != source.observation or any(
                        b.inputs is not None or b.results is not None or b.observer is not None or b.query is not None
                        for b in route.bindings
                    ):
                        if adapt is None:
                            raise MissingImplementation("Binary operation needs identity observations.")
                        restore = adapt(source, route.bindings, evaluation)
                    route.verify(source, checkers, evaluation)
                    target = route.target if restore is None else restore(route.target, evaluation)
                    snapshot = evaluation.snapshot(target)
                    for capability in capabilities:
                        capability.require(snapshot)
                    for property_ in requirements:
                        require(target, property_, checkers, evaluation)
                except (MissingImplementation, PreconditionError) as error:
                    error.raise_if_cleanup_failed()
                    evaluation.record(Diagnostic("excluded-operand-preparation", str(error)))
                    yield None
                else:
                    evaluation.consume(bytes=32)
                    yield route, target

    def pairs(entry: Kernel[MachineBody, Snapshot[MachineBody], R]) -> Iterator[_PreparedPair[R] | None]:
        binary = entry if isinstance(entry, BinaryKernel) else None
        requests = (
            operands(left, entry.requires, entry.capabilities),
            operands(
                right,
                () if binary is None else binary.right_requires,
                () if binary is None else binary.right_capabilities,
            ),
        )
        seen: tuple[list[tuple[RouteCandidate[MachineIR], MachineIR]], ...] = ([], [])
        active = [True, True]
        single = Kernels[MachineBody, Snapshot[MachineBody], R](
            kernels.operation, kernels.stage, result=kernels.result, inputs=kernels.inputs
        )
        single.register(entry)
        while any(active):
            for side in range(2):
                if not active[side]:
                    continue
                try:
                    candidate = next(requests[side])
                except StopIteration:
                    active[side] = False
                    if not seen[side]:
                        return
                    continue
                if candidate is not None:
                    evaluation.consume(bytes=8)
                    seen[side].append(candidate)
                    for other in seen[1 - side]:
                        lhs, rhs = (candidate, other) if side == 0 else (other, candidate)
                        try:
                            selected = single.select(lhs[1], evaluation.snapshot(rhs[1]), evaluation, checkers=checkers)
                        except (MissingImplementation, PreconditionError) as error:
                            error.raise_if_cleanup_failed()
                            yield None
                        else:
                            evaluation.consume(bytes=96)
                            yield _PreparedPair(
                                lhs[1],
                                rhs[1],
                                selected,
                                (lhs[0].rank[0] + rhs[0].rank[0], -entry.priority, lhs[0].rank[1] + rhs[0].rank[1]),
                                entry.definition,
                                (lhs[0], rhs[0]),
                            )
                yield None

    implementations = kernels.implementations
    evaluation.consume(operations=len(implementations), bytes=64 + 64 * len(implementations))
    jobs = deque(pairs(entry) for entry in implementations)
    selected: _PreparedPair[R] | None = None
    extra = 0
    while jobs:
        if selected is not None and extra >= 32:
            evaluation.record(
                Diagnostic("bounded-binary-selection", "Selected a verified pair after 32 additional search steps.")
            )
            break
        job = jobs.popleft()
        if selected is not None:
            extra += 1
        try:
            choice = next(job)
        except StopIteration:
            continue
        except ResourceLimit as error:
            error.raise_if_cleanup_failed()
            if selected is None:
                raise
            evaluation.record(Diagnostic("bounded-binary-selection", str(error)))
            break
        jobs.append(job)
        if choice is not None:
            if selected is None or choice.rank < selected.rank:
                selected = choice
            elif choice.rank == selected.rank and (
                choice.definition != selected.definition
                or evaluation.snapshot(choice.left).identity != evaluation.snapshot(selected.left).identity
                or evaluation.snapshot(choice.right).identity != evaluation.snapshot(selected.right).identity
            ):
                raise ContractError("Ambiguous binary kernel/preparation pairs.")
    if selected is None:
        raise MissingImplementation(
            "No registered binary kernel has a verified pair of prepared operands: " + str(initial_failure)
        ) from initial_failure
    for route in selected.routes:
        route.record_selection(evaluation)
    evaluation.record(Diagnostic("selected-binary-kernel", str(selected.definition), (("rank", str(selected.rank)),)))
    return selected.left, selected.right, selected.execute


def prepare_finite[T](
    source: MachineIR,
    capability: Capability[object, T],
    planner: Planner,
    checkers: Checkers,
    evaluation: Evaluation,
    cache: PlanCache,
    *,
    adapt: Callable[[MachineIR, tuple[SemanticBinding, ...], Evaluation], Callable[[MachineIR, Evaluation], MachineIR]]
    | None = None,
) -> MachineIR:
    """Finiteness does not imply a construction procedure; require and verify both."""
    finite = FiniteConfigurations.within(Scope.REACHABLE)
    reasons: list[str] = []
    for group in planner.search(
        source,
        MachineIR,
        evaluation,
        capabilities=(capability,),
        requirements=(finite,),
        cache=cache,
        checkers=checkers,
        stage=STAGE,
    ):
        applicable: list[tuple[RouteCandidate[MachineIR], MachineIR]] = []
        for candidate in group:
            restore: Callable[[MachineIR, Evaluation], MachineIR] | None = None
            if candidate.target.observation != source.observation or any(
                b.inputs is not None or b.results is not None or b.observer is not None or b.query is not None
                for b in candidate.bindings
            ):
                try:
                    if adapt is None:
                        raise MissingImplementation("Finite consumer needs identity observations.")
                    restore = adapt(source, candidate.bindings, evaluation)
                except MissingImplementation as error:
                    error.raise_if_cleanup_failed()
                    evaluation.record(Diagnostic("excluded-finite-preparation", str(error)))
                    continue
            try:
                candidate.verify(source, checkers, evaluation)
                capability.require(evaluation.snapshot(candidate.target))
                require(candidate.target, finite, checkers, evaluation)
                target = candidate.target if restore is None else restore(candidate.target, evaluation)
                capability.require(evaluation.snapshot(target))
                require(target, finite, checkers, evaluation)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                reasons.append(str(error))
                continue
            applicable.append((candidate, target))
        if len(applicable) > 1:
            raise ContractError("Ambiguous finite preparation routes.")
        if applicable:
            applicable[0][0].record_selection(evaluation)
            return applicable[0][1]
    raise MissingImplementation("No verified finite representation: " + "; ".join(reasons))
