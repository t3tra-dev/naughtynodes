"""Bounded cost search over ordered associative compositions and materialization.

This is an advisory plan, not an IR or proof of an algebraic law. The host binds
strategies implementing the same operation and explicitly authorizes reassociation.
Each strategy must enforce its executable preconditions when building its result.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, Subject
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import observe_immutable


@dataclass(frozen=True, slots=True)
class Estimate[M]:
    summary: M
    local: CostEstimate


@dataclass(frozen=True, slots=True)
class Strategy[S: Subject[object], M]:
    definition: DefinitionKey
    estimate: Callable[[M, M, Evaluation], Estimate[M]]
    build: Callable[[S, S, Evaluation], S]
    materializes: bool = False
    supports: Callable[[M, M, Evaluation], bool] = lambda _l, _r, _e: True


@dataclass(frozen=True, slots=True)
class Factor[S: Subject[object], M]:
    source: S
    summary: M
    cost: CostEstimate = CostEstimate(0, 0, 0)


@dataclass(frozen=True, slots=True)
class _Node[S: Subject[object], M]:
    start: int
    stop: int
    summary: M
    cost: CostEstimate
    strategy: Strategy[S, M] | None = None
    left: _Node[S, M] | None = None
    right: _Node[S, M] | None = None


@dataclass(frozen=True, slots=True)
class CompositionStep:
    start: int
    stop: int
    split: int | None
    strategy: DefinitionKey | None
    materializes: bool
    cost: CostEstimate


@dataclass(frozen=True, slots=True)
class CompositionPlan[S: Subject[object], M]:
    factors: tuple[Factor[S, M], ...]
    root: _Node[S, M]
    bounded: bool

    @property
    def cost(self) -> CostEstimate:
        return self.root.cost

    def _nodes(self, evaluation: Evaluation | None = None) -> tuple[_Node[S, M], ...]:
        pending = [(self.root, False)]
        ordered: list[_Node[S, M]] = []
        while pending:
            if evaluation is not None:
                evaluation.consume(operations=1, bytes=48)
            node, ready = pending.pop()
            if ready or node.strategy is None:
                ordered.append(node)
            else:
                assert node.left is not None and node.right is not None
                pending.extend(((node, True), (node.right, False), (node.left, False)))
        return tuple(ordered)

    def explain(self) -> tuple[CompositionStep, ...]:
        return tuple(
            CompositionStep(
                node.start,
                node.stop,
                None if node.left is None else node.left.stop,
                None if node.strategy is None else node.strategy.definition,
                node.strategy is not None and node.strategy.materializes,
                node.cost,
            )
            for node in self._nodes()
        )

    def build(self, evaluation: Evaluation) -> S:
        values: dict[int, S] = {}
        for node in self._nodes(evaluation):
            evaluation.consume(operations=1, bytes=32)
            if node.strategy is None:
                result = self.factors[node.start].source
            else:
                assert node.left is not None and node.right is not None
                left, right = values[id(node.left)], values[id(node.right)]
                result = node.strategy.build(left, right, evaluation)
                if result.context is not left.context or result.context is not right.context:
                    raise ContractError("Composition strategy changed the context.")
                if node.strategy.materializes:
                    evaluation.snapshot(result)
                evaluation.record(
                    Diagnostic(
                        "built-composition",
                        str(node.strategy.definition),
                        (("start", str(node.start)), ("stop", str(node.stop))),
                    )
                )
            values[id(node)] = result
        return values[id(self.root)]


def _sum(*values: int | None) -> int | None:
    return None if any(value is None for value in values) else sum(value for value in values if value is not None)


def _cost(left: CostEstimate, right: CostEstimate, local: CostEstimate, materializes: bool) -> CostEstimate:
    # Local materialization setup must include the work of enumerating its inputs.
    # All retained child allocations are counted; these are not peak-RSS estimates.
    return CostEstimate(
        _sum(left.setup_operations, right.setup_operations, local.setup_operations),
        local.query_operations
        if materializes
        else _sum(left.query_operations, right.query_operations, local.query_operations),
        _sum(left.additional_bytes, right.additional_bytes, local.additional_bytes),
        minimum_bytes=left.minimum_bytes + right.minimum_bytes + local.minimum_bytes,
        minimum_states=left.minimum_states + right.minimum_states + local.minimum_states,
        state_upper_bound=local.state_upper_bound,
    )


def plan_composition[S: Subject[object], M](
    factors: tuple[Factor[S, M], ...],
    strategies: tuple[Strategy[S, M], ...],
    evaluation: Evaluation,
    *,
    associative: bool = False,
    workload: Workload = Workload(),
    max_candidates: int = 32,
) -> CompositionPlan[S, M]:
    """Search parenthesizations, retaining factor order and physical alternatives.

    Without explicit associativity only the original left fold is considered.
    A beam bounds alternatives per interval; truncation is reported. Unknown
    estimates remain candidates. Only declared resource minima exclude a plan
    for budget reasons. Equal ranks use stable split/strategy registration order.
    Costs model factor occurrences, not cross-occurrence cache sharing.
    """
    if type(factors) is not tuple or not factors or type(strategies) is not tuple or not strategies:
        raise ContractError("Composition planning requires immutable nonempty factors and strategies.")
    if type(associative) is not bool or type(max_candidates) is not int or max_candidates < 1:
        raise ContractError("Composition planning requires an explicit associativity flag and positive beam size.")
    if len({strategy.definition for strategy in strategies}) != len(strategies):
        raise ContractError("Composition strategies must have distinct definitions.")
    context = factors[0].source.context
    candidates: dict[tuple[int, int], tuple[_Node[S, M], ...]] = {}
    resource_limited: set[tuple[int, int]] = set()
    bounded = False
    for index, factor in enumerate(factors):
        if factor.source.context is not context:
            raise ContractError("Composition factors belong to different contexts.")
        observe_immutable(factor.summary, evaluation)
        evaluation.consume(operations=1, bytes=128)
        candidates[index, index + 1] = (_Node(index, index + 1, factor.summary, factor.cost),)
    for length in range(2, len(factors) + 1):
        evaluation.consume(operations=1)
        starts = range(len(factors) - length + 1) if associative else range(1)
        for start in starts:
            evaluation.consume(operations=1, bytes=48)
            stop = start + length
            choices: list[_Node[S, M]] = []
            limited = False
            splits = range(start + 1, stop) if associative else range(stop - 1, stop)
            for split in splits:
                evaluation.consume(operations=1)
                if (start, split) in resource_limited or (split, stop) in resource_limited:
                    limited = True
                for left in candidates.get((start, split), ()):
                    for right in candidates.get((split, stop), ()):
                        for strategy in strategies:
                            evaluation.consume(operations=1)
                            supported = strategy.supports(left.summary, right.summary, evaluation)
                            if type(supported) is not bool:
                                raise ContractError("Composition applicability must return a Boolean.")
                            if not supported:
                                continue
                            estimate = strategy.estimate(left.summary, right.summary, evaluation)
                            observe_immutable(estimate.summary, evaluation)
                            cost = _cost(left.cost, right.cost, estimate.local, strategy.materializes)
                            remaining = evaluation.remaining
                            if (remaining.max_bytes is not None and cost.minimum_bytes > remaining.max_bytes) or (
                                remaining.max_states is not None and cost.minimum_states > remaining.max_states
                            ):
                                limited = True
                                evaluation.record(
                                    Diagnostic("excluded-composition", "Declared resource minima exceed the budget.")
                                )
                                continue
                            evaluation.consume(bytes=128)
                            choices.append(_Node(start, stop, estimate.summary, cost, strategy, left, right))
                            # Bound retained search state as well as the next interval's cross-product.
                            if len(choices) > max_candidates:
                                evaluation.consume(
                                    operations=len(choices) * len(choices).bit_length(), bytes=8 * len(choices)
                                )
                                choices.sort(key=lambda node: node.cost.rank(workload))
                                del choices[max_candidates:]
                                bounded = True
            evaluation.consume(operations=len(choices) * len(choices).bit_length(), bytes=8 * len(choices))
            choices.sort(key=lambda node: node.cost.rank(workload))
            candidates[start, stop] = tuple(choices)
            if not choices and limited:
                resource_limited.add((start, stop))
            if start == 0 and stop == len(factors) and not choices:
                if limited:
                    raise ResourceLimit("No composition candidate fits its declared minimum resource requirements.")
                raise MissingImplementation("No applicable composition strategy connects these factors.")
    root = candidates[0, len(factors)][0]
    if bounded:
        evaluation.record(
            Diagnostic("bounded-composition", "The candidate beam was truncated; global optimality is not established.")
        )
    evaluation.record(Diagnostic("selected-composition", "Selected an ordered composition and materialization plan."))
    return CompositionPlan(factors, root, bounded)
