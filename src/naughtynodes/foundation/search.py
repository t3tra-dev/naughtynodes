"""Candidate selection and bounded search with caller-defined, nonadditive objectives.

The driver never infers semantic equivalence from a low cost. Generators own
candidate validity; target serialization and compression remain callbacks.
"""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey


@dataclass(frozen=True, slots=True)
class Objective[N, C]:
    definition: DefinitionKey
    evaluate: Callable[[N, Evaluation], C]
    key: Callable[[C], tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class Candidate[N, C]:
    value: N
    cost: C
    key: tuple[int, ...]


def evaluate[N, C](value: N, objective: Objective[N, C], evaluation: Evaluation) -> Candidate[N, C]:
    evaluation.consume(operations=1, bytes=64)
    cost = objective.evaluate(value, evaluation)
    key = objective.key(cost)
    if type(key) is not tuple or any(type(item) is not int for item in key):
        raise ContractError("Objective keys must be immutable tuples of exact integers.")
    evaluation.consume(operations=len(key), bytes=8 * len(key))
    return Candidate(value, cost, key)


def select[N, C](
    baseline: N, alternatives: Iterable[N], objective: Objective[N, C], evaluation: Evaluation
) -> Candidate[N, C]:
    """Exact objective evaluation, stable ties, and the original as candidate zero."""
    best = evaluate(baseline, objective, evaluation)
    for alternative in alternatives:
        candidate = evaluate(alternative, objective, evaluation)
        if candidate.key < best.key:
            best = candidate
    evaluation.record(Diagnostic("selected-candidate", str(objective.definition), (("key", str(best.key)),)))
    return best


@dataclass(frozen=True, slots=True)
class SearchResult[N, C]:
    selected: Candidate[N, C]
    expansions: int
    completed: int
    rounds: int
    bounded: bool


def beam_search[N, C](
    initial: tuple[N, ...],
    baseline: N,
    *,
    expand: Callable[[N, Evaluation], Iterable[N]],
    complete: Callable[[N, Evaluation], bool],
    identity: Callable[[N, Evaluation], Hashable],
    proxy: Callable[[N, Evaluation], tuple[int, ...]],
    objective: Objective[N, C],
    evaluation: Evaluation,
    beam_width: int = 16,
    max_rounds: int = 1000,
    max_expansions: int = 100_000,
) -> SearchResult[N, C]:
    """Prune partial states cheaply, evaluate completed states with the true objective.

    A complete baseline is always retained, regardless of proxy ranking. No
    optimal-substructure/additivity assumption is made. Truncation is explicit;
    resource exhaustion raises instead of silently pretending search completed.
    Identities describe interchangeable search states, not merely equal costs.
    """
    if type(initial) is not tuple or type(beam_width) is not int or beam_width < 1:
        raise ContractError("Search needs immutable initial states and a positive beam width.")
    if any(type(limit) is not int or limit < 0 for limit in (max_rounds, max_expansions)):
        raise ContractError("Search limits must be nonnegative integers.")

    def done(value: N) -> bool:
        evaluation.consume(operations=1)
        answer = complete(value, evaluation)
        if type(answer) is not bool:
            raise ContractError("Search completion must be Boolean.")
        return answer

    if not done(baseline):
        raise ContractError("Search baseline must be a complete candidate.")
    best = evaluate(baseline, objective, evaluation)
    completed, expansions, rounds = 1, 0, 0
    bounded = False

    def prune(candidates: Iterable[N]) -> list[N]:
        nonlocal best, completed, bounded
        kept: list[tuple[tuple[int, ...], N]] = []
        seen: set[Hashable] = set()
        for node in candidates:
            evaluation.consume(operations=1, bytes=32)
            key = identity(node, evaluation)
            if key in seen:
                continue
            seen.add(key)
            if done(node):
                candidate = evaluate(node, objective, evaluation)
                completed += 1
                if candidate.key < best.key:
                    best = candidate
                continue
            score = proxy(node, evaluation)
            if type(score) is not tuple or any(type(item) is not int for item in score):
                raise ContractError("Search proxy keys must be immutable integer tuples.")
            kept.append((score, node))
            if len(kept) > beam_width:
                evaluation.consume(operations=len(kept) * len(kept).bit_length(), bytes=8 * len(kept))
                kept.sort(key=lambda item: item[0])
                kept.pop()
                bounded = True
        return [node for _, node in kept]

    frontier = prune(initial)
    while frontier and rounds < max_rounds and expansions < max_expansions:
        rounds += 1

        def successors() -> Iterable[N]:
            nonlocal expansions, bounded
            for node in frontier:
                successors = iter(expand(node, evaluation))
                while expansions < max_expansions:
                    try:
                        successor = next(successors)
                    except StopIteration:
                        break
                    evaluation.consume(operations=1)
                    expansions += 1
                    yield successor
                if expansions == max_expansions:
                    # Do not compute one more successor merely to detect truncation.
                    bounded = True
                    return

        frontier = prune(successors())
    bounded |= bool(frontier)
    if bounded:
        evaluation.record(Diagnostic("bounded-search", "Search was truncated; global optimality is not established."))
    evaluation.record(Diagnostic("selected-candidate", str(objective.definition), (("key", str(best.key)),)))
    return SearchResult(best, expansions, completed, rounds, bounded)
