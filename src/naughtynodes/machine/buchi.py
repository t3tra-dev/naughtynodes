"""Nondeterministic Buchi runs; membership on a lasso uses recurrent product components."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.storage import observe_immutable, require_immutable
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.properties import Assessment, Checker, Checkers, FiniteConfigurations, FiniteControl, Verdict
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.semantics.finite import validate_input
from naughtynodes.semantics.omega import INDEX_LASSO_INPUT, UltimatelyPeriodic, buchi_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class BuchiRelation:
    domain: Type[object]
    initial: int
    accepting: frozenset[int]
    rows: tuple[tuple[frozenset[int], ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.accepting, self.rows))
        if (
            type(self.accepting) is not frozenset
            or type(self.rows) is not tuple
            or any(
                type(row) is not tuple or any(type(targets) is not frozenset for targets in row) for row in self.rows
            )
        ):
            raise ContractError("Buchi control requires ordered immutable rows of successor sets.")
        size = self.domain.context.domain_size(self.domain)
        if size is None or not self.rows or any(len(row) != size for row in self.rows):
            raise ContractError("Buchi control requires one successor set per finite input event.")
        refs = (self.initial, *self.accepting, *(q for row in self.rows for targets in row for q in targets))
        if any(type(q) is not int or not 0 <= q < len(self.rows) for q in refs):
            raise ContractError("Buchi transition references an invalid control location.")

    @property
    def schema(self) -> MachineSchema:
        return buchi_schema(self.domain)

    def observe(self, evaluation: Evaluation) -> None:
        observe_immutable(self, evaluation)
        if not evaluation.has_observed(self.identity):
            count = 0
            for row in self.rows:
                for targets in row:
                    evaluation.consume(operations=1)
                    count += len(targets)
            evaluation.observe(self.identity, states=len(self.rows), transitions=count)

    def accepts(self, word: UltimatelyPeriodic[int], evaluation: Evaluation) -> bool:
        self.observe(evaluation)
        validate_input(self.domain, word.prefix, evaluation)
        validate_input(self.domain, word.period, evaluation, offset=len(word.prefix))
        evaluation.consume(bytes=64)
        current = {self.initial}
        for label in word.prefix:
            following: set[int] = set()
            for state in current:
                for target in self.rows[state][label]:
                    evaluation.consume(operations=1, bytes=32 if target not in following else 0)
                    following.add(target)
            current = following
        configs: list[tuple[int, int]] = []
        indices: dict[tuple[int, int], int] = {}

        def intern(pair: tuple[int, int]) -> int:
            evaluation.consume(operations=1)
            if pair not in indices:
                evaluation.consume(states=1, bytes=96)
                indices[pair] = len(configs)
                configs.append(pair)
            return indices[pair]

        for state in current:
            intern((state, 0))
        graph: list[list[int]] = []
        for state, phase in configs:
            evaluation.consume(bytes=24)
            row: list[int] = []
            for target in self.rows[state][word.period[phase]]:
                index = intern((target, (phase + 1) % len(word.period)))
                evaluation.consume(operations=1, transitions=1, bytes=8)
                row.append(index)
            graph.append(row)
        for component in _components(graph, evaluation):
            evaluation.consume(operations=1 + len(component))
            if not component:
                continue
            first = next(iter(component))
            cyclic = len(component) > 1 or first in graph[first]
            if cyclic and any(configs[i][0] in self.accepting for i in component):
                return True
        return False


def _components(graph: list[list[int]], evaluation: Evaluation) -> tuple[tuple[int, ...], ...]:
    """Iterative Kosaraju on the query's reachable product, including period position."""
    evaluation.consume(bytes=64 * len(graph), operations=len(graph))
    reverse: list[list[int]] = [[] for _ in graph]
    for source, targets in enumerate(graph):
        for target in targets:
            evaluation.consume(operations=1, bytes=8)
            reverse[target].append(source)
    seen: set[int] = set()
    order: list[int] = []
    for root in range(len(graph)):
        if root in seen:
            continue
        stack = [(root, False)]
        evaluation.consume(bytes=24)
        while stack:
            state, complete = stack.pop()
            evaluation.consume(operations=1)
            if complete:
                evaluation.consume(bytes=8)
                order.append(state)
            elif state not in seen:
                evaluation.consume(bytes=56 + 24 * len(graph[state]))
                seen.add(state)
                stack.append((state, True))
                stack.extend((q, False) for q in graph[state] if q not in seen)
    seen.clear()
    components: list[tuple[int, ...]] = []
    for root in reversed(order):
        if root in seen:
            continue
        evaluation.consume(bytes=8)
        pending = [root]
        members: list[int] = []
        while pending:
            state = pending.pop()
            evaluation.consume(operations=1)
            if state not in seen:
                evaluation.consume(bytes=48 + 8 * len(reverse[state]))
                seen.add(state)
                members.append(state)
                pending.extend(reverse[state])
        evaluation.consume(bytes=8 * (1 + len(members)))
        components.append(tuple(members))
    evaluation.consume(bytes=8 * len(components))
    return tuple(components)


def acceptance_kernels() -> Kernels[MachineBody, UltimatelyPeriodic[int], bool]:
    result = Kernels[MachineBody, UltimatelyPeriodic[int], bool](
        DefinitionKey("naughtynodes.buchi", "lasso-membership"),
        STAGE,
        result=BOOLEAN_RESULT,
        inputs=INDEX_LASSO_INPUT,
    )

    def run(snapshot: Snapshot[MachineBody], word: UltimatelyPeriodic[int], evaluation: Evaluation) -> bool:
        relation = snapshot.body.relation
        if not isinstance(relation, BuchiRelation):
            raise MissingImplementation("Buchi transition capability is unavailable.")
        return relation.accepts(word, evaluation)

    result.register(
        Kernel(
            DefinitionKey("naughtynodes.buchi", "recurrent-product"),
            lambda s: isinstance(s.body.relation, BuchiRelation),
            run,
        )
    )
    return result


def install_checkers(checkers: Checkers) -> None:
    for property_ in (FiniteControl, FiniteConfigurations):
        definition = DefinitionKey("naughtynodes.buchi", property_.definition.name)
        if not checkers.contains(definition):
            checkers.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, BuchiRelation),
                ),
                trusted=True,
            )
