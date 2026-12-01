"""Scoped complete-config analysis and Boolean algorithms over executable predicate capabilities."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast

from naughtynodes._native import AcceptorDraft, AcceptorStorage, StateHandle
from naughtynodes._native import materialize as native_materialize
from naughtynodes.algebra.predicates import Cell, FinitePredicate, PredicateAlgebra, partition
from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD
from naughtynodes.algorithms import BinaryKernel, Kernel, Kernels
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import Closable, closing
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import Evaluation, Request
from naughtynodes.foundation.ir import Attribute, Attributes, Snapshot, validate_attribute
from naughtynodes.foundation.native import charge, limits, native_errors, observe
from naughtynodes.foundation.registry import DefinitionKey, PureFunction
from naughtynodes.foundation.storage import observe_immutable
from naughtynodes.graph_analysis import FiniteGraph, GraphFacts
from naughtynodes.graph_analysis import acyclic as graph_acyclic
from naughtynodes.graph_analysis import analyze as analyze_graph
from naughtynodes.graph_analysis import terminating as graph_terminating
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.properties import (
    Acyclic,
    Analysis,
    Assessment,
    Checker,
    Checkers,
    Complete,
    Deterministic,
    Enumerable,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Scope,
    Terminating,
    Verdict,
)
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.semantics.config import selection_key
from naughtynodes.transition import Selection

if TYPE_CHECKING:
    from naughtynodes.machine.analysis import Equivalent, Inequivalent, LanguageDifference


@dataclass(frozen=True, slots=True)
class LabelAnalysis:
    cells: tuple[tuple[Cell[object], ...], ...]
    targets: tuple[tuple[int, ...], ...]
    epsilon: tuple[tuple[int, ...], ...]
    reachable: frozenset[int]
    scope: Scope = Scope.ALL_CONFIGS
    witness: PureFunction[[object, Evaluation], Attribute] | None = None


@dataclass(frozen=True, slots=True)
class LabelExtent:
    """Validated finite complete-config coverage, independent of predicate decision procedures."""

    size: int
    scope: Scope


@dataclass(frozen=True, slots=True)
class LabelConflict:
    """A structural nondeterministic choice; computing a representative is a separate query."""

    state: int
    predicate: object
    targets: tuple[int, ...]
    reader: PureFunction[[object, Evaluation], Attribute] | None

    def witness(self, evaluation: Evaluation) -> Attribute:
        evaluation.consume(operations=1)
        if self.reader is None:
            raise MissingImplementation("No predicate representative capability is available.")
        result = self.reader(self.predicate, evaluation)
        observe_immutable(result, evaluation)
        validate_attribute(result)
        return result


class LabelSource[P](Protocol):
    """Complete configs and effective successors after selection, in the declared scope.

    This is not a finite-control projection of infinite configs. Outputs, weights
    and other transition outcomes are absent, so coverage alone does not authorize
    a checker to infer uniqueness of those outcomes.
    Input consumption and epsilon edges must be preserved: erasing an output or
    a zero path weight does not authorize omitting an edge from this graph.
    """

    def graph(self, evaluation: Evaluation) -> LabelGraph[P]: ...


def _validate_input(snapshot: Snapshot[object], domain: Type[object]) -> None:
    if snapshot.stage != STAGE or not isinstance(snapshot.body, MachineBody):
        raise ContractError("Predicate capabilities require a Machine snapshot.")
    if snapshot.context is not domain.context or snapshot.body.schema.input != domain:
        raise ContractError("Predicate capability changed the snapshot's input domain.")


def validate_boolean_source(snapshot: Snapshot[object], domain: Type[object]) -> None:
    """Bind a Boolean algorithm view to its actual subject, independently of its config representation."""
    _validate_input(snapshot, domain)
    body = cast(MachineBody, snapshot.body)
    if body.observation != acceptor_schema(domain).observation:
        raise ContractError("Boolean capabilities require the snapshot's language acceptance observation.")


@dataclass(frozen=True, slots=True)
class LabelGraph[P]:
    algebra: PredicateAlgebra[P]
    initial: int
    rows: tuple[tuple[tuple[P, int], ...], ...]
    epsilon: tuple[tuple[int, ...], ...]
    scope: Scope = Scope.ALL_CONFIGS

    def analyze(self, evaluation: Evaluation) -> LabelAnalysis:
        validate_graph(self, frozenset(), evaluation)
        cells = tuple(partition(self.algebra, tuple(guard for guard, _ in row), evaluation) for row in self.rows)
        targets = tuple(tuple(target for _, target in row) for row in self.rows)
        reached = {self.initial}
        queue = deque([self.initial])
        while queue:
            source = queue.popleft()
            enabled = {targets[source][label] for cell in cells[source] for label in cell.labels}
            for target in (*enabled, *self.epsilon[source]):
                evaluation.consume(operations=1)
                if target not in reached:
                    reached.add(target)
                    queue.append(target)
        witness = self.algebra.witness

        def read(predicate: object, request: Evaluation) -> Attribute:
            assert witness is not None
            return witness(cast(P, predicate), request)

        return LabelAnalysis(
            cells,
            targets,
            self.epsilon,
            frozenset(reached),
            self.scope,
            None if witness is None else PureFunction(read),
        )


def transition_graph[P](graph: LabelGraph[P], finals: frozenset[int], evaluation: Evaluation) -> FiniteGraph:
    """Forget labels after deciding emptiness; keep epsilon edges and exact config coverage.

    This does not identify configs with controls. A control-graph checker needs
    an explicit producer that also establishes that correspondence and finals.
    """
    validate_graph(graph, finals, evaluation)
    evaluation.consume(bytes=32)
    rows: list[tuple[int, ...]] = []
    for row, epsilon in zip(graph.rows, graph.epsilon, strict=True):
        evaluation.consume(operations=1 + len(epsilon), bytes=32 + 8 * len(epsilon))
        targets = list(epsilon)
        for predicate, target in row:
            evaluation.consume(operations=1)
            if graph.algebra.is_empty is None:
                raise MissingImplementation("Transition topology requires predicate emptiness.")
            if not graph.algebra.is_empty(predicate, evaluation):
                evaluation.consume(bytes=8)
                targets.append(target)
        evaluation.consume(bytes=32 + 8 * len(targets))
        rows.append(tuple(targets))
    evaluation.consume(bytes=48 + 8 * len(rows))
    return FiniteGraph(graph.initial, tuple(rows), finals, graph.scope, epsilon=graph.epsilon)


def finite_labels(snapshot: Snapshot[object]) -> LabelSource[FinitePredicate[object]] | None:
    from naughtynodes.machine.predicate_product import product_labels

    product = product_labels(snapshot, FINITE_SOURCE)
    if product is not None:
        return product
    body = snapshot.body
    if not isinstance(body, MachineBody) or not isinstance(body.relation, FiniteRelation):
        return None
    if not isinstance(body.relation.storage, AcceptorStorage):
        return None  # A logical product need not offer all-config enumeration.
    return _FiniteLabels(body.relation)


@dataclass(frozen=True, slots=True)
class _FiniteLabels:
    relation: FiniteRelation
    scope: Scope = Scope.ALL_CONFIGS

    def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
        storage, domain = self.relation.storage, self.relation.schema.input
        assert isinstance(storage, AcceptorStorage)
        rows: list[tuple[tuple[FinitePredicate[object], int], ...]] = []
        epsilon: list[tuple[int, ...]] = []
        for state in range(storage.state_count):
            evaluation.consume(operations=1)
            arcs = self.relation.successors(state, evaluation)
            rows.append(
                tuple(
                    (FinitePredicate(domain, frozenset({arc.input})), arc.target)
                    for arc in arcs
                    if arc.input is not None
                )
            )
            epsilon.append(tuple(arc.target for arc in arcs if arc.input is None))
        return LabelGraph(
            FinitePredicate.algebra(domain, evaluation), storage.initial, tuple(rows), tuple(epsilon), self.scope
        )


FINITE_LABELS = Capability(DefinitionKey("naughtynodes.machine", "finite-label-algebra"), finite_labels)


def install_label_checkers[P](
    registry: Checkers, capability: Capability[object, LabelSource[P]], *, trusted: bool = False, priority: int = 0
) -> None:
    """The host authorizes scoped graph coverage; finite extent and partition are separate analyses."""
    family = DefinitionKey("naughtynodes.machine.labels", "analysis")
    for provider in capability.registrations:
        key = registry.register_provider(family, provider, trusted=trusted, priority=priority)
        if key is not None:
            _install_label_provider(registry, provider, key, family, trusted=trusted, priority=priority)


def _install_label_provider[P](
    registry: Checkers,
    capability: Capability[object, LabelSource[P]],
    key: DefinitionKey,
    family: DefinitionKey,
    *,
    trusted: bool,
    priority: int,
) -> None:

    def graph(snapshot: Snapshot[object], evaluation: Evaluation) -> LabelGraph[P]:
        def read(request: Evaluation) -> Generator[Request[object], object, LabelGraph[P]]:
            yield from ()
            result = capability.require(snapshot).graph(request)
            _validate_input(snapshot, result.algebra.domain)
            validate_graph(result, frozenset(), request)
            return result

        return evaluation.resolve(Request((graph, snapshot.identity), read))

    def extent(snapshot: Snapshot[object], options: Attributes, evaluation: Evaluation) -> LabelExtent:
        result = graph(snapshot, evaluation)
        return LabelExtent(len(result.rows), result.scope)

    def compute(snapshot: Snapshot[object], options: Attributes, evaluation: Evaluation) -> LabelAnalysis:
        return graph(snapshot, evaluation).analyze(evaluation)

    def topology(snapshot: Snapshot[object], options: Attributes, evaluation: Evaluation) -> GraphFacts:
        # Acyclicity observes no terminal locations; do not infer coaccessibility.
        return analyze_graph(transition_graph(graph(snapshot, evaluation), frozenset(), evaluation), evaluation)

    analysis = Analysis(DefinitionKey(key.namespace, f"{key.name}.partition"), STAGE, compute)
    finite_extent = Analysis(DefinitionKey(key.namespace, f"{key.name}.extent"), STAGE, extent)
    topology_analysis = Analysis(DefinitionKey(key.namespace, f"{key.name}.topology"), STAGE, topology)

    for scope in Scope:

        def acyclic(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            return graph_acyclic(registry.analyze(topology_analysis, snapshot, evaluation), scope, evaluation)

        def terminating(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            body = snapshot.body
            if not isinstance(body, MachineBody) or body.schema != acceptor_schema(body.schema.input):
                return Assessment(Verdict.UNKNOWN, "This label adapter declares finite-word Boolean runs only.")
            return graph_terminating(registry.analyze(topology_analysis, snapshot, evaluation), scope, evaluation)

        def epsilon_free(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            result = graph(snapshot, evaluation)
            for state, edges in enumerate(result.epsilon):
                evaluation.consume(operations=1)
                if edges:
                    if scope is Scope.ALL_CONFIGS:
                        return Assessment(Verdict.REFUTED, "An input-epsilon edge exists.", (state, edges[0]))
                    break
            else:
                if scope is Scope.ALL_CONFIGS and result.scope is Scope.REACHABLE:
                    return Assessment(
                        Verdict.UNKNOWN, "Reachable coverage cannot establish all-config epsilon freedom."
                    )
                return Assessment(Verdict.PROVEN)
            # Reachability needs nonempty labels, not their common partition.
            evaluation.consume(states=1, bytes=64)
            pending, seen = [result.initial], {result.initial}
            while pending:
                state = pending.pop()
                evaluation.consume(operations=1)
                if result.epsilon[state]:
                    return Assessment(
                        Verdict.REFUTED, "A reachable input-epsilon edge exists.", (state, result.epsilon[state][0])
                    )
                for predicate, target in result.rows[state]:
                    evaluation.consume(operations=1)
                    if target in seen:
                        continue
                    if result.algebra.is_empty is None:
                        raise MissingImplementation("Reachable epsilon analysis requires predicate emptiness.")
                    if not result.algebra.is_empty(predicate, evaluation):
                        evaluation.consume(states=1, bytes=40)
                        seen.add(target)
                        pending.append(target)
            return Assessment(Verdict.PROVEN)

        def deterministic(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            body = snapshot.body
            if not isinstance(body, MachineBody):
                raise ContractError("Label determinism requires a Machine snapshot.")
            schema = body.schema
            boolean = acceptor_schema(schema.input)
            if (
                body.observation != boolean.observation
                or schema.output != boolean.output
                or schema.aggregation != BOOLEAN.definition
                or schema.output_monoid is not None
                or schema.selection not in (boolean.selection, *(selection_key(s) for s in Selection))
            ):
                raise MissingImplementation(
                    "Label targets establish determinism only for Boolean acceptance without output; "
                    "other semantics require a checker of complete transition outcomes.",
                )
            result = registry.analyze(analysis, snapshot, evaluation)
            states = result.reachable if scope is Scope.REACHABLE else range(len(result.cells))
            for state in states:
                if result.epsilon[state]:
                    return Assessment(Verdict.REFUTED, "Epsilon transitions are not deterministic.", state)
                for cell in result.cells[state]:
                    targets = {result.targets[state][label] for label in cell.labels}
                    if len(targets) > 1:
                        return Assessment(
                            Verdict.REFUTED,
                            "Overlapping labels have distinct successors.",
                            LabelConflict(state, cell.predicate, tuple(sorted(targets)), result.witness),
                        )
            if scope is Scope.ALL_CONFIGS and result.scope is Scope.REACHABLE:
                return Assessment(Verdict.UNKNOWN, "Reachable enumeration cannot establish all-config determinism.")
            return Assessment(Verdict.PROVEN)

        def complete(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            result = registry.analyze(analysis, snapshot, evaluation)
            states = result.reachable if scope is Scope.REACHABLE else range(len(result.cells))
            for state in states:
                if any(not cell.labels for cell in result.cells[state]):
                    return Assessment(Verdict.REFUTED, "An event has no direct successor.", state)
            if scope is Scope.ALL_CONFIGS and result.scope is Scope.REACHABLE:
                return Assessment(Verdict.UNKNOWN, "Reachable enumeration cannot establish all-config completeness.")
            return Assessment(Verdict.PROVEN)

        def finite(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            result = registry.analyze(finite_extent, snapshot, evaluation)
            if scope is Scope.ALL_CONFIGS and result.scope is Scope.REACHABLE:
                return Assessment(Verdict.UNKNOWN, "Reachable enumeration cannot establish all-config finiteness.")
            return Assessment(Verdict.PROVEN)

        def enumerable(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
            if scope is Scope.REACHABLE:
                # A finite superset bounds reachability, but listing exactly its
                # reachable part also needs a way to decide enabled guards.
                registry.analyze(topology_analysis, snapshot, evaluation)
            elif registry.analyze(finite_extent, snapshot, evaluation).scope is Scope.REACHABLE:
                return Assessment(Verdict.UNKNOWN, "Reachable enumeration does not cover all configurations.")
            return Assessment(Verdict.PROVEN)

        for property_, inspect in (
            (Acyclic, acyclic),
            (Terminating, terminating),
            (EpsilonFree, epsilon_free),
            (Deterministic, deterministic),
            (Complete, complete),
            (FiniteControl, finite),
            (FiniteConfigurations, finite),
            (Enumerable, enumerable),
        ):
            definition = DefinitionKey(key.namespace, f"{key.name}.{property_.definition.name}.{scope.name}")
            if not registry.contains(definition):
                registry.register(
                    Checker(
                        definition,
                        property_.within(scope),
                        STAGE,
                        inspect,
                        priority=priority,
                        capabilities=(capability,),
                    ),
                    trusted=trusted,
                    family=family,
                )


@dataclass(frozen=True, slots=True)
class BooleanEnumeration[P]:
    """Publish a finite complete-config graph only after establishing reachable closure.

    A finite control projection of an infinite configuration system cannot supply
    a successful result. The procedure may exhaust its budget without proving
    finiteness or infinitude. Enumeration need not include unreachable configs;
    all-config evidence requires a separate scoped analysis or structural proof.
    """

    read: Callable[[Evaluation], tuple[LabelGraph[P], frozenset[int]]]


@dataclass(frozen=True, slots=True)
class BooleanBuilder[P]:
    """Check predicate applicability before constructing a completed destination graph.

    The read-only check declares compatibility with the algebra's predicates.
    Publication validates the destination's graph invariants; its failure never
    selects another builder.
    """

    publish: Callable[[LabelGraph[P], frozenset[int], Evaluation], Snapshot[MachineBody]]
    accepts: Callable[[PredicateAlgebra[P], Evaluation], bool] = field(kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "publish", PureFunction(self.publish))
        object.__setattr__(self, "accepts", PureFunction(self.accepts))

    def require(self, algebra: PredicateAlgebra[P], evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        accepted = self.accepts(algebra, evaluation)
        if type(accepted) is not bool:
            raise ContractError("Boolean builder applicability must be a Boolean decision.")
        if not accepted:
            raise MissingImplementation("Boolean builder cannot publish this predicate representation.")


@dataclass(frozen=True, slots=True)
class BooleanSource[P]:
    """Open an owned request-local cursor; finiteness and enumeration are separate.

    An opener cleans up any resources it acquires before failing to return a cursor.
    Published predicates, algebra and witnesses retain their own immutable owners;
    closing a cursor only releases its request-local resources.
    Totality promises that valid queries do not have a semantic Undefined result;
    it does not promise termination, finite configs or unlimited resources.
    Ordinary Boolean product requires this declaration before opening any factor.
    """

    open: Callable[[Evaluation], BooleanCursor[P]]
    witness: Callable[[P, Evaluation], object] | None = None
    total: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.total) is not bool:
            raise ContractError("Boolean totality must be an explicit Boolean declaration.")
        # Published compositions retain the selected executable definitions.
        if not isinstance(self.open, PureFunction):
            object.__setattr__(self, "open", PureFunction(self.open))
        if self.witness is not None and not isinstance(self.witness, PureFunction):
            object.__setattr__(self, "witness", PureFunction(self.witness))


class BooleanCursor[P](Closable, Protocol):
    """The opening consumer closes on success or failure; close is idempotent.

    Algorithms borrowing a cursor never close it. Queries after close are invalid.
    """

    @property
    def algebra(self) -> PredicateAlgebra[P]: ...

    @property
    def initial(self) -> int: ...

    @property
    def epsilon_free(self) -> bool: ...

    def accepting(self, state: int) -> bool: ...

    def successors(self, state: int) -> tuple[tuple[P, int], ...]: ...


@dataclass
class _GraphCursor[P]:
    graph: LabelGraph[P]
    finals: frozenset[int]
    evaluation: Evaluation
    closed: bool = False

    def close(self) -> None:
        self.closed = True

    def _require_open(self) -> None:
        if self.closed:
            raise ContractError("Boolean cursor is closed.")

    @property
    def algebra(self) -> PredicateAlgebra[P]:
        return self.graph.algebra

    @property
    def initial(self) -> int:
        return self.graph.initial

    @property
    def epsilon_free(self) -> bool:
        self.evaluation.consume(operations=len(self.graph.epsilon))
        return not any(self.graph.epsilon)

    def accepting(self, state: int) -> bool:
        self._require_open()
        self.evaluation.consume(operations=1)
        return state in self.finals

    def successors(self, state: int) -> tuple[tuple[P, int], ...]:
        self._require_open()
        self.evaluation.consume(operations=1)
        return self.graph.rows[state]


def open_boolean[P](source: BooleanSource[P], evaluation: Evaluation) -> BooleanCursor[P]:
    evaluation.consume(operations=1, bytes=32)
    return source.open(evaluation)


def enumerate_reachable[P](cursor: BooleanCursor[P], evaluation: Evaluation) -> tuple[LabelGraph[P], frozenset[int]]:
    """Borrow a cursor to complete a reachable closure, never publishing a partial graph.

    Consumers must supply a finite exploration budget or establish termination
    independently. Every discovered config is expanded, including rejecting ones.
    This procedure charges the graph it constructs; the cursor charges its own
    queries and storage. Shared predicates and repeated config handles are not copied.
    The caller owns and closes the cursor, including on failure.
    """
    if not cursor.epsilon_free:
        raise PreconditionError("Reachable cursor exploration requires epsilon-free successors.")
    if type(cursor.initial) is not int or cursor.initial < 0:
        raise ContractError("A Boolean cursor needs a nonnegative initial complete-config handle.")
    evaluation.consume(states=1, bytes=80)
    states = [cursor.initial]
    indices = {cursor.initial: 0}
    rows: list[tuple[tuple[P, int], ...]] = []
    finals: set[int] = set()
    for state in states:
        evaluation.consume(operations=1, bytes=32)
        accepting = cursor.accepting(state)
        if type(accepting) is not bool:
            raise ContractError("Boolean cursor acceptance must be a Boolean decision.")
        if accepting:
            evaluation.consume(bytes=16)
            finals.add(indices[state])
        row: list[tuple[P, int]] = []
        for label, target in cursor.successors(state):
            evaluation.consume(operations=1)
            cursor.algebra.validate(label)
            if type(target) is not int or target < 0:
                raise ContractError("Boolean successors must name complete-config handles.")
            if target not in indices:
                evaluation.consume(states=1, bytes=48)
                indices[target] = len(states)
                states.append(target)
            evaluation.consume(transitions=1, bytes=24)
            row.append((label, indices[target]))
        evaluation.consume(bytes=8 * len(row))
        rows.append(tuple(row))
    evaluation.consume(bytes=24 * len(rows) + 8 * len(finals))
    return LabelGraph(cursor.algebra, 0, tuple(rows), tuple(() for _ in rows), Scope.REACHABLE), frozenset(finals)


def enumerated_source[P](
    source: BooleanEnumeration[P], *, witness: Callable[[P, Evaluation], object] | None = None
) -> BooleanSource[P]:
    """Explicit adapter for representations that only offer a finite graph."""

    def open(evaluation: Evaluation) -> BooleanCursor[P]:
        graph, finals = read_graph(source, evaluation)
        return _GraphCursor(graph, finals, evaluation)

    return BooleanSource(open, witness, total=True)


def read_graph[P](source: BooleanEnumeration[P], evaluation: Evaluation) -> tuple[LabelGraph[P], frozenset[int]]:
    BOOLEAN.require(IDEMPOTENT_ADD)
    graph, finals = source.read(evaluation)
    validate_graph(graph, finals, evaluation)
    return graph, finals


def validate_graph[P](graph: LabelGraph[P], finals: frozenset[int], evaluation: Evaluation) -> None:
    """Validate complete config references without changing labels, epsilon edges or final choices."""
    if type(graph.rows) is not tuple or type(graph.epsilon) is not tuple or type(finals) is not frozenset:
        raise ContractError("Label graphs and final locations must be immutable.")
    size = len(graph.rows)
    evaluation.consume(operations=1)
    if not isinstance(cast(object, graph.scope), Scope):
        raise ContractError("Complete-config enumeration must declare its coverage scope.")
    graph.algebra.validate(graph.algebra.universe)
    if len(graph.epsilon) != size or type(graph.initial) is not int or not 0 <= graph.initial < size:
        raise ContractError("Invalid complete-config enumeration.")
    for state in finals:
        evaluation.consume(operations=1)
        if type(state) is not int or not 0 <= state < size:
            raise ContractError("Invalid final location.")
    for input_row, epsilon in zip(graph.rows, graph.epsilon, strict=True):
        evaluation.consume(operations=1)
        if type(input_row) is not tuple or type(epsilon) is not tuple:
            raise ContractError("Label graph rows must be immutable.")
        for edge in input_row:
            evaluation.consume(operations=1)
            if type(edge) is not tuple or len(edge) != 2:
                raise ContractError("Invalid predicate transition.")
            guard, target = edge
            graph.algebra.validate(guard)
            if type(target) is not int or not 0 <= target < size:
                raise ContractError("Invalid predicate transition target.")
        for target in epsilon:
            evaluation.consume(operations=1)
            if type(target) is not int or not 0 <= target < size:
                raise ContractError("Invalid epsilon transition target.")


def _closure[P](graph: LabelGraph[P], states: frozenset[int], evaluation: Evaluation) -> frozenset[int]:
    evaluation.consume(operations=len(states), bytes=16 * len(states))
    reached = set(states)
    pending = list(states)
    while pending:
        for target in graph.epsilon[pending.pop()]:
            evaluation.consume(operations=1)
            if target not in reached:
                evaluation.consume(bytes=16)
                reached.add(target)
                pending.append(target)
    return frozenset(reached)


def _arcs[P](graph: LabelGraph[P], states: frozenset[int], evaluation: Evaluation) -> tuple[tuple[P, int], ...]:
    evaluation.consume(operations=len(states), bytes=8 * sum(len(graph.rows[q]) for q in states))
    return tuple(arc for state in sorted(states) for arc in graph.rows[state])


def subset_construction[P](
    source: BooleanEnumeration[P], builder: BooleanBuilder[P], evaluation: Evaluation
) -> Snapshot[MachineBody]:
    graph, finals = read_graph(source, evaluation)
    graph.algebra.require_partition()
    builder.require(graph.algebra, evaluation)
    return _subset_construction(graph, finals, builder, evaluation)


def _subset_construction[P](
    graph: LabelGraph[P], finals: frozenset[int], builder: BooleanBuilder[P], evaluation: Evaluation
) -> Snapshot[MachineBody]:
    initial = _closure(graph, frozenset((graph.initial,)), evaluation)
    subsets = {initial: 0}
    pending = deque((initial,))
    rows: list[tuple[tuple[P, int], ...]] = []
    accepting: set[int] = set()
    evaluation.consume(states=1, bytes=8 * len(initial))
    while pending:
        states = pending.popleft()
        evaluation.consume(operations=1)
        if states & finals:
            accepting.add(subsets[states])
        arcs = _arcs(graph, states, evaluation)
        evaluation.consume(operations=len(arcs))
        row: list[tuple[P, int]] = []
        for cell in partition(graph.algebra, tuple(guard for guard, _ in arcs), evaluation):
            if not cell.labels:
                continue  # A partial DFA; no unnecessary rejecting sink.
            evaluation.consume(operations=len(cell.labels))
            destination = _closure(graph, frozenset(arcs[i][1] for i in cell.labels), evaluation)
            if destination not in subsets:
                evaluation.consume(states=1, bytes=8 * len(destination))
                subsets[destination] = len(subsets)
                pending.append(destination)
            evaluation.consume(transitions=1)
            row.append((cell.predicate, subsets[destination]))
        rows.append(tuple(row))
    result = LabelGraph(graph.algebra, 0, tuple(rows), tuple(() for _ in rows))
    return builder.publish(result, frozenset(accepting), evaluation)


def _prepare_transform[P](
    enumeration: Capability[object, BooleanEnumeration[P]],
    builders: Capability[object, BooleanBuilder[P]],
    snapshot: Snapshot[MachineBody],
    evaluation: Evaluation,
) -> tuple[LabelGraph[P], frozenset[int], BooleanBuilder[P]]:
    """Select and retain a compatible enumeration/builder pair before the algorithm runs."""

    def read(
        request: Evaluation,
    ) -> Generator[Request[object], object, tuple[LabelGraph[P], frozenset[int], BooleanBuilder[P]]]:
        yield from ()

        def check(
            source: BooleanEnumeration[P], request: Evaluation
        ) -> tuple[LabelGraph[P], frozenset[int], BooleanBuilder[P]]:
            graph, finals = read_graph(source, request)
            validate_boolean_source(snapshot, graph.algebra.domain)
            graph.algebra.require_partition()

            def compatible(builder: BooleanBuilder[P], request: Evaluation) -> BooleanBuilder[P]:
                builder.require(graph.algebra, request)
                return builder

            return graph, finals, builders.prepare(snapshot, request, compatible)

        return enumeration.prepare(snapshot, request, check)

    # The retained Request closure owns the capability, preventing identity reuse.
    return evaluation.resolve(Request((_prepare_transform, id(enumeration), id(builders), snapshot.identity), read))


def _supports_partition[P](
    enumeration: Capability[object, BooleanEnumeration[P]],
    builder: Capability[object, BooleanBuilder[P]],
    snapshot: Snapshot[MachineBody],
    evaluation: Evaluation,
) -> bool:
    _prepare_transform(enumeration, builder, snapshot, evaluation)
    return True


def install_determinizer[P](
    registry: Kernels[MachineBody, None, Snapshot[MachineBody]],
    enumeration: Capability[object, BooleanEnumeration[P]],
    builder: Capability[object, BooleanBuilder[P]],
    *,
    priority: int = 0,
) -> None:
    from naughtynodes.machine.opt import DETERMINIZE

    if registry.stage != STAGE or registry.operation != DETERMINIZE.definition:
        raise ContractError("Label subset construction implements Machine Boolean determinization.")
    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.machine.labels", "determinize").derive(
                enumeration.definition, builder.definition
            ),
            lambda _: True,
            lambda snapshot, _argument, evaluation: _subset_construction(
                *_prepare_transform(enumeration, builder, snapshot, evaluation), evaluation
            ),
            supports_argument=lambda snapshot, _argument, evaluation: _supports_partition(
                enumeration, builder, snapshot, evaluation
            ),
            capabilities=(enumeration, builder),
            priority=priority,
        )
    )


def install_product[P](
    registry: Kernels[MachineBody, Snapshot[MachineBody], MachineBody],
    capability: Capability[object, BooleanSource[P]],
    *,
    builder: Capability[object, BooleanBuilder[P]] | None = None,
    priority: int = 0,
) -> None:
    from naughtynodes.machine.operations import PRODUCT
    from naughtynodes.machine.predicate_product import prepare_product

    if registry.stage != STAGE or registry.operation != PRODUCT:
        raise ContractError("Label product implements Machine Boolean intersection.")

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> MachineBody:
        return prepare_product(left, right, capability, evaluation, builder=builder)

    def supports(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> bool:
        run(left, right, evaluation)
        return True

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.machine.labels", "product").derive(
                capability.definition,
                None if builder is None else builder.definition,
            ),
            lambda _: True,
            run,
            capabilities=(capability,),
            right_capabilities=(capability,),
            supports_argument=supports,
            priority=priority,
        )
    )


type _SubsetPair = tuple[frozenset[int], frozenset[int]]


class _ComparisonCursor[P]:
    """Borrow a demand cursor; finite graphs supply an explicit epsilon-closure adapter."""

    def __init__(
        self,
        cursor: BooleanCursor[P],
        witness: Callable[[P, Evaluation], object] | None,
        evaluation: Evaluation,
    ) -> None:
        self.cursor, self.witness = cursor, witness
        self.graph = cursor.graph if isinstance(cursor, _GraphCursor) and not cursor.epsilon_free else None
        self.algebra = cursor.algebra
        if type(cursor.initial) is not int or cursor.initial < 0:
            raise ContractError("Boolean cursors need a nonnegative initial complete-config handle.")
        self.initial = self.closure(frozenset((cursor.initial,)), evaluation)

    def closure(self, states: frozenset[int], evaluation: Evaluation) -> frozenset[int]:
        return states if self.graph is None else _closure(self.graph, states, evaluation)

    def accepting(self, states: frozenset[int], evaluation: Evaluation) -> bool:
        for state in states:
            evaluation.consume(operations=1)
            accepted = self.cursor.accepting(state)
            if type(accepted) is not bool:
                raise ContractError("Boolean cursor acceptance must be a Boolean decision.")
            if accepted:
                return True
        return False

    def arcs(self, states: frozenset[int], evaluation: Evaluation) -> tuple[tuple[P, int], ...]:
        evaluation.consume(operations=len(states), bytes=32 + 8 * len(states))
        arcs: list[tuple[P, int]] = []
        for state in sorted(states):
            for guard, target in self.cursor.successors(state):
                evaluation.consume(operations=1)
                self.algebra.validate(guard)
                if type(target) is not int or target < 0:
                    raise ContractError("Boolean successors must name complete-config handles.")
                evaluation.consume(bytes=16)
                arcs.append((guard, target))
        evaluation.consume(bytes=8 * len(arcs))
        return tuple(arcs)


def _graph_source[P](
    graph: LabelGraph[P], finals: frozenset[int], witness: Callable[[P, Evaluation], object] | None
) -> BooleanSource[P]:
    # Retain completed immutable data, never an opened cursor or its evaluation.
    return BooleanSource(lambda request: _GraphCursor(graph, finals, request), witness, total=True)


@contextmanager
def _comparison_cursor[P](
    source: BooleanSource[P],
    cursor: BooleanCursor[P],
    evaluation: Evaluation,
    enumeration: BooleanEnumeration[P] | None,
) -> Generator[tuple[_ComparisonCursor[P], BooleanSource[P]]]:
    """Borrow the input cursor, owning any temporary closure adapter separately."""
    if isinstance(cursor, _GraphCursor):
        yield (
            _ComparisonCursor(cursor, source.witness, evaluation),
            _graph_source(cursor.graph, cursor.finals, source.witness),
        )
    elif cursor.epsilon_free:
        yield _ComparisonCursor(cursor, source.witness, evaluation), source
    else:
        if enumeration is None:
            raise MissingImplementation("Input epsilon closure needs a finite enumeration capability.")
        graph, finals = read_graph(enumeration, evaluation)
        if graph.algebra.domain != cursor.algebra.domain:
            raise ContractError("Boolean enumeration changed the cursor's input domain.")
        # A graph with a different local predicate representation must use its
        # own representative reader, independently of the input cursor's lifetime.
        witness = (
            source.witness if graph.algebra.representation is cursor.algebra.representation else graph.algebra.witness
        )
        selected = _graph_source(graph, finals, witness)
        with closing(open_boolean(selected, evaluation), evaluation) as adapted:
            yield _ComparisonCursor(adapted, witness, evaluation), selected


def label_equivalent[P](
    left: BooleanSource[P],
    right: BooleanSource[P],
    evaluation: Evaluation,
    *,
    left_enumeration: BooleanEnumeration[P] | None = None,
    right_enumeration: BooleanEnumeration[P] | None = None,
) -> Equivalent | LanguageDifference[object]:
    """Finite-config BFS; the invoking kernel separately establishes scoped finiteness."""
    with (
        closing(open_boolean(left, evaluation), evaluation) as first,
        _comparison_cursor(left, first, evaluation, left_enumeration) as (lhs, _),
        closing(open_boolean(right, evaluation), evaluation) as second,
        _comparison_cursor(right, second, evaluation, right_enumeration) as (rhs, _),
    ):
        _check_comparison(lhs, rhs)
        return _label_equivalent(lhs, rhs, evaluation)


def _check_comparison[P](lhs: _ComparisonCursor[P], rhs: _ComparisonCursor[P]) -> None:
    lhs.algebra.require_compatible(rhs.algebra)
    lhs.algebra.require_partition()


def _label_equivalent[P](
    lhs: _ComparisonCursor[P],
    rhs: _ComparisonCursor[P],
    evaluation: Evaluation,
) -> Equivalent | LanguageDifference[object]:
    from naughtynodes.machine.analysis import Equivalent, LanguageDifference, StructuralWord

    initial = lhs.initial, rhs.initial
    evaluation.consume(states=1, bytes=64 + 8 * sum(map(len, initial)))
    parents: dict[_SubsetPair, tuple[_SubsetPair, P] | None] = {initial: None}
    pending = deque((initial,))
    while pending:
        pair = pending.popleft()
        evaluation.consume(operations=1)
        a, b = pair
        accepts_left, accepts_right = lhs.accepting(a, evaluation), rhs.accepting(b, evaluation)
        if accepts_left != accepts_right:
            path: list[P] = []
            predecessor = parents[pair]
            while predecessor is not None:
                evaluation.consume(operations=1, bytes=8)
                pair, predicate = predecessor
                path.append(predicate)
                predecessor = parents[pair]
            evaluation.consume(operations=len(path), bytes=8 * len(path))
            witness = StructuralWord.from_labels(lhs.algebra.domain, tuple(reversed(path)), lhs.witness)
            return LanguageDifference(witness, accepts_left, accepts_right)
        first, second = lhs.arcs(a, evaluation), rhs.arcs(b, evaluation)
        evaluation.consume(bytes=8 * (len(first) + len(second)))
        arcs = first + second
        for cell in partition(lhs.algebra, tuple(guard for guard, _ in arcs), evaluation):
            evaluation.consume(operations=len(cell.labels), transitions=1, bytes=16 * len(cell.labels))
            target = (
                lhs.closure(frozenset(arcs[i][1] for i in cell.labels if i < len(first)), evaluation),
                rhs.closure(frozenset(arcs[i][1] for i in cell.labels if i >= len(first)), evaluation),
            )
            if target != (frozenset(), frozenset()) and target not in parents:
                evaluation.consume(states=1, bytes=64 + 8 * sum(map(len, target)))
                parents[target] = ((a, b), cell.predicate)
                pending.append(target)
    return Equivalent()


def install_equivalence[P](
    registry: Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]],
    capability: Capability[object, BooleanSource[P]],
    *,
    enumeration: Capability[object, BooleanEnumeration[P]] | None = None,
    priority: int = 0,
) -> None:
    from naughtynodes.machine.analysis import EQUIVALENT, bind_comparison

    if registry.stage != STAGE or registry.operation != EQUIVALENT.definition:
        raise ContractError("Label equivalence implements Machine Boolean language comparison.")

    def candidate[R](
        snapshot: Snapshot[MachineBody],
        request: Evaluation,
        check: Callable[[_ComparisonCursor[P], BooleanSource[P], Evaluation], R],
    ) -> R:
        def prepare(source: BooleanSource[P], request: Evaluation) -> R:
            with closing(open_boolean(source, request), request) as cursor:
                validate_boolean_source(snapshot, cursor.algebra.domain)

                def with_graph(graph: BooleanEnumeration[P] | None, request: Evaluation) -> R:
                    with _comparison_cursor(source, cursor, request, graph) as (prepared, selected):
                        validate_boolean_source(snapshot, prepared.algebra.domain)
                        prepared.algebra.require_partition()
                        return check(prepared, selected, request)

                if not cursor.epsilon_free and not isinstance(cursor, _GraphCursor) and enumeration is not None:
                    return enumeration.prepare(snapshot, request, with_graph)
                return with_graph(None, request)

        return capability.prepare(snapshot, request, prepare)

    def prepare(
        left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation
    ) -> tuple[BooleanSource[P], BooleanSource[P]]:
        def open(
            request: Evaluation,
        ) -> Generator[Request[object], object, tuple[BooleanSource[P], BooleanSource[P]]]:
            yield from ()

            def first(
                lhs: _ComparisonCursor[P], left_source: BooleanSource[P], request: Evaluation
            ) -> tuple[BooleanSource[P], BooleanSource[P]]:
                def second(
                    rhs: _ComparisonCursor[P], right_source: BooleanSource[P], request: Evaluation
                ) -> tuple[BooleanSource[P], BooleanSource[P]]:
                    _check_comparison(lhs, rhs)
                    return left_source, right_source

                return candidate(right, request, second)

            return candidate(left, request, first)

        return evaluation.resolve(Request((prepare, left.identity, right.identity), open))

    def supports(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> bool:
        prepare(left, right, evaluation)
        return True

    def run(
        left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation
    ) -> Equivalent | Inequivalent[object]:
        return bind_comparison(label_equivalent(*prepare(left, right, evaluation), evaluation), left, right, evaluation)

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.machine.labels", "equivalent").derive(
                capability.definition, None if enumeration is None else enumeration.definition
            ),
            lambda _: True,
            run,
            capabilities=(capability,),
            right_capabilities=(capability,),
            requires=(FiniteConfigurations.within(Scope.REACHABLE),),
            right_requires=(FiniteConfigurations.within(Scope.REACHABLE),),
            supports_argument=supports,
            priority=priority,
        )
    )


def minimize_labels[P](
    source: BooleanEnumeration[P], builder: BooleanBuilder[P], evaluation: Evaluation
) -> Snapshot[MachineBody]:
    """Refine reachable DFA blocks over predicate cells, including an implicit rejecting sink."""
    graph, finals = read_graph(source, evaluation)
    graph.algebra.require_partition()
    builder.require(graph.algebra, evaluation)
    return _minimize_labels(graph, finals, builder, evaluation)


def _minimize_labels[P](
    graph: LabelGraph[P], finals: frozenset[int], builder: BooleanBuilder[P], evaluation: Evaluation
) -> Snapshot[MachineBody]:
    from naughtynodes.machine.quotient import minimize_outputs

    result = minimize_outputs(graph, tuple(True if q in finals else None for q in range(len(graph.rows))), evaluation)
    accepting = frozenset(q for q, output in enumerate(result.outputs) if output is not None)
    return builder.publish(result.graph, accepting, evaluation)


def install_minimizer[P](
    registry: Kernels[MachineBody, None, Snapshot[MachineBody]],
    enumeration: Capability[object, BooleanEnumeration[P]],
    builder: Capability[object, BooleanBuilder[P]],
    *,
    priority: int = 0,
) -> None:
    from naughtynodes.machine.opt import MINIMIZE

    if registry.stage != STAGE or registry.operation != MINIMIZE.definition:
        raise ContractError("Label minimization implements Machine Boolean DFA minimization.")
    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.machine.labels", "minimize").derive(enumeration.definition, builder.definition),
            lambda _: True,
            lambda snapshot, _argument, evaluation: _minimize_labels(
                *_prepare_transform(enumeration, builder, snapshot, evaluation), evaluation
            ),
            supports_argument=lambda snapshot, _argument, evaluation: _supports_partition(
                enumeration, builder, snapshot, evaluation
            ),
            requires=(Deterministic,),
            capabilities=(enumeration, builder),
            priority=priority,
        )
    )


@dataclass
class _NativeCursor:
    relation: FiniteRelation
    algebra: PredicateAlgebra[FinitePredicate[object]]
    evaluation: Evaluation
    closed: bool = False

    def close(self) -> None:
        self.closed = True

    def _require_open(self) -> None:
        if self.closed:
            raise ContractError("Boolean native cursor is closed.")

    @property
    def initial(self) -> int:
        return self.relation.storage.initial

    @property
    def epsilon_free(self) -> bool:
        return self.relation.storage.epsilon_free

    def accepting(self, state: int) -> bool:
        self._require_open()
        return self.relation.accepting(state, self.evaluation)

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        self._require_open()
        if not self.epsilon_free:
            raise PreconditionError("Label cursors require epsilon-free native factors.")
        arcs = self.relation.successors(state, self.evaluation)
        self.evaluation.consume(operations=len(arcs), bytes=64 * len(arcs))
        return tuple(
            (FinitePredicate(self.relation.schema.input, frozenset({arc.input})), arc.target)
            for arc in arcs
            if arc.input is not None
        )


def finite_enumeration(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
    from naughtynodes.machine.config_labels import enumeration
    from naughtynodes.machine.predicate_product import product_enumeration

    product: BooleanEnumeration[FinitePredicate[object]] | None = product_enumeration(snapshot, FINITE_SOURCE)
    if product is not None:
        return product
    configs = enumeration(snapshot)
    if configs is not None:
        return configs
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, FiniteRelation):
        return None
    relation = snapshot.body.relation

    def read(evaluation: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
        table = relation
        if not isinstance(table.storage, AcceptorStorage):
            with native_errors(evaluation):
                result = native_materialize(table.storage, limits(evaluation))
            charge(evaluation, result.usage)
            table = FiniteRelation(table.schema, result.storage)
        assert isinstance(table.storage, AcceptorStorage)
        labels = _FiniteLabels(table, Scope.ALL_CONFIGS if table is relation else Scope.REACHABLE)
        graph = labels.graph(evaluation)
        evaluation.consume(operations=table.storage.state_count, bytes=8 * table.storage.state_count)
        return graph, frozenset(q for q in range(table.storage.state_count) if table.accepting(q, evaluation))

    return BooleanEnumeration(read)


def finite_builder(snapshot: Snapshot[object]) -> BooleanBuilder[FinitePredicate[object]] | None:
    if (
        not isinstance(snapshot.body, MachineBody)
        or snapshot.body.observation != acceptor_schema(snapshot.body.schema.input).observation
        or snapshot.context.domain_size(snapshot.body.schema.input) is None
    ):
        return None
    input_domain = snapshot.body.schema.input

    def publish(
        graph: LabelGraph[FinitePredicate[object]],
        finals: frozenset[int],
        evaluation: Evaluation,
    ) -> Snapshot[MachineBody]:
        validate_graph(graph, finals, evaluation)
        domain = graph.algebra.domain
        if domain != input_domain or graph.algebra.representation is not FinitePredicate.representation:
            raise ContractError("Finite graph construction changed its input domain or predicate representation.")
        base = AcceptorStorage.storage_size(0, 0)
        state_bytes = AcceptorStorage.storage_size(1, 0) - base
        edge_bytes = AcceptorStorage.storage_size(0, 1) - base
        evaluation.consume(operations=1, bytes=base)
        draft = AcceptorDraft(domain.context.native, domain.identity)
        try:
            states: list[StateHandle] = []
            for _ in graph.rows:
                evaluation.consume(operations=1, states=1, bytes=16 + state_bytes)
                states.append(draft.state())
            draft.set_initial(states[graph.initial])
            for q in finals:
                evaluation.consume(operations=1)
                draft.set_final(states[q])
            edges = 0
            for q, row in enumerate(graph.rows):
                for guard, target in row:
                    evaluation.consume(operations=len(guard.indices), bytes=8 * len(guard.indices))
                    for label in sorted(guard.indices):
                        evaluation.consume(operations=1, transitions=1, bytes=edge_bytes)
                        draft.transition(states[q], draft.symbol(label), states[target])
                        edges += 1
                for target in graph.epsilon[q]:
                    evaluation.consume(operations=1, transitions=1, bytes=edge_bytes)
                    draft.transition(states[q], None, states[target])
                    edges += 1
            evaluation.consume(operations=1 + len(states) + edges)
            storage = draft.finish()
            observe(evaluation, storage.identity, states=0, transitions=0, bytes=0)
            return evaluation.snapshot(MachineIR.from_storage(domain, storage))
        finally:
            draft.close()

    return BooleanBuilder(
        publish,
        accepts=lambda algebra, _e: (
            algebra.domain == input_domain and algebra.representation is FinitePredicate.representation
        ),
    )


def finite_source(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    from naughtynodes.machine.config_labels import source
    from naughtynodes.machine.predicate_product import product_source
    from naughtynodes.machine.stack import boolean_source

    product: BooleanSource[FinitePredicate[object]] | None = product_source(snapshot, FINITE_SOURCE)
    if product is not None:
        return product
    configs = source(snapshot)
    if configs is not None:
        return configs
    stack = boolean_source(snapshot)
    if stack is not None:
        return stack
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, FiniteRelation):
        return None
    relation = snapshot.body.relation

    def witness(guard: FinitePredicate[object], evaluation: Evaluation) -> object:
        symbols = guard.domain.context.domain_values(guard.domain)
        if symbols is None:
            raise MissingImplementation("No semantic symbols are bound to the finite predicate domain.")
        evaluation.consume(operations=len(guard.indices))
        return symbols[min(guard.indices)]

    return BooleanSource(
        lambda e: _NativeCursor(relation, FinitePredicate.algebra(relation.schema.input, e), e),
        witness,
        total=True,
    )


FINITE_SOURCE = Capability(DefinitionKey("naughtynodes.machine", "finite-boolean-source"), finite_source)
FINITE_ENUMERATION = Capability(DefinitionKey("naughtynodes.machine", "finite-boolean-enumeration"), finite_enumeration)
FINITE_BUILDER = Capability(DefinitionKey("naughtynodes.machine", "finite-boolean-builder"), finite_builder)
