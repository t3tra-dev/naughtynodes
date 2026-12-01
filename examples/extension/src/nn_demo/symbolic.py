"""An external integer-interval model with finite control and a non-enumerated alphabet."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from types import TracebackType
from typing import Self
from uuid import UUID, uuid4

from naughtynodes.algebra.predicates import BOOLEAN_PARTITION, PredicateAlgebra
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.execution import Execution
from naughtynodes.foundation import Context, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, PreconditionError
from naughtynodes.foundation.ir import Attributes
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.graph_analysis import GraphFacts
from naughtynodes.graph_analysis import analyze as analyze_graph
from naughtynodes.graph_analysis import install_checkers as install_graph_checkers
from naughtynodes.machine.analysis import EQUIVALENT, Equivalent, Inequivalent
from naughtynodes.machine.labels import (
    BooleanBuilder,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    LabelSource,
    enumerated_source,
    install_determinizer,
    install_equivalence,
    install_label_checkers,
    install_minimizer,
    install_product,
    transition_graph,
    validate_graph,
)
from naughtynodes.machine.operations import PRODUCT, acceptance_kernels
from naughtynodes.machine.opt import DETERMINIZE, MINIMIZE
from naughtynodes.machine.predicate_product import product_labels
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, capability
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import Analysis, Assessment, Checker, Checkers, FiniteAlphabet, Verdict
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.semantics.finite import Effect, Guard
from naughtynodes.standard import acceptance
from naughtynodes.transition import MachineSchema

MIN_INT, END_INT = -(1 << 63), 1 << 63
DOMAIN = DefinitionKey("nn_demo", "int64")
_INTERVAL_REPRESENTATION = object()


def integer_domain(context: Context) -> Type[int]:
    return context.intern_type(DOMAIN, int)


def integer(value: object) -> int:
    if type(value) is not int or not MIN_INT <= value < END_INT:
        raise ContractError("Expected a signed 64-bit integer event.")
    return value


@dataclass(frozen=True, slots=True)
class IntegerInputs:
    """The symbolic model's same int64 domain, usable by typed config input reads without enumeration."""

    type: Type[int]

    def __post_init__(self) -> None:
        if self.type != integer_domain(self.type.context):
            raise ContractError("Integer input must use this symbolic model's int64 domain.")

    @property
    def context(self) -> Context:
        return self.type.context

    @property
    def encoding(self) -> ScalarEncoding:
        return ScalarEncoding(self.type, MIN_INT, END_INT - 1, interpretation=CANONICAL_SCALAR)

    def encode(self, symbol: int, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1, bytes=8)
        result = integer(symbol)
        evaluation.consume(operations=max(1, (result.bit_length() + 31) // 32))
        return result


@dataclass(frozen=True, slots=True)
class Intervals:
    domain: Type[int]
    ranges: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if self.domain != integer_domain(self.domain.context) or type(self.ranges) is not tuple:
            raise ContractError("Interval predicate requires the integer domain and immutable ranges.")
        previous = MIN_INT - 1
        for pair in self.ranges:
            if type(pair) is not tuple or len(pair) != 2:
                raise ContractError("Expected interval endpoints.")
            lo, hi = pair
            if type(lo) is not int or type(hi) is not int or not MIN_INT <= lo < hi <= END_INT or lo <= previous:
                raise ContractError("Intervals must be nonempty, ordered, disjoint and coalesced.")
            previous = hi

    def _require(self, other: Intervals) -> None:
        if self.domain != other.domain:
            raise ContractError("Predicate domains must match.")

    def __or__(self, other: Intervals) -> Intervals:
        self._require(other)
        merged: list[tuple[int, int]] = []
        for lo, hi in sorted((*self.ranges, *other.ranges)):
            if merged and lo <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(hi, merged[-1][1])
            else:
                merged.append((lo, hi))
        return Intervals(self.domain, tuple(merged))

    def __and__(self, other: Intervals) -> Intervals:
        return self.intersection(other, Evaluation())

    def intersection(self, other: Intervals, evaluation: Evaluation) -> Intervals:
        self._require(other)
        parts: list[tuple[int, int]] = []
        i = j = 0
        while i < len(self.ranges) and j < len(other.ranges):
            evaluation.consume(operations=1)
            a, b = self.ranges[i]
            c, d = other.ranges[j]
            if max(a, c) < min(b, d):
                evaluation.consume(bytes=16)
                parts.append((max(a, c), min(b, d)))
            if b <= d:
                i += 1
            else:
                j += 1
        evaluation.consume(operations=1 + len(parts), bytes=32 + 8 * len(parts))
        return Intervals(self.domain, tuple(parts))

    def __invert__(self) -> Intervals:
        return self.complement(Evaluation())

    def complement(self, evaluation: Evaluation) -> Intervals:
        previous = MIN_INT
        gaps: list[tuple[int, int]] = []
        for lo, hi in self.ranges:
            evaluation.consume(operations=1)
            if previous < lo:
                evaluation.consume(bytes=16)
                gaps.append((previous, lo))
            previous = hi
        if previous < END_INT:
            evaluation.consume(bytes=16)
            gaps.append((previous, END_INT))
        evaluation.consume(operations=1 + len(gaps), bytes=32 + 8 * len(gaps))
        return Intervals(self.domain, tuple(gaps))

    @staticmethod
    def algebra(domain: Type[int], evaluation: Evaluation) -> PredicateAlgebra[Intervals]:
        def empty(guard: Intervals, request: Evaluation) -> bool:
            request.consume(operations=1)
            return not guard.ranges

        def witness(guard: Intervals, request: Evaluation) -> int:
            request.consume(operations=1)
            if not guard.ranges:
                raise ContractError("An empty predicate has no witness.")
            return guard.ranges[0][0]

        def matches(guard: Intervals, value: int, request: Evaluation) -> bool:
            for lo, hi in guard.ranges:
                request.consume(operations=1)
                if type(value) is int and lo <= value < hi:
                    return True
            return False

        evaluation.consume(operations=1, bytes=48)
        return PredicateAlgebra(
            domain,
            Intervals(domain, ((MIN_INT, END_INT),)),
            lambda guard: guard.domain,
            lambda left, right, request: left.intersection(right, request),
            lambda left, right, request: left.intersection(right.complement(request), request),
            empty,
            frozenset({BOOLEAN_PARTITION}),
            witness,
            matches,
            representation=_INTERVAL_REPRESENTATION,
        )


@dataclass(frozen=True, slots=True)
class Arc:
    guard: Guard[int]
    effect: Effect[int]

    def __post_init__(self) -> None:
        if not isinstance(self.guard.predicate, Intervals):
            raise ContractError("This symbolic representation requires interval predicates.")

    @property
    def intervals(self) -> Intervals:
        predicate = self.guard.predicate
        assert isinstance(predicate, Intervals)
        return predicate

    @property
    def target(self) -> int:
        return self.effect.target


@dataclass(frozen=True, slots=True)
class IntervalRelation:
    domain: Type[int]
    initial: int
    finals: frozenset[int]
    rows: tuple[tuple[Arc, ...], ...]
    identity: UUID = field(default_factory=uuid4, compare=False)

    def __post_init__(self) -> None:
        if (
            self.domain != integer_domain(self.domain.context)
            or type(self.rows) is not tuple
            or not self.rows
            or type(self.finals) is not frozenset
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or any(type(q) is not int or not 0 <= q < len(self.rows) for q in self.finals)
        ):
            raise ContractError("Invalid symbolic control graph.")
        for row in self.rows:
            if type(row) is not tuple or any(
                arc.guard.predicate.domain != self.domain
                or type(arc.target) is not int
                or not 0 <= arc.target < len(self.rows)
                for arc in row
            ):
                raise ContractError("Invalid symbolic transition reference or predicate domain.")

    @property
    def schema(self) -> MachineSchema:
        return acceptor_schema(self.domain)

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.observe((DOMAIN, self.identity), states=len(self.rows), transitions=sum(map(len, self.rows)))


def kernels() -> Kernels[MachineBody, tuple[int, ...], bool]:
    registry = acceptance_kernels()

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        relation = snapshot.body.relation
        assert isinstance(relation, IntervalRelation)
        relation.observe(evaluation)
        states = {relation.initial}
        for value in word:
            evaluation.consume(operations=1)
            value = integer(value)
            following: set[int] = set()
            for state in states:
                for arc in relation.rows[state]:
                    for lo, hi in arc.intervals.ranges:
                        evaluation.consume(operations=1)
                        if lo <= value < hi:
                            following.add(arc.target)
                            break
            states = following
        return bool(states & relation.finals)

    registry.register(
        Kernel(
            DefinitionKey("nn_demo", "interval-accepts"),
            lambda snapshot: isinstance(snapshot.body.relation, IntervalRelation),
            run,
            capabilities=(INTERVAL_LABELS,),
        )
    )
    return registry


def execution(*, planner: Planner | None = None, checkers: Checkers | None = None) -> Execution[tuple[int, ...], bool]:
    """Use the standard acceptance surface with this package's interval implementation."""
    runtime = acceptance(planner=planner, checkers=Checkers() if checkers is None else checkers)
    if planner is None:
        install(runtime.planner, runtime.checkers, trusted=checkers is None)
    runtime.register(
        DefinitionKey("nn_demo", "symbolic-acceptance"),
        MachineIR,
        kernels(),
        supports=lambda source: source.schema == acceptor_schema(integer_domain(source.context)),
        priority=30,
    )
    return runtime


@dataclass(frozen=True, slots=True)
class IntervalLabels:
    relation: IntervalRelation

    def graph(self, evaluation: Evaluation) -> LabelGraph[Intervals]:
        relation = self.relation
        relation.observe(evaluation)
        algebra = Intervals.algebra(relation.domain, evaluation)
        rows = tuple(tuple((arc.intervals, arc.target) for arc in row) for row in relation.rows)
        return LabelGraph(algebra, relation.initial, rows, tuple(() for _ in rows))


def interval_labels(relation: IntervalRelation) -> LabelSource[Intervals]:
    return IntervalLabels(relation)


INTERVAL_LABELS = Capability[object, LabelSource[Intervals]](
    DefinitionKey("nn_demo", "interval-labels"), lambda snapshot: product_labels(snapshot, INTERVAL_SOURCE)
).combine(capability(interval_labels))


def _topology(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> GraphFacts:
    assert isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, IntervalRelation)
    relation = snapshot.body.relation
    # This representation has one complete config per control, with Boolean finals.
    graph = transition_graph(IntervalLabels(relation).graph(evaluation), relation.finals, evaluation)
    return analyze_graph(graph, evaluation)


TOPOLOGY = Analysis(DefinitionKey("nn_demo", "interval-topology"), STAGE, _topology)


def checkers(*, trusted: bool = False, registry: Checkers | None = None) -> Checkers:
    from naughtynodes.machine.predicate_product import install_product_checkers

    registry = registry if registry is not None else Checkers()
    install_label_checkers(registry, INTERVAL_LABELS, trusted=trusted)
    install_product_checkers(registry, trusted=trusted)
    definition = DefinitionKey("nn_demo", "finite-int64-alphabet")
    if not registry.contains(definition):
        registry.register(
            Checker(
                definition,
                FiniteAlphabet,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
                supports=lambda s: isinstance(s.body, MachineBody) and s.body.schema.input == integer_domain(s.context),
            ),
            trusted=trusted,
        )
    install_graph_checkers(
        registry,
        TOPOLOGY,
        supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, IntervalRelation),
        trusted=trusted,
        priority=10,
    )
    return registry


@dataclass(frozen=True, slots=True)
class State:
    owner: UUID
    index: int


class SymbolicBuilder:
    def __init__(self, context: Context, *, runtime: Execution[tuple[int, ...], bool] | None = None) -> None:
        self.domain = integer_domain(context)
        self._runtime = _default_execution() if runtime is None else runtime
        self._owner = uuid4()
        self._rows: list[list[Arc]] = []
        self._initial: int | None = None
        self._finals: set[int] = set()
        self._open = True

    def _require_open(self) -> None:
        if not self._open:
            raise ConstructionError("The symbolic builder is closed.")

    def _state(self, state: State) -> int:
        self._require_open()
        if state.owner != self._owner or type(state.index) is not int or not 0 <= state.index < len(self._rows):
            raise ConstructionError("State belongs to another builder.")
        return state.index

    def __enter__(self) -> Self:
        self._require_open()
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self._open = False

    def state(self) -> State:
        self._require_open()
        state = State(self._owner, len(self._rows))
        self._rows.append([])
        return state

    def guard(self, lo: int, hi: int) -> Intervals:
        self._require_open()
        return Intervals(self.domain, ((lo, hi),))

    def set_initial(self, state: State) -> None:
        self._initial = self._state(state)

    def set_final(self, state: State) -> None:
        self._finals.add(self._state(state))

    def transition(self, *, source: State, input: Intervals, target: State) -> None:
        origin, destination = self._state(source), self._state(target)
        if input.domain != self.domain:
            raise ContractError("Guard belongs to a different input domain.")
        self._rows[origin].append(Arc(Guard(input), Effect(destination)))

    def finish(self) -> ExistentialAcceptor[int]:
        self._require_open()
        if self._initial is None:
            raise ConstructionError("An initial state is required.")
        relation = IntervalRelation(self.domain, self._initial, frozenset(self._finals), tuple(map(tuple, self._rows)))
        result = ExistentialAcceptor(
            IntegerInputs(self.domain), MachineIR.from_relation(relation), runtime=self._runtime
        )
        self._open = False
        return result


def interval_enumeration(snapshot: Snapshot[object]) -> BooleanEnumeration[Intervals] | None:
    from naughtynodes.machine.predicate_product import product_enumeration

    product: BooleanEnumeration[Intervals] | None = product_enumeration(snapshot, INTERVAL_SOURCE)
    if product is not None:
        return product
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, IntervalRelation):
        return None
    relation = snapshot.body.relation

    def read(evaluation: Evaluation) -> tuple[LabelGraph[Intervals], frozenset[int]]:
        return IntervalLabels(relation).graph(evaluation), relation.finals

    return BooleanEnumeration(read)


def interval_builder(snapshot: Snapshot[object]) -> BooleanBuilder[Intervals] | None:
    from naughtynodes.machine.predicate_product import product_builder

    product: BooleanBuilder[Intervals] | None = product_builder(snapshot, INTERVAL_SOURCE)
    if product is not None:
        return product
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, IntervalRelation):
        return None
    relation = snapshot.body.relation

    def publish(graph: LabelGraph[Intervals], finals: frozenset[int], evaluation: Evaluation) -> Snapshot[MachineBody]:
        validate_graph(graph, finals, evaluation)
        if graph.algebra.domain != relation.domain or graph.algebra.representation is not _INTERVAL_REPRESENTATION:
            raise ContractError("Interval graph construction changed its input domain or predicate representation.")
        for epsilon in graph.epsilon:
            evaluation.consume(operations=1)
            if epsilon:
                raise PreconditionError("Interval storage requires epsilon-free graphs.")
        with SymbolicBuilder(relation.domain.context) as builder:
            states = [builder.state() for _ in graph.rows]
            builder.set_initial(states[graph.initial])
            for q in finals:
                builder.set_final(states[q])
            for q, row in enumerate(graph.rows):
                for guard, target in row:
                    evaluation.consume(operations=1)
                    builder.transition(source=states[q], input=guard, target=states[target])
            return evaluation.snapshot(builder.finish().ir)

    return BooleanBuilder(
        publish,
        accepts=lambda algebra, _e: (
            algebra.domain == relation.domain and algebra.representation is _INTERVAL_REPRESENTATION
        ),
    )


def interval_source(snapshot: Snapshot[object]) -> BooleanSource[Intervals] | None:
    from naughtynodes.machine.predicate_product import product_source

    product: BooleanSource[Intervals] | None = product_source(snapshot, INTERVAL_SOURCE)
    if product is not None:
        return product
    enumeration = interval_enumeration(snapshot)
    if enumeration is None:
        return None

    def witness(guard: Intervals, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1)
        return guard.ranges[0][0]

    return enumerated_source(enumeration, witness=witness)


INTERVAL_SOURCE = Capability(DefinitionKey("nn_demo", "interval-boolean-source"), interval_source)
INTERVAL_ENUMERATION = Capability(DefinitionKey("nn_demo", "interval-boolean-enumeration"), interval_enumeration)
INTERVAL_BUILDER = Capability(DefinitionKey("nn_demo", "interval-boolean-builder"), interval_builder)


def determinization_kernels() -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    registry = Kernels[MachineBody, None, Snapshot[MachineBody]](DETERMINIZE.definition, STAGE)
    install_determinizer(registry, INTERVAL_ENUMERATION, INTERVAL_BUILDER)
    return registry


def minimization_kernels() -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    registry = Kernels[MachineBody, None, Snapshot[MachineBody]](MINIMIZE.definition, STAGE)
    install_minimizer(registry, INTERVAL_ENUMERATION, INTERVAL_BUILDER)
    return registry


def equivalence_kernels() -> Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]]:
    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(registry, INTERVAL_SOURCE, enumeration=INTERVAL_ENUMERATION)
    return registry


def product_kernels() -> Kernels[MachineBody, Snapshot[MachineBody], MachineBody]:
    registry = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(registry, INTERVAL_SOURCE, builder=INTERVAL_BUILDER)
    return registry


def install(planner: Planner, registry: Checkers, *, trusted: bool = False) -> None:
    """Install stage-local algorithms; property authority remains an explicit host decision."""
    checkers(registry=registry, trusted=trusted)
    planner.kernels.register(determinization_kernels())
    planner.kernels.register(minimization_kernels())
    planner.kernels.register(product_kernels())
    planner.kernels.register(equivalence_kernels())


@cache
def _default_execution() -> Execution[tuple[int, ...], bool]:
    return execution()
