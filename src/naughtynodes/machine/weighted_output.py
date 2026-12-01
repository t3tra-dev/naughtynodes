"""Natural-weight transducers: finite epsilon closure, output concatenation and path sum."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Protocol, Self, cast
from uuid import UUID, uuid4

from naughtynodes._native import AcceptorDraft, StateHandle
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid, Word, symbols_of
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.algebra.semiring import NATURAL, SEMIRING
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import close_all, closing
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContextMismatch,
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
)
from naughtynodes.foundation.evaluation import Call, OperationContract, OptimizationContract, Ref
from naughtynodes.foundation.ir import SnapshotOrigins
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.machine.output_analysis import OutputSource, support_graph
from naughtynodes.machine.output_analysis import install as install_output_analysis
from naughtynodes.machine.paths import EpsilonAcyclic, PathArc, PathGraph
from naughtynodes.machine.paths import eliminate_epsilon as eliminate_paths
from naughtynodes.machine.paths import epsilon_order as path_epsilon_order
from naughtynodes.machine.repr import (
    CONFIGURATION,
    STAGE,
    TERMINALS,
    TRANSITIONS,
    MachineBody,
    MachineIR,
    validate_snapshot,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Functional,
    Passes,
    Premise,
    Transformation,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.weights import (
    WEIGHTED_RESULT,
    WEIGHTED_WORDS,
    WeightedOutputs,
    weighted_composition_schema,
    weighted_output_schema,
)
from naughtynodes.semantics.words import INDEX_WORD_INPUT, Emission
from naughtynodes.transition import MachineSchema
from naughtynodes.word_analysis import OutputGraph


@dataclass(frozen=True, slots=True)
class WeightedEdge:
    input: int | None
    target: int
    emission: Emission[object]
    weight: int


@dataclass(frozen=True, slots=True)
class TerminalOutput:
    emission: Emission[object]
    weight: int


@dataclass(frozen=True, slots=True)
class WeightedOutputRelation:
    domain: Type[object]
    output_domain: Type[object]
    initial: int
    rows: tuple[tuple[WeightedEdge, ...], ...]
    finals: tuple[tuple[TerminalOutput, ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)
    byte_count: int = field(init=False, compare=False)
    epsilon_free: bool = field(init=False)

    @property
    def schema(self) -> MachineSchema:
        return weighted_output_schema(self.domain, self.output_domain)

    def __post_init__(self) -> None:
        require_immutable((self.rows, self.finals))
        size = self.domain.context.domain_size(self.domain)
        if (
            self.output_domain.context is not self.domain.context
            or size is None
            or self.domain.context.domain_size(self.output_domain) is None
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or len(self.finals) != len(self.rows)
        ):
            raise ContractError("Weighted output requires matching finite domains and valid control references.")
        byte_count = 64 + 16 * len(self.rows)
        for row, finals in zip(self.rows, self.finals, strict=True):
            for item in (*row, *finals):
                if item.emission.word.domain != self.output_domain or type(item.weight) is not int or item.weight < 0:
                    raise ContractError("Weighted emissions require the declared monoid and natural weights.")
                byte_count += 40 + 4 * len(item.emission.word.indices) + (item.weight.bit_length() + 7) // 8
            for arc in row:
                if (
                    (arc.input is not None and (type(arc.input) is not int or not 0 <= arc.input < size))
                    or type(arc.target) is not int
                    or not 0 <= arc.target < len(self.rows)
                ):
                    raise ContractError("Weighted output requires valid input and control references.")
        object.__setattr__(self, "byte_count", byte_count)
        object.__setattr__(self, "epsilon_free", all(arc.input is not None for row in self.rows for arc in row))

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.observe(
            self.identity, states=len(self.rows), transitions=sum(map(len, self.rows)), bytes=self.byte_count
        )

    def reference(self, word: tuple[int, ...], evaluation: Evaluation) -> WeightedOutputs:
        """Enumerate paths independently of the native aggregated frontier algorithm."""
        NATURAL.require(SEMIRING)
        self.observe(evaluation)
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < size:
                message = "Weighted output input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        if epsilon_order(self, evaluation) is None:
            raise PreconditionError("Weighted output epsilon closure requires an acyclic epsilon subgraph.")

        def closure(paths: list[tuple[int, Word[object], int]]) -> list[tuple[int, Word[object], int]]:
            evaluation.consume(bytes=24 * len(paths))
            result = paths.copy()
            cursor = 0
            while cursor < len(result):
                state, output, weight = result[cursor]
                cursor += 1
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.input is None and arc.weight:
                        evaluation.consume(states=1, transitions=1, bytes=24)
                        word = Word(self.output_domain, _concat(output.indices, arc.emission.word.indices, evaluation))
                        result.append((arc.target, word, NATURAL.multiply(weight, arc.weight, evaluation)))
            return result

        paths = closure([(self.initial, Word(self.output_domain, ()), 1)])
        for label in word:
            following: list[tuple[int, Word[object], int]] = []
            for state, output, weight in paths:
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.input == label and arc.weight:
                        evaluation.consume(
                            operations=1 + len(output.indices) + len(arc.emission.word.indices),
                            states=1,
                            transitions=1,
                            bytes=4 * (len(output.indices) + len(arc.emission.word.indices)),
                        )
                        following.append(
                            (arc.target, output + arc.emission.word, NATURAL.multiply(weight, arc.weight, evaluation))
                        )
            paths = closure(following)
        result: dict[tuple[int, ...], int] = {}
        for state, output, weight in paths:
            for final in self.finals[state]:
                evaluation.consume(operations=1)
                if final.weight:
                    value = output + final.emission.word
                    evaluation.consume(operations=len(value.indices), bytes=4 * len(value.indices))
                    _sum(result, value.indices, _multiply(weight, final.weight, evaluation), evaluation)
        return WeightedOutputs(self.output_domain, tuple(sorted(result.items())))


class WeightedOutputBuilder[I: Hashable, O: Hashable, R]:
    def __init__(self, inputs: FiniteSymbols[I], outputs: FiniteSymbols[O], finish: Callable[[MachineIR], R]) -> None:
        weighted_output_schema(inputs.type, outputs.type)
        self.input_domain, self.output_domain = inputs, outputs
        self._monoid = FreeMonoid(outputs)
        self._draft = AcceptorDraft(inputs.context.native, inputs.type.identity)
        self._finish = finish
        self._states: list[StateHandle] = []
        self._rows: list[list[WeightedEdge]] = []
        self._finals: list[tuple[TerminalOutput, ...]] = []
        self._initial: int | None = None
        self._open = True

    def _check(self, state: StateHandle | None = None) -> None:
        if not self._open:
            raise ConstructionError("The weighted output builder is closed.")
        if state is not None and (state.index >= len(self._states) or self._states[state.index].owner != state.owner):
            raise ConstructionError("State belongs to another builder.")

    def __enter__(self) -> Self:
        self._check()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._open = False
        self._draft.close()

    def state(self) -> StateHandle:
        self._check()
        state = self._draft.state()
        self._states.append(state)
        self._rows.append([])
        self._finals.append(())
        return state

    def symbol(self, symbol: I) -> FinitePredicate[I]:
        self._check()
        return FinitePredicate(self.input_domain.type, frozenset((self.input_domain.index(symbol),)))

    def word(self, symbols: Iterable[O]) -> Word[O]:
        self._check()
        return self._monoid.word(symbols)

    def set_initial(self, state: StateHandle) -> None:
        self._check(state)
        self._initial = state.index

    def set_final(self, state: StateHandle, *, output: Word[O] | None = None, weight: int = 1) -> None:
        self._check(state)
        value = self._monoid.empty() if output is None else output
        self._validate(value, weight)
        self._finals[state.index] = (TerminalOutput(cast(Emission[object], Emission(value)), weight),)

    def add_final(self, state: StateHandle, *, output: Word[O] | None = None, weight: int = 1) -> None:
        """Add an accepting terminal alternative; equal words contribute additively."""
        self._check(state)
        value = self._monoid.empty() if output is None else output
        self._validate(value, weight)
        self._finals[state.index] += (TerminalOutput(cast(Emission[object], Emission(value)), weight),)

    def _validate(self, output: Word[O], weight: int) -> None:
        if output.domain != self.output_domain.type or type(weight) is not int or weight < 0:
            raise ContractError("Weighted emission must use the declared monoid and a natural weight.")

    def transition(
        self,
        *,
        source: StateHandle,
        input: FinitePredicate[I] | None,
        target: StateHandle,
        output: Word[O],
        weight: int = 1,
    ) -> None:
        self._check(source)
        self._check(target)
        if input is not None and (
            not isinstance(cast(object, input), FinitePredicate) or input.domain != self.input_domain.type
        ):
            raise ContractError("Weighted output needs a finite input guard or epsilon.")
        self._validate(output, weight)
        for label in (None,) if input is None else sorted(input.indices):
            self._rows[source.index].append(
                WeightedEdge(label, target.index, cast(Emission[object], Emission(output)), weight)
            )

    def finish(self) -> R:
        self._check()
        if self._initial is None:
            raise ConstructionError("An initial configuration is required.")
        relation = WeightedOutputRelation(
            self.input_domain.type,
            self.output_domain.type,
            self._initial,
            tuple(map(tuple, self._rows)),
            tuple(self._finals),
        )
        self._open = False
        self._draft.close()
        return self._finish(MachineIR.from_relation(relation))


COALESCE = OptimizationContract(
    DefinitionKey("naughtynodes.weighted-output", "coalesce"),
    (STAGE,),
    STAGE,
    preserves=frozenset({Functional.definition}),
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(WEIGHTED_WORDS),
    materializes=True,
)


def _coalesce(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
    relation = materialize(snapshot, evaluation)
    NATURAL.require(SEMIRING)
    rows: list[tuple[WeightedEdge, ...]] = []
    for row in relation.rows:
        grouped = NATURAL.coalesce((((arc.input, arc.target, arc.emission), arc.weight) for arc in row), evaluation)
        rows.append(
            tuple(
                WeightedEdge(label, target, emission, weight)
                for (label, target, emission), weight in grouped.items()
                if weight
            )
        )
    finals: list[tuple[TerminalOutput, ...]] = []
    for alternatives in relation.finals:
        grouped_finals: dict[tuple[int, ...], int] = {}
        for terminal in alternatives:
            _sum(grouped_finals, terminal.emission.word.indices, terminal.weight, evaluation)
        finals.append(
            tuple(
                TerminalOutput(Emission(Word(relation.output_domain, word)), weight)
                for word, weight in sorted(grouped_finals.items())
            )
        )
    return evaluation.snapshot(
        MachineIR.from_relation(
            WeightedOutputRelation(
                relation.domain, relation.output_domain, relation.initial, tuple(rows), tuple(finals)
            )
        )
    )


def coalesce(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    if source.observation is None or source.observation.meaning != WEIGHTED_WORDS:
        raise ContractError("Weighted output coalescing requires the weighted-word observation.")
    passes = Passes[MachineBody]()
    schema = weighted_output_schema(source.schema.input, symbols_of(source.schema.output))
    passes.register(Transformation(COALESCE, _coalesce), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            COALESCE.definition,
            lambda value: validate_snapshot(value, source.context, schema),
            checkers=checkers,
        ),
        schema,
    )


COMPOSE = DefinitionKey("naughtynodes.weighted-output", "compose")
_composition_origins = SnapshotOrigins()


def _multiply(left: int, right: int, evaluation: Evaluation) -> int:
    return NATURAL.multiply(left, right, evaluation)


def _sum[K: Hashable](target: dict[K, int], key: K, weight: int, evaluation: Evaluation) -> None:
    if not weight:
        return
    previous = target.get(key, 0)
    evaluation.consume(
        operations=1,
        bytes=32 if key not in target else 0,
        states=int(key not in target),
    )
    target[key] = NATURAL.add(previous, weight, evaluation)


def _concat(left: tuple[int, ...], right: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...]:
    evaluation.consume(operations=len(left) + len(right), bytes=4 * (len(left) + len(right)))
    return left + right


class WeightedTraversal(Protocol):
    """Request-local config handles and caches; close releases them on every exit path."""

    @property
    def initial(self) -> int: ...

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]: ...

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]: ...

    def close(self) -> None: ...


class WeightedConfigSource(Protocol):
    """Immutable owner of a request-local traversal; open charges its resident resources.

    The traversal and provider retain their storage for the entire query. This
    interface does not by itself promise that exhaustive exploration terminates.
    A failed open must release resources it has not transferred to a traversal.
    """

    @property
    def schema(self) -> MachineSchema: ...

    @property
    def domain(self) -> Type[object]: ...

    @property
    def output_domain(self) -> Type[object]: ...

    def open(self, evaluation: Evaluation) -> WeightedTraversal: ...


def open_configs(source: WeightedConfigSource, evaluation: Evaluation) -> WeightedTraversal:
    """Keep the immutable owner and validate extension results at the common boundary."""
    require_immutable(source, evaluation)
    if source.schema != weighted_output_schema(source.domain, source.output_domain, config=source.schema.config):
        raise ContractError("Weighted provider has inconsistent domains or path aggregation semantics.")
    evaluation.consume(operations=1, bytes=32)
    traversal = source.open(evaluation)
    try:
        initial = traversal.initial
        if type(initial) is not int or initial < 0:
            raise ContractError("Weighted config handles must be nonnegative integers.")
        return _CheckedTraversal(source, traversal, initial, evaluation)
    except BaseException as error:
        close_all((traversal,), evaluation, failure=error)
        raise


class _CheckedTraversal:
    def __init__(
        self, owner: WeightedConfigSource, traversal: WeightedTraversal, initial: int, evaluation: Evaluation
    ) -> None:
        self.owner, self.initial, self.evaluation = owner, initial, evaluation
        self._traversal: WeightedTraversal | None = traversal

    def close(self) -> None:
        traversal, self._traversal = self._traversal, None
        close_all((traversal,), self.evaluation)

    def _open(self) -> WeightedTraversal:
        if self._traversal is None:
            raise ContractError("Weighted traversal is closed.")
        return self._traversal

    def _output(self, item: WeightedEdge | TerminalOutput, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        if item.emission.word.domain != self.owner.output_domain or type(item.weight) is not int or item.weight < 0:
            raise ContractError("Weighted config result has an invalid output domain or natural weight.")

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
        try:
            arcs = self._open().successors(config, label, evaluation)
            if type(arcs) is not tuple:
                raise ContractError("Weighted successors must be immutable.")
            for arc in arcs:
                self._output(arc, evaluation)
                if type(arc.target) is not int or arc.target < 0 or type(arc.input) is not int or arc.input != label:
                    raise ContractError("Weighted successors must match the requested event and valid config handles.")
            return arcs
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]:
        try:
            finals = self._open().terminal(config, evaluation)
            if type(finals) is not tuple:
                raise ContractError("Weighted terminals must be immutable.")
            for final in finals:
                self._output(final, evaluation)
            return finals
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise


@dataclass(frozen=True, slots=True)
class TableConfigs:
    relation: WeightedOutputRelation

    @property
    def schema(self) -> MachineSchema:
        return self.relation.schema

    @property
    def domain(self) -> Type[object]:
        return self.relation.domain

    @property
    def output_domain(self) -> Type[object]:
        return self.relation.output_domain

    def open(self, evaluation: Evaluation) -> WeightedTraversal:
        relation = eliminate_relation(self.relation, evaluation)
        relation.observe(evaluation)
        return _TableTraversal(relation)


class _TableTraversal:
    def __init__(self, relation: WeightedOutputRelation) -> None:
        self.relation = relation
        self.initial = relation.initial
        self.labels: dict[int, dict[int, tuple[WeightedEdge, ...]]] = {}

    def close(self) -> None:
        self.labels.clear()

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
        if type(config) is not int or not 0 <= config < len(self.relation.rows):
            raise ContractError("Unknown weighted configuration handle.")
        if config not in self.labels:
            row: dict[int, list[WeightedEdge]] = {}
            evaluation.consume(bytes=32)
            for arc in self.relation.rows[config]:
                evaluation.consume(operations=1, bytes=16)
                assert arc.input is not None
                if arc.weight:
                    row.setdefault(arc.input, []).append(arc)
            self.labels[config] = {label: tuple(arcs) for label, arcs in row.items()}
        return self.labels[config].get(label, ())

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]:
        evaluation.consume(operations=1)
        if type(config) is not int or not 0 <= config < len(self.relation.rows):
            raise ContractError("Unknown weighted configuration handle.")
        return self.relation.finals[config]


@dataclass(frozen=True, slots=True)
class WeightedComposition:
    """Shared immutable definitions; each runtime occurrence owns a separate traversal."""

    factors: tuple[WeightedConfigSource, ...]
    enumeration: tuple[WeightedConfigSource, ...] | None = None
    domain: Type[object] = field(init=False)
    output_domain: Type[object] = field(init=False)
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)
    schema: MachineSchema = field(init=False)

    def __post_init__(self) -> None:
        if type(self.factors) is not tuple or not self.factors:
            raise ContractError("Weighted composition requires immutable factors.")
        for factor in self.factors:
            if factor.schema != weighted_output_schema(
                factor.domain, factor.output_domain, config=factor.schema.config
            ):
                raise ContractError("Weighted factor domains do not match its schema.")
        if any(a.output_domain != b.domain for a, b in zip(self.factors, self.factors[1:])):
            raise ContractError("Weighted traversal composition requires matching intermediate domains.")
        object.__setattr__(self, "domain", self.factors[0].domain)
        object.__setattr__(self, "output_domain", self.factors[-1].output_domain)
        object.__setattr__(self, "schema", weighted_composition_schema(tuple(f.schema for f in self.factors)))
        if self.enumeration is not None and (
            type(self.enumeration) is not tuple
            or len(self.enumeration) != len(self.factors)
            or any(a.schema != b.schema for a, b in zip(self.factors, self.enumeration, strict=True))
        ):
            raise ContractError("Enumeration providers must preserve each factor's schema and config contract.")

    def open(self, evaluation: Evaluation) -> WeightedTraversal:
        return _Traversal(self, evaluation)

    def observe(self, evaluation: Evaluation) -> None:
        pending: list[tuple[WeightedConfigSource, bool]] = [(self, False)]
        while pending:
            source, complete = pending.pop()
            if isinstance(source, WeightedComposition):
                if evaluation.has_observed(source.identity):
                    continue
                evaluation.consume(operations=1)
                if complete:
                    evaluation.observe(source.identity, bytes=64 + 8 * len(source.factors))
                else:
                    evaluation.consume(bytes=16 * (1 + len(source.factors)))
                    pending.append((source, True))
                    pending.extend((factor, False) for factor in reversed(source.factors))
            elif isinstance(source, TableConfigs):
                source.relation.observe(evaluation)

    def reference(self, word: tuple[int, ...], evaluation: Evaluation) -> WeightedOutputs:
        # Independent reference: apply whole-word distributions sequentially.
        distribution = {word: 1}
        for factor in factor_occurrences(self, evaluation):
            if not isinstance(factor, TableConfigs):
                raise MissingImplementation("No independent reference for this weighted provider.")
            following: dict[tuple[int, ...], int] = {}
            for intermediate, first_weight in distribution.items():
                for output, second_weight in factor.relation.reference(intermediate, evaluation).entries:
                    _sum(following, output, _multiply(first_weight, second_weight, evaluation), evaluation)
            distribution = following
            if not distribution:
                break
        return WeightedOutputs(self.output_domain, tuple(sorted(distribution.items())))


def factor_occurrences(source: WeightedConfigSource, evaluation: Evaluation) -> Iterator[WeightedConfigSource]:
    """Expand only at an occurrence-based consumer, under that request's budget."""
    evaluation.consume(bytes=8)
    pending = [source]
    while pending:
        evaluation.consume(operations=1)
        current = pending.pop()
        if isinstance(current, WeightedComposition):
            evaluation.consume(bytes=8 * len(current.factors))
            pending.extend(reversed(current.factors))
        else:
            evaluation.consume(bytes=8)
            yield current


def table_multiplicities(
    source: WeightedConfigSource, evaluation: Evaluation
) -> tuple[tuple[WeightedOutputRelation, int], ...] | None:
    """Count shared finite definitions without expanding their runtime occurrences."""
    evaluation.consume(bytes=32)
    pending = [(source, False)]
    order: list[WeightedConfigSource] = []
    seen: set[int] = set()
    while pending:
        current, complete = pending.pop()
        if id(current) in seen:
            continue
        evaluation.consume(operations=1)
        if not isinstance(current, (WeightedComposition, TableConfigs)):
            return None
        if not complete and isinstance(current, WeightedComposition):
            evaluation.consume(bytes=16 * (1 + len(current.factors)))
            pending.append((current, True))
            pending.extend((child, False) for child in reversed(current.factors))
        else:
            evaluation.consume(bytes=24)
            seen.add(id(current))
            order.append(current)
    counts = {id(source): 1}
    tables: dict[UUID, tuple[WeightedOutputRelation, int]] = {}
    for current in reversed(order):
        count = counts[id(current)]
        if isinstance(current, WeightedComposition):
            for child in current.factors:
                evaluation.consume(bytes=24)
                counts[id(child)] = NATURAL.add(counts.get(id(child), 0), count, evaluation)
        else:
            assert isinstance(current, TableConfigs)
            table = current.relation
            previous = tables.get(table.identity)
            evaluation.consume(bytes=32)
            tables[table.identity] = table, NATURAL.add(0 if previous is None else previous[1], count, evaluation)
    evaluation.consume(bytes=8 * len(tables))
    return tuple(tables.values())


class _Traversal:
    def __init__(self, source: WeightedComposition, evaluation: Evaluation) -> None:
        factors = tuple(factor_occurrences(source, evaluation))
        self.factors = factors
        evaluation.consume(bytes=8 * len(factors))
        self.traversals: list[WeightedTraversal] = []
        self.evaluation = evaluation
        self._closed = False
        self.configs: list[tuple[int, ...]] = []
        self.indices: dict[tuple[int, ...], int] = {}
        self.rows: dict[tuple[int, int], tuple[WeightedEdge, ...]] = {}
        self.finals: dict[int, tuple[TerminalOutput, ...]] = {}
        try:
            for factor in factors:
                self.traversals.append(open_configs(factor, evaluation))
            self.initial = self._intern(tuple(factor.initial for factor in self.traversals), evaluation)
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        traversals, self.traversals = self.traversals, []
        self.configs.clear()
        self.indices.clear()
        self.rows.clear()
        self.finals.clear()
        close_all(reversed(traversals), self.evaluation)

    def _intern(self, config: tuple[int, ...], evaluation: Evaluation) -> int:
        evaluation.consume(operations=1 + len(config))
        index = self.indices.get(config)
        if index is None:
            evaluation.consume(states=1, bytes=64 + 8 * len(config))
            index = len(self.configs)
            self.indices[config] = index
            self.configs.append(config)
        return index

    def _feed(
        self, factor: int, start: int, word: tuple[int, ...], evaluation: Evaluation
    ) -> dict[tuple[int, tuple[int, ...]], int]:
        current = {(start, ()): 1}
        for label in word:
            following: dict[tuple[int, tuple[int, ...]], int] = {}
            for (state, prefix), weight in current.items():
                evaluation.consume(operations=1)
                for arc in self.traversals[factor].successors(state, label, evaluation):
                    evaluation.consume(transitions=1)
                    output = _concat(prefix, arc.emission.word.indices, evaluation)
                    _sum(following, (arc.target, output), _multiply(weight, arc.weight, evaluation), evaluation)
            current = following
        return current

    def _advance(
        self, config: int, word: tuple[int, ...], final: bool, evaluation: Evaluation
    ) -> dict[tuple[tuple[int, ...], tuple[int, ...]], int]:
        if type(config) is not int or not 0 <= config < len(self.configs):
            raise ContractError("Unknown weighted configuration handle.")
        current: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {((), word): 1}
        for index, traversal in enumerate(self.traversals):
            following: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
            for (prefix, intermediate), contribution in current.items():
                evaluation.consume(operations=1)
                for (state, output), weight in self._feed(
                    index, self.configs[config][index], intermediate, evaluation
                ).items():
                    evaluation.consume(bytes=8 * (len(prefix) + 1))
                    states = (*prefix, state)
                    weight = _multiply(contribution, weight, evaluation)
                    if final:
                        for terminal in traversal.terminal(state, evaluation):
                            value = _concat(output, terminal.emission.word.indices, evaluation)
                            _sum(following, (states, value), _multiply(weight, terminal.weight, evaluation), evaluation)
                    else:
                        _sum(following, (states, output), weight, evaluation)
            current = following
        return current

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
        width = self.factors[0].domain.context.domain_size(self.factors[0].domain)
        if type(label) is not int or width is None or not 0 <= label < width:
            raise ContractError("Weighted output input is outside the event domain.")
        evaluation.consume(operations=1)
        key = config, label
        if key not in self.rows:
            arcs: list[WeightedEdge] = []
            for (states, output), weight in self._advance(config, (label,), False, evaluation).items():
                target = self._intern(states, evaluation)
                evaluation.consume(bytes=40 + 4 * len(output))
                arcs.append(WeightedEdge(label, target, Emission(Word(self.factors[-1].output_domain, output)), weight))
            self.rows[key] = tuple(arcs)
        return self.rows[key]

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]:
        evaluation.consume(operations=1)
        if config not in self.finals:
            totals: dict[tuple[int, ...], int] = {}
            for (_, output), weight in self._advance(config, (), True, evaluation).items():
                _sum(totals, output, weight, evaluation)
            evaluation.consume(operations=len(totals), bytes=32 * len(totals))
            self.finals[config] = tuple(
                TerminalOutput(Emission(Word(self.factors[-1].output_domain, output)), weight)
                for output, weight in sorted(totals.items())
            )
        return self.finals[config]


def _config_source(snapshot: Snapshot[object]) -> WeightedConfigSource | None:
    if isinstance(snapshot.body, MachineBody):
        relation = snapshot.body.relation
        if isinstance(relation, WeightedOutputRelation):
            return TableConfigs(relation)
        if isinstance(relation, WeightedComposition):
            return relation
    return None


WEIGHTED_CONFIGS = Capability(DefinitionKey("naughtynodes.weighted-output", "config-traversal"), _config_source)


# A separate provider obligation: exhaustively enumerating reachable configs is finite.
def _enumeration(snapshot: Snapshot[object]) -> WeightedConfigSource | None:
    source = _config_source(snapshot)
    if isinstance(source, WeightedComposition):
        if source.enumeration is None:
            return None
        if len(source.factors) == len(source.enumeration) and all(
            a is b for a, b in zip(source.factors, source.enumeration, strict=True)
        ):
            return source
        return WeightedComposition(source.enumeration, source.enumeration)
    return source


WEIGHTED_ENUMERATION = Capability(DefinitionKey("naughtynodes.weighted-output", "finite-enumeration"), _enumeration)


def materialize(
    snapshot: Snapshot[MachineBody],
    evaluation: Evaluation,
    *,
    capability: Capability[object, WeightedConfigSource] = WEIGHTED_ENUMERATION,
) -> WeightedOutputRelation:
    """Exhaust the finite traversal only when a table is requested by a consumer."""
    if isinstance(snapshot.body.relation, WeightedOutputRelation):
        relation = eliminate_relation(snapshot.body.relation, evaluation)
        relation.observe(evaluation)
        return relation
    source = capability.require(snapshot)
    if snapshot.body.schema != source.schema:
        raise ContractError("Weighted traversal does not match its snapshot observation.")
    with closing(open_configs(source, evaluation), evaluation) as traversal:
        width = source.domain.context.domain_size(source.domain)
        assert width is not None
        evaluation.consume(states=1, bytes=32)
        pending = [traversal.initial]
        indices = {traversal.initial: 0}
        rows: list[tuple[WeightedEdge, ...]] = []
        finals: list[tuple[TerminalOutput, ...]] = []
        cursor = 0
        while cursor < len(pending):
            config = pending[cursor]
            cursor += 1
            row: list[WeightedEdge] = []
            for label in range(width):
                evaluation.consume(operations=1)
                for arc in traversal.successors(config, label, evaluation):
                    if arc.target not in indices:
                        evaluation.consume(states=1, bytes=16)
                        indices[arc.target] = len(pending)
                        pending.append(arc.target)
                    evaluation.consume(bytes=40)
                    row.append(replace(arc, target=indices[arc.target]))
            rows.append(tuple(row))
            finals.append(traversal.terminal(config, evaluation))
        evaluation.consume(operations=len(rows) + sum(map(len, rows)), bytes=16 * len(rows))
        return WeightedOutputRelation(source.domain, source.output_domain, 0, tuple(rows), tuple(finals))


def execution_kernels(
    capability: Capability[object, WeightedConfigSource] = WEIGHTED_CONFIGS,
) -> Kernels[MachineBody, tuple[int, ...], WeightedOutputs]:
    registry = Kernels[MachineBody, tuple[int, ...], WeightedOutputs](
        DefinitionKey("naughtynodes.weighted-output", "transduce-configs"),
        STAGE,
        result=WEIGHTED_RESULT,
        inputs=INDEX_WORD_INPUT,
    )

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> WeightedOutputs:
        source = capability.require(snapshot)
        if snapshot.body.schema != source.schema:
            raise ContractError("Weighted traversal does not match its snapshot observation.")
        width = source.domain.context.domain_size(source.domain)
        assert width is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < width:
                message = "Weighted output input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        with closing(open_configs(source, evaluation), evaluation) as traversal:
            current: dict[tuple[int, tuple[int, ...]], int] = {(traversal.initial, ()): 1}
            for label in word:
                following: dict[tuple[int, tuple[int, ...]], int] = {}
                for (config, output), weight in current.items():
                    for arc in traversal.successors(config, label, evaluation):
                        key = arc.target, _concat(output, arc.emission.word.indices, evaluation)
                        _sum(following, key, _multiply(weight, arc.weight, evaluation), evaluation)
                current = following
            totals: dict[tuple[int, ...], int] = {}
            for (config, output), weight in current.items():
                for terminal in traversal.terminal(config, evaluation):
                    key = _concat(output, terminal.emission.word.indices, evaluation)
                    _sum(totals, key, _multiply(weight, terminal.weight, evaluation), evaluation)
            return WeightedOutputs(source.output_domain, tuple(sorted(totals.items())))

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.weighted-output", "on-demand-composition"),
            lambda _: True,
            run,
            capabilities=(capability,),
        )
    )
    return registry


def composition_kernels(
    capability: Capability[object, WeightedConfigSource] = WEIGHTED_CONFIGS,
    enumeration: Capability[object, WeightedConfigSource] = WEIGHTED_ENUMERATION,
) -> Kernels[MachineBody, Snapshot[MachineBody], Snapshot[MachineBody]]:
    registry = Kernels[MachineBody, Snapshot[MachineBody], Snapshot[MachineBody]](COMPOSE, STAGE)

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        a, b = capability.require(left), capability.require(right)
        if a.schema != left.body.schema or b.schema != right.body.schema:
            raise ContractError("Weighted composition provider changed its source schema.")
        if a.output_domain != b.domain:
            raise ContractError("Weighted composition requires matching intermediate domains.")
        evaluation.consume(operations=2, bytes=128)
        factors = (a, b)
        sources = (left, right)
        enumerators = enumeration.resolve(left), enumeration.resolve(right)
        finite = None
        if all(provider is not None for provider in enumerators):
            finite = tuple(provider for provider in enumerators if provider is not None)
        result = evaluation.snapshot(MachineIR.from_relation(WeightedComposition(factors, finite)))
        _composition_origins.record(result, sources)
        return result

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.weighted-output", "compose-config-view"),
            lambda _: True,
            run,
            capabilities=(capability,),
            supports_argument=lambda _left, right, _e: capability.resolve(right) is not None,
        )
    )
    return registry


def compose(
    left: MachineIR,
    right: MachineIR,
    *,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], Snapshot[MachineBody]] | None = None,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
) -> MachineIR:
    from naughtynodes.algebra.output_monoids import symbols_of

    if left.context is not right.context:
        raise ContextMismatch("Weighted composition requires a shared context.")
    if any(ir.observation is None or ir.observation.meaning != WEIGHTED_WORDS for ir in (left, right)):
        raise ContractError("Weighted composition requires natural weighted-word observations.")
    if symbols_of(left.schema.output) != right.schema.input:
        raise ContractError("Weighted composition requires matching intermediate domains.")
    schema = weighted_composition_schema((left.schema, right.schema))
    if kernels is not None:
        dispatch = kernels.copy()
    elif planner is None:
        dispatch = composition_kernels()
    else:
        dispatch = planner.kernels.extend(
            composition_kernels(
                planner.providers.extend(STAGE, WEIGHTED_CONFIGS),
                planner.providers.extend(STAGE, WEIGHTED_ENUMERATION),
            )
        )
    if dispatch.operation != COMPOSE or dispatch.stage != STAGE:
        raise ContractError("Kernel registry does not implement weighted composition.")

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        return dispatch.run(left, evaluation.snapshot(right), evaluation, checkers=checkers)

    return MachineIR(
        Ref.deferred(
            Call(
                left.context,
                OperationContract(COMPOSE, (STAGE, STAGE), STAGE),
                (left.reference, right.reference),
                execute,
                lambda value: validate_snapshot(value, left.context, schema),
                observation=schema.observation,
            )
        ),
        schema,
    )


ELIMINATE_EPSILON = OptimizationContract(
    DefinitionKey("naughtynodes.weighted-output", "eliminate-epsilon"),
    (STAGE,),
    STAGE,
    effects=frozenset({TRANSITIONS, TERMINALS}),
    unchanged=frozenset({CONFIGURATION}),
    semantic_mapping=SemanticMapping(frozenset({WEIGHTED_WORDS}), requires=frozenset({EpsilonAcyclic.definition})),
    materializes=True,
)


def path_graph(relation: WeightedOutputRelation, evaluation: Evaluation) -> PathGraph[int]:
    count = sum(map(len, relation.rows)) + sum(map(len, relation.finals))
    evaluation.consume(operations=count, bytes=40 * count + 16 * len(relation.rows))
    return PathGraph(
        tuple(
            tuple(PathArc(a.input, a.target, a.emission.word.indices, a.weight) for a in row) for row in relation.rows
        ),
        tuple(tuple((a.emission.word.indices, a.weight) for a in row) for row in relation.finals),
    )


def epsilon_order(relation: WeightedOutputRelation, evaluation: Evaluation) -> tuple[int, ...] | None:
    evaluation.consume(operations=1)
    return () if relation.epsilon_free else path_epsilon_order(path_graph(relation, evaluation), evaluation)


def eliminate_relation(relation: WeightedOutputRelation, evaluation: Evaluation) -> WeightedOutputRelation:
    if relation.epsilon_free:
        return relation
    graph = eliminate_paths(path_graph(relation, evaluation), NATURAL, evaluation)
    count = sum(map(len, graph.rows)) + sum(map(len, graph.finals))
    evaluation.consume(operations=count, bytes=40 * count + 16 * len(graph.rows))
    return WeightedOutputRelation(
        relation.domain,
        relation.output_domain,
        relation.initial,
        tuple(
            tuple(
                WeightedEdge(a.label, a.target, Emission(Word(relation.output_domain, a.output)), a.weight) for a in row
            )
            for row in graph.rows
        ),
        tuple(
            tuple(TerminalOutput(Emission(Word(relation.output_domain, word)), weight) for word, weight in row)
            for row in graph.finals
        ),
    )


def install_epsilon_checker(analyses: Checkers) -> None:
    definition = DefinitionKey("naughtynodes.weighted-output", "check-epsilon-acyclic")
    if not analyses.contains(definition):

        def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
            assert isinstance(snapshot.body, MachineBody)
            relation = snapshot.body.relation
            if isinstance(relation, WeightedComposition):
                return Assessment(Verdict.PROVEN)
            assert isinstance(relation, WeightedOutputRelation)
            return (
                Assessment(Verdict.REFUTED, "Epsilon cycle; finite closure is inapplicable.")
                if epsilon_order(relation, evaluation) is None
                else Assessment(Verdict.PROVEN)
            )

        analyses.register(
            Checker(
                definition,
                EpsilonAcyclic,
                STAGE,
                inspect,
                supports=lambda snapshot: (
                    isinstance(snapshot.body, MachineBody)
                    and isinstance(snapshot.body.relation, (WeightedOutputRelation, WeightedComposition))
                ),
            ),
            trusted=True,
        )


def eliminate_epsilon(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    analyses = default_checkers() if checkers is None else checkers

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        if isinstance(relation, WeightedComposition):
            return snapshot
        if not isinstance(relation, WeightedOutputRelation):
            raise MissingImplementation("No weighted epsilon elimination for this representation.")
        result = eliminate_relation(relation, evaluation)
        return snapshot if result is relation else evaluation.snapshot(MachineIR.from_relation(result))

    passes = Passes[MachineBody]()
    passes.register(Transformation(ELIMINATE_EPSILON, execute, (EpsilonAcyclic,)), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            ELIMINATE_EPSILON.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=analyses,
        ),
        source.schema,
    )


@dataclass(frozen=True, slots=True)
class _OutputSource:
    relation: WeightedOutputRelation

    def read(self, evaluation: Evaluation) -> OutputGraph:
        relation = self.relation
        return support_graph(
            relation.domain,
            relation.output_domain,
            relation.initial,
            path_graph(relation, evaluation),
            NATURAL,
            evaluation,
        )


def _output_source(snapshot: Snapshot[object]) -> OutputSource | None:
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, WeightedOutputRelation):
        return _OutputSource(snapshot.body.relation)
    return None


OUTPUT_SUPPORT = Capability(DefinitionKey("naughtynodes.weighted-output", "synchronous-support"), _output_source)


def install_output_checkers(registry: Checkers | None = None) -> None:
    registry = default_checkers() if registry is None else registry
    install_epsilon_checker(registry)
    install_output_analysis(registry, OUTPUT_SUPPORT, trusted=True)
    definition = DefinitionKey("naughtynodes.weighted-output", "functional-composition")
    if registry.contains(definition):
        return

    registry.register_derivation(
        Derivation(
            definition,
            Functional,
            STAGE,
            (Premise(STAGE, (Functional,)),),
            lambda before, after, e: _composition_origins.matches(before, after),
            repeated=True,
        ),
        trusted=True,
    )

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment | Derive:
        sources = _composition_origins.sources(snapshot)
        if not sources:
            return Assessment(Verdict.UNKNOWN, "No established composition correspondence.")

        def subject(value: Snapshot[object]) -> MachineIR:
            assert isinstance(value.body, MachineBody)
            typed = cast(Snapshot[MachineBody], value)
            return MachineIR(Ref.ready(value.context, value.stage, typed, lambda _: None), value.body.schema)

        evaluation.consume(operations=len(sources), bytes=32 * len(sources))
        return Derive(definition, tuple(subject(s) for s in sources), subject(snapshot))

    registry.register(
        Checker(
            definition,
            Functional,
            STAGE,
            inspect,
            supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, WeightedComposition),
        ),
        trusted=True,
    )
