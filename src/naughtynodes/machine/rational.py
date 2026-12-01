"""Finite rational weighted machines with explicit, checked cyclic epsilon aggregation."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algebra.rational import RATIONAL, RATIONAL_STAR, Rational
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import observe_immutable, require_immutable
from naughtynodes.machine.paths import PathArc, PathGraph, epsilon_closure
from naughtynodes.machine.paths import eliminate_epsilon as eliminate_paths
from naughtynodes.machine.repr import STAGE, TERMINALS, TRANSITIONS, MachineBody, MachineIR, validate_snapshot
from naughtynodes.properties import (
    Analysis,
    Assessment,
    Checker,
    Checkers,
    FiniteConfigurations,
    FiniteControl,
    Passes,
    Transformation,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.finite import validate_input
from naughtynodes.semantics.rational import RATIONAL_RESULT, rational_schema
from naughtynodes.semantics.weights import WEIGHTED_RELATION
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class RationalArc:
    input: int | None
    target: int
    weight: Rational


@dataclass(frozen=True, slots=True)
class RationalRelation:
    domain: Type[object]
    initial: int
    finals: tuple[Rational, ...]
    rows: tuple[tuple[RationalArc, ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.finals, self.rows))
        if (
            type(self.finals) is not tuple
            or type(self.rows) is not tuple
            or any(type(row) is not tuple for row in self.rows)
        ):
            raise ContractError("Rational control and terminal tables require immutable ordered rows.")
        size = self.domain.context.domain_size(self.domain)
        if size is None or not self.rows or len(self.finals) != len(self.rows):
            raise ContractError("Rational machine requires finite event, control and terminal tables.")
        if type(self.initial) is not int or not 0 <= self.initial < len(self.rows):
            raise ContractError("Invalid rational initial control.")
        if any(type(weight) is not Rational for weight in self.finals):
            raise ContractError("Rational terminals require canonical weights.")
        for row in self.rows:
            for arc in row:
                if (
                    type(arc.target) is not int
                    or not 0 <= arc.target < len(self.rows)
                    or type(arc.weight) is not Rational
                    or (arc.input is not None and (type(arc.input) is not int or not 0 <= arc.input < size))
                ):
                    raise ContractError("Invalid rational transition.")

    @property
    def schema(self) -> MachineSchema:
        return rational_schema(self.domain)

    def observe(self, evaluation: Evaluation) -> None:
        observe_immutable(self, evaluation)
        if not evaluation.has_observed(self.identity):
            evaluation.consume(operations=len(self.rows))
            evaluation.observe(self.identity, states=len(self.rows), transitions=sum(map(len, self.rows)))

    def graph(self, evaluation: Evaluation) -> PathGraph[Rational]:
        evaluation.consume(operations=len(self.rows), bytes=48 * len(self.rows))
        rows: list[tuple[PathArc[Rational], ...]] = []
        for row in self.rows:
            evaluation.consume(operations=len(row), bytes=56 * len(row))
            rows.append(tuple(PathArc(arc.input, arc.target, (), arc.weight) for arc in row))
        return PathGraph(tuple(rows), tuple((((), weight),) for weight in self.finals))

    def weight(self, word: tuple[int, ...], evaluation: Evaluation) -> Rational:
        self.observe(evaluation)
        validate_input(self.domain, word, evaluation)
        closure = epsilon_closure(self.graph(evaluation), RATIONAL, RATIONAL_STAR, evaluation)
        count = len(self.rows)

        def close(vector: list[Rational]) -> list[Rational]:
            evaluation.consume(bytes=8 * count)
            result = [RATIONAL.zero] * count
            for i, weight in enumerate(vector):
                if RATIONAL.is_zero(weight, evaluation):
                    continue
                for j, coefficient in enumerate(closure[i]):
                    result[j] = RATIONAL.add(result[j], RATIONAL.multiply(weight, coefficient, evaluation), evaluation)
            return result

        evaluation.consume(bytes=8 * count)
        current = [RATIONAL.zero] * count
        current[self.initial] = RATIONAL.one
        current = close(current)
        for label in word:
            evaluation.consume(bytes=8 * count)
            following = [RATIONAL.zero] * count
            for i, weight in enumerate(current):
                for arc in self.rows[i]:
                    evaluation.consume(operations=1)
                    if arc.input == label:
                        following[arc.target] = RATIONAL.add(
                            following[arc.target],
                            RATIONAL.multiply(weight, arc.weight, evaluation),
                            evaluation,
                        )
            current = close(following)
        return RATIONAL.aggregate(
            (RATIONAL.multiply(value, final, evaluation) for value, final in zip(current, self.finals, strict=True)),
            evaluation,
        )


def _relation(snapshot: Snapshot[object]) -> RationalRelation:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, RationalRelation):
        raise MissingImplementation("Rational path semantics are unavailable for this representation.")
    return snapshot.body.relation


EPSILON_PATHS = Analysis(
    DefinitionKey("naughtynodes.rational", "epsilon-paths"),
    STAGE,
    lambda snapshot, _options, evaluation: eliminate_paths(
        _relation(snapshot).graph(evaluation),
        RATIONAL,
        evaluation,
        star=RATIONAL_STAR,
    ),
)


def _weight(
    graph: PathGraph[Rational],
    initial: int,
    word: tuple[int, ...],
    evaluation: Evaluation,
) -> Rational:
    """Execute a checked epsilon-free path view, whose edge and final prefixes are already closed."""
    evaluation.consume(bytes=8 * len(graph.rows))
    current = [RATIONAL.zero] * len(graph.rows)
    current[initial] = RATIONAL.one
    for label in word:
        evaluation.consume(bytes=8 * len(graph.rows))
        following = [RATIONAL.zero] * len(graph.rows)
        for state, weight in enumerate(current):
            if RATIONAL.is_zero(weight, evaluation):
                continue
            for arc in graph.rows[state]:
                evaluation.consume(operations=1)
                if arc.label == label:
                    following[arc.target] = RATIONAL.add(
                        following[arc.target],
                        RATIONAL.multiply(weight, arc.weight, evaluation),
                        evaluation,
                    )
        current = following
    return RATIONAL.aggregate(
        (
            RATIONAL.multiply(weight, final, evaluation)
            for state, weight in enumerate(current)
            for _output, final in graph.finals[state]
        ),
        evaluation,
    )


def weight_kernels(*, checkers: Checkers | None = None) -> Kernels[MachineBody, tuple[int, ...], Rational]:
    analyses = default_checkers() if checkers is None else checkers
    result = Kernels[MachineBody, tuple[int, ...], Rational](
        DefinitionKey("naughtynodes.rational", "weight"),
        STAGE,
        result=RATIONAL_RESULT,
        inputs=INDEX_WORD_INPUT,
    )

    def applicable(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        validate_input(_relation(snapshot).domain, word, evaluation)
        # The candidate requires closure at every control, including unreachable
        # ones. Missing/undefined closure rejects this candidate before selection.
        # This immutable view is shared by execution and epsilon elimination.
        analyses.analyze(EPSILON_PATHS, snapshot, evaluation)
        return True

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> Rational:
        graph = analyses.analyze(EPSILON_PATHS, snapshot, evaluation)
        return _weight(graph, _relation(snapshot).initial, word, evaluation)

    result.register(
        Kernel(
            DefinitionKey("naughtynodes.rational", "closed-path-sum"),
            lambda s: isinstance(s.body.relation, RationalRelation),
            run,
            supports_argument=applicable,
        )
    )
    return result


def install_checkers(checkers: Checkers) -> None:
    for property_ in (FiniteControl, FiniteConfigurations):
        definition = DefinitionKey("naughtynodes.rational", property_.definition.name)
        if not checkers.contains(definition):
            checkers.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: (
                        isinstance(s.body, MachineBody) and isinstance(s.body.relation, RationalRelation)
                    ),
                ),
                trusted=True,
            )


ELIMINATE = OptimizationContract(
    DefinitionKey("naughtynodes.rational", "eliminate-epsilon"),
    (STAGE,),
    STAGE,
    preserves=frozenset({FiniteControl.definition, FiniteConfigurations.definition}),
    effects=frozenset({TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(WEIGHTED_RELATION),
    materializes=True,
)


def eliminate_epsilon(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    analyses = default_checkers() if checkers is None else checkers

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = _relation(snapshot)
        graph = analyses.analyze(EPSILON_PATHS, snapshot, evaluation)
        evaluation.consume(bytes=32 * len(graph.rows))
        rows: list[tuple[RationalArc, ...]] = []
        for row in graph.rows:
            evaluation.consume(operations=len(row), bytes=48 * len(row))
            rows.append(tuple(RationalArc(arc.label, arc.target, arc.weight) for arc in row))
        finals = tuple(RATIONAL.aggregate((weight for _, weight in row), evaluation) for row in graph.finals)
        return evaluation.snapshot(
            MachineIR.from_relation(RationalRelation(relation.domain, relation.initial, finals, tuple(rows)))
        )

    passes = Passes[MachineBody]()
    passes.register(Transformation(ELIMINATE, execute), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            ELIMINATE.definition,
            lambda s: validate_snapshot(s, source.context, source.schema),
            checkers=analyses,
        ),
        source.schema,
    )
