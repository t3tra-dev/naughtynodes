"""A distinct min-plus word observation, sharing finite path algorithms with natural weights."""

from dataclasses import dataclass, field, replace
from uuid import UUID, uuid4

from naughtynodes.algebra.output_monoids import Word, word_type
from naughtynodes.algebra.semiring import IDEMPOTENT_ADD, NO_ZERO_DIVISORS, SEMIRING, ZERO_SUM_FREE, Semiring
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import Observation, ResultContract, SemanticMapping
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.machine.output_analysis import OutputSource, support_graph
from naughtynodes.machine.output_analysis import install as install_output_analysis
from naughtynodes.machine.paths import EpsilonAcyclic, PathArc, PathGraph, epsilon_order
from naughtynodes.machine.paths import eliminate_epsilon as eliminate_paths
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.planning import Planner
from naughtynodes.properties import Assessment, Checker, Checkers, Functional, Passes, Transformation, Verdict
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema
from naughtynodes.word_analysis import OutputGraph


@dataclass(frozen=True, slots=True)
class Cost:
    value: int | None  # None is positive infinity, the additive zero; 0 is the multiplicative identity.

    def __post_init__(self) -> None:
        if self.value is not None and (type(self.value) is not int or self.value < 0):
            raise ContractError("Path cost must be nonnegative or infinity.")


def _combine(left: Cost, right: Cost, evaluation: Evaluation, *, path: bool) -> Cost:
    evaluation.consume(operations=1)
    a, b = left.value, right.value
    if a is None or b is None:
        return (left if a is None else right) if path else right if a is None else left
    limbs = max(1, (max(a.bit_length(), b.bit_length()) + 31) // 32)
    evaluation.consume(operations=limbs, bytes=16 + 4 * (limbs + 1) if path else 0)
    return Cost(a + b) if path else left if a <= b else right


def _zero(value: Cost, evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    if type(value) is not Cost:
        raise ContractError("Min-plus weights require Cost values.")
    return value.value is None


MIN_PLUS = Semiring(
    DefinitionKey("nn_demo.semiring", "min-plus"),
    Cost(None),
    Cost(0),
    lambda a, b, e: _combine(a, b, e, path=False),
    lambda a, b, e: _combine(a, b, e, path=True),
    frozenset({SEMIRING, IDEMPOTENT_ADD, ZERO_SUM_FREE, NO_ZERO_DIVISORS}),
    _zero,
)
COST_WORDS = DefinitionKey("nn_demo.observation", "minimum-cost-by-output-word")


@dataclass(frozen=True, slots=True)
class CostOutputs:
    domain: Type[object]
    entries: tuple[tuple[tuple[int, ...], Cost], ...]

    def __post_init__(self) -> None:
        require_immutable(self.entries)
        previous: tuple[int, ...] | None = None
        for word, cost in self.entries:
            Word(self.domain, word)
            if type(cost) is not Cost or cost.value is None or (previous is not None and word <= previous):
                raise ContractError("Cost observations need unique ordered words with finite costs.")
            previous = word


def check_result(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != COST_WORDS or len(domain.parameters) != 2 or not isinstance(value, CostOutputs):
        raise ContractError("Expected a minimum-cost word observation.")
    if value.domain != domain.parameters[0] or domain.parameters[1].definition != MIN_PLUS.definition:
        raise ContractError("Cost output has different weight or symbol domains.")
    for word, cost in value.entries:
        evaluation.consume(operations=1 + len(word))
        Word(value.domain, word)
        if cost.value is None:
            raise ContractError("Published output costs must be finite.")


RESULT = ResultContract(DefinitionKey("nn_demo", "cost-word-result"), check_result)


@dataclass(frozen=True, slots=True)
class CostArc:
    label: int | None
    target: int
    output: tuple[int, ...]
    weight: Cost

    def __post_init__(self) -> None:
        if type(self.weight) is not Cost:
            raise ContractError("Cost transitions require the declared weight type.")


@dataclass(frozen=True, slots=True)
class CostRelation:
    domain: Type[object]
    output_domain: Type[object]
    initial: int
    rows: tuple[tuple[CostArc, ...], ...]
    finals: tuple[tuple[tuple[tuple[int, ...], Cost], ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.rows, self.finals))
        width = self.domain.context.domain_size(self.domain)
        if (
            width is None
            or self.domain.context is not self.output_domain.context
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or len(self.rows) != len(self.finals)
        ):
            raise ContractError("Invalid cost transducer control or domains.")
        for row in self.rows:
            for arc in row:
                if (
                    (arc.label is not None and (type(arc.label) is not int or not 0 <= arc.label < width))
                    or type(arc.target) is not int
                    or not 0 <= arc.target < len(self.rows)
                ):
                    raise ContractError("Cost transitions require real input events and valid controls.")
                Word(self.output_domain, arc.output)
        for row in self.finals:
            for word, weight in row:
                Word(self.output_domain, word)
                if type(weight) is not Cost:
                    raise ContractError("Cost terminal results require the declared weight type.")

    @property
    def schema(self) -> MachineSchema:
        context = self.domain.context
        weight = context.intern_type(MIN_PLUS.definition, Cost)
        result = context.intern_type(COST_WORDS, CostOutputs, parameters=(self.output_domain, weight))
        return MachineSchema(
            context.intern_type(DefinitionKey("naughtynodes", "control-location"), int),
            self.domain,
            word_type(self.output_domain),
            DefinitionKey("naughtynodes", "nondeterministic-choice"),
            DefinitionKey("nn_demo", "minimum-final-word-cost"),
            aggregation=MIN_PLUS.definition,
            output_monoid=word_type(self.output_domain).definition,
            observation=Observation(COST_WORDS, self.domain, result, (("semiring", str(MIN_PLUS.definition)),)),
        )

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.observe(self.identity, states=len(self.rows), transitions=sum(map(len, self.rows)), bytes=64)
        for q, row in enumerate(self.rows):
            for i, arc in enumerate(row):
                evaluation.observe(
                    (self.identity, q, i),
                    bytes=40 + 4 * len(arc.output) + ((arc.weight.value or 0).bit_length() + 7) // 8,
                )
        for q, row in enumerate(self.finals):
            for i, (word, weight) in enumerate(row):
                evaluation.observe(
                    (self.identity, "final", q, i),
                    bytes=32 + 4 * len(word) + ((weight.value or 0).bit_length() + 7) // 8,
                )

    def run(self, word: tuple[int, ...], evaluation: Evaluation) -> CostOutputs:
        self.observe(evaluation)
        if any(a.label is None for row in self.rows for a in row):
            return self.reference(word, evaluation)
        width = self.domain.context.domain_size(self.domain)
        assert width is not None
        evaluation.consume(bytes=48)
        current = {(self.initial, ()): MIN_PLUS.one}
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < width:
                message = "Cost input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
            contributions: list[tuple[tuple[int, tuple[int, ...]], Cost]] = []
            for (state, output), before in current.items():
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label == label:
                        evaluation.consume(
                            bytes=48 + 4 * (len(output) + len(arc.output)), operations=len(output) + len(arc.output)
                        )
                        contributions.append(
                            ((arc.target, output + arc.output), MIN_PLUS.multiply(before, arc.weight, evaluation))
                        )
            current = MIN_PLUS.coalesce(contributions, evaluation)
        totals: list[tuple[tuple[int, ...], Cost]] = []
        for (state, output), before in current.items():
            for suffix, after in self.finals[state]:
                evaluation.consume(bytes=32 + 4 * (len(output) + len(suffix)), operations=1 + len(output) + len(suffix))
                totals.append((output + suffix, MIN_PLUS.multiply(before, after, evaluation)))
        grouped = MIN_PLUS.coalesce(totals, evaluation)
        return CostOutputs(self.output_domain, tuple(sorted((w, v) for w, v in grouped.items() if v.value is not None)))

    def reference(self, word: tuple[int, ...], evaluation: Evaluation) -> CostOutputs:
        self.observe(evaluation)
        if epsilon_order(path_graph(self, evaluation), evaluation) is None:
            raise PreconditionError("Reference epsilon execution requires an acyclic epsilon subgraph.")
        width = self.domain.context.domain_size(self.domain)
        assert width is not None

        def closure(paths: list[tuple[int, tuple[int, ...], Cost]]) -> list[tuple[int, tuple[int, ...], Cost]]:
            for state, output, before in paths:
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label is None and not MIN_PLUS.is_zero(arc.weight, evaluation):
                        evaluation.consume(states=1, bytes=48 + 4 * (len(output) + len(arc.output)))
                        paths.append(
                            (arc.target, output + arc.output, MIN_PLUS.multiply(before, arc.weight, evaluation))
                        )
            return paths

        paths = closure([(self.initial, (), MIN_PLUS.one)])
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < width:
                message = "Cost input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
            following: list[tuple[int, tuple[int, ...], Cost]] = []
            for state, output, before in paths:
                for arc in self.rows[state]:
                    evaluation.consume(operations=1)
                    if arc.label == label and not MIN_PLUS.is_zero(arc.weight, evaluation):
                        evaluation.consume(states=1, bytes=48 + 4 * (len(output) + len(arc.output)))
                        following.append(
                            (arc.target, output + arc.output, MIN_PLUS.multiply(before, arc.weight, evaluation))
                        )
            paths = closure(following)
        totals: list[tuple[tuple[int, ...], Cost]] = []
        for state, output, before in paths:
            for suffix, after in self.finals[state]:
                evaluation.consume(operations=1, bytes=32 + 4 * (len(output) + len(suffix)))
                totals.append((output + suffix, MIN_PLUS.multiply(before, after, evaluation)))
        grouped = MIN_PLUS.coalesce(totals, evaluation)
        return CostOutputs(self.output_domain, tuple(sorted((w, c) for w, c in grouped.items() if c.value is not None)))


def path_graph(relation: CostRelation, evaluation: Evaluation) -> PathGraph[Cost]:
    count = sum(map(len, relation.rows)) + sum(map(len, relation.finals))
    evaluation.consume(operations=count, bytes=40 * count + 16 * len(relation.rows))
    return PathGraph(
        tuple(tuple(PathArc(a.label, a.target, a.output, a.weight) for a in row) for row in relation.rows),
        relation.finals,
    )


def eliminate_epsilon(source: MachineIR) -> MachineIR:
    checks = Checkers()

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, CostRelation)
        return Assessment(
            Verdict.PROVEN
            if epsilon_order(path_graph(snapshot.body.relation, evaluation), evaluation) is not None
            else Verdict.REFUTED,
            "Finite epsilon closure requires an acyclic subgraph.",
        )

    checks.register(
        Checker(
            DefinitionKey("nn_demo.cost", "epsilon-acyclic"),
            EpsilonAcyclic,
            STAGE,
            inspect,
            supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, CostRelation),
        ),
        trusted=True,
    )
    contract = OptimizationContract(
        DefinitionKey("nn_demo.cost", "eliminate-epsilon"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({COST_WORDS}), requires=frozenset({EpsilonAcyclic.definition})),
        materializes=True,
    )

    def run(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        assert isinstance(relation, CostRelation)
        graph = eliminate_paths(path_graph(relation, evaluation), MIN_PLUS, evaluation)
        count = sum(map(len, graph.rows))
        evaluation.consume(operations=count, bytes=40 * count)
        result = replace(
            relation,
            rows=tuple(tuple(CostArc(a.label, a.target, a.output, a.weight) for a in row) for row in graph.rows),
            finals=graph.finals,
        )
        return evaluation.snapshot(MachineIR.from_relation(result))

    passes = Passes[MachineBody]()
    passes.register(Transformation(contract, run, (EpsilonAcyclic,)), trusted=True)
    return MachineIR(
        passes.plan(
            source, contract.definition, lambda s: validate_snapshot(s, source.context, source.schema), checkers=checks
        ),
        source.schema,
    )


CONTRACT = OptimizationContract(
    DefinitionKey("nn_demo.cost", "coalesce"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping.preserve(COST_WORDS),
    preserves=frozenset({Functional.definition}),
    effects=frozenset({DefinitionKey("nn_demo.cost", "arcs")}),
)


def coalesce(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    def run(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        if not isinstance(relation, CostRelation):
            raise MissingImplementation("Cost coalescing requires min-plus word semantics.")
        rows: list[tuple[CostArc, ...]] = []
        for row in relation.rows:
            grouped = MIN_PLUS.coalesce((((a.label, a.target, a.output), a.weight) for a in row), evaluation)
            rows.append(
                tuple(
                    CostArc(label, target, output, weight)
                    for (label, target, output), weight in grouped.items()
                    if weight.value is not None
                )
            )
        finals = tuple(
            tuple((w, v) for w, v in MIN_PLUS.coalesce(row, evaluation).items() if v.value is not None)
            for row in relation.finals
        )
        return evaluation.snapshot(MachineIR.from_relation(replace(relation, rows=tuple(rows), finals=finals)))

    passes = Passes[MachineBody]()
    passes.register(Transformation(CONTRACT, run), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            CONTRACT.definition,
            lambda s: validate_snapshot(s, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )


def execution() -> Execution[tuple[int, ...], CostOutputs]:
    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> CostOutputs:
        relation = snapshot.body.relation
        assert isinstance(relation, CostRelation)
        return relation.run(word, evaluation)

    kernels = Kernels[MachineBody, tuple[int, ...], CostOutputs](
        COST_WORDS, STAGE, result=RESULT, inputs=INDEX_WORD_INPUT
    )
    kernels.register(
        Kernel(DefinitionKey("nn_demo.cost", "execute"), lambda s: isinstance(s.body.relation, CostRelation), run)
    )
    runtime = Execution[tuple[int, ...], CostOutputs](
        COST_WORDS, Planner(), inputs=INDEX_WORD_INPUT, result=RESULT.definition
    )
    runtime.register(DefinitionKey("nn_demo.cost", "execution"), MachineIR, kernels)
    return runtime


@dataclass(frozen=True, slots=True)
class _OutputSource:
    relation: CostRelation

    def read(self, evaluation: Evaluation) -> OutputGraph:
        r = self.relation
        return support_graph(r.domain, r.output_domain, r.initial, path_graph(r, evaluation), MIN_PLUS, evaluation)


def _output_source(snapshot: Snapshot[object]) -> OutputSource | None:
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, CostRelation):
        return _OutputSource(snapshot.body.relation)
    return None


OUTPUT_SUPPORT = Capability(DefinitionKey("nn_demo.cost", "synchronous-support"), _output_source)


def install_output_checkers(registry: Checkers) -> None:
    install_output_analysis(registry, OUTPUT_SUPPORT, trusted=True)
