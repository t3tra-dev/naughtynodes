"""Finite-word alternation and its explicit obligation-set transformation to an NFA."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import observe_immutable, require_immutable
from naughtynodes.machine.builders.acceptor import from_rows
from naughtynodes.machine.repr import (
    CONFIGURATION,
    STAGE,
    TERMINALS,
    TRANSITIONS,
    MachineBody,
    MachineIR,
    validate_snapshot,
)
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    FiniteConfigurations,
    FiniteControl,
    Passes,
    Transformation,
    Verdict,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.alternation import Branches, alternating_schema
from naughtynodes.semantics.finite import validate_input
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class AlternatingRelation:
    domain: Type[object]
    initial: int
    finals: frozenset[int]
    rows: tuple[tuple[Branches, ...], ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.finals, self.rows))
        if (
            type(self.finals) is not frozenset
            or type(self.rows) is not tuple
            or any(type(row) is not tuple for row in self.rows)
        ):
            raise ContractError("Alternating control tables require immutable ordered rows and a final set.")
        if any(type(formula) is not Branches for row in self.rows for formula in row):
            raise ContractError("Alternating rows require exact Branches records with standard OR/AND semantics.")
        size = self.domain.context.domain_size(self.domain)
        if size is None or not self.rows or any(len(row) != size for row in self.rows):
            raise ContractError("Alternating rows must provide one formula per finite input event.")
        references = (
            self.initial,
            *self.finals,
            *(q for row in self.rows for f in row for c in f.alternatives for q in c),
        )
        if any(type(q) is not int or not 0 <= q < len(self.rows) for q in references):
            raise ContractError("Alternating formula references an invalid control location.")

    @property
    def schema(self) -> MachineSchema:
        return alternating_schema(self.domain)

    def observe(self, evaluation: Evaluation) -> None:
        observe_immutable(self, evaluation)
        if not evaluation.has_observed(self.identity):
            count = 0
            for row in self.rows:
                for formula in row:
                    evaluation.consume(operations=1)
                    count += len(formula.alternatives)
            evaluation.observe(self.identity, states=len(self.rows), transitions=count)

    def accepts(self, word: tuple[int, ...], evaluation: Evaluation) -> bool:
        self.observe(evaluation)
        validate_input(self.domain, word, evaluation)
        evaluation.consume(operations=len(self.rows), bytes=8 * len(self.rows))
        values = tuple(q in self.finals for q in range(len(self.rows)))
        for label in reversed(word):
            evaluation.consume(operations=len(self.rows), bytes=8 * len(self.rows))
            values = tuple(row[label].evaluate(values, evaluation) for row in self.rows)
        return values[self.initial]


def _relation(snapshot: Snapshot[object]) -> AlternatingRelation:
    # Structural expansion and the standard checker cover this concrete model,
    # not subclasses that may replace its execution or configuration semantics.
    if not isinstance(snapshot.body, MachineBody) or type(snapshot.body.relation) is not AlternatingRelation:
        raise MissingImplementation("Positive branching is unavailable for this representation.")
    return snapshot.body.relation


def acceptance_kernels() -> Kernels[MachineBody, tuple[int, ...], bool]:
    result = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("naughtynodes.alternating", "accepts"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    result.register(
        Kernel(
            DefinitionKey("naughtynodes.alternating", "backward-formulas"),
            lambda s: type(s.body.relation) is AlternatingRelation,
            lambda s, word, e: _relation(s).accepts(word, e),
        )
    )
    return result


def install_checkers(checkers: Checkers) -> None:
    for property_ in (FiniteControl, FiniteConfigurations):
        definition = DefinitionKey("naughtynodes.alternating", property_.definition.name)
        if not checkers.contains(definition):
            checkers.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: isinstance(s.body, MachineBody) and type(s.body.relation) is AlternatingRelation,
                ),
                trusted=True,
            )


EXPAND = OptimizationContract(
    DefinitionKey("naughtynodes.alternating", "expand-obligations"),
    (STAGE,),
    STAGE,
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


def to_nfa(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = _relation(snapshot)
        size = relation.domain.context.domain_size(relation.domain)
        assert size is not None
        pending: list[frozenset[int]] = []
        indices: dict[frozenset[int], int] = {}

        def intern(clause: frozenset[int]) -> int:
            evaluation.consume(operations=1 + len(clause))
            if clause not in indices:
                evaluation.consume(states=1, bytes=64 + 8 * len(clause))
                indices[clause] = len(pending)
                pending.append(clause)
            return indices[clause]

        intern(frozenset({relation.initial}))
        rows: list[tuple[tuple[int, int], ...]] = []
        finals: set[int] = set()
        for i, obligations in enumerate(pending):
            evaluation.consume(operations=1 + len(obligations))
            if obligations <= relation.finals:
                evaluation.consume(bytes=32)
                finals.add(i)
            row: list[tuple[int, int]] = []
            for label in range(size):
                evaluation.consume(operations=1, bytes=64)
                choices = {frozenset[int]()}
                for state in obligations:
                    following: set[frozenset[int]] = set()
                    for prefix in choices:
                        for clause in relation.rows[state][label].alternatives:
                            evaluation.consume(
                                operations=1 + len(prefix) + len(clause), bytes=64 + 8 * (len(prefix) + len(clause))
                            )
                            following.add(prefix | clause)
                    choices = following
                for clause in choices:
                    target = intern(clause)
                    evaluation.consume(bytes=32, transitions=1)
                    row.append((label, target))
            evaluation.consume(bytes=8 * (1 + len(row)))
            rows.append(tuple(row))
        evaluation.consume(bytes=8 * (len(rows) + len(finals)))
        return evaluation.snapshot(from_rows(relation.domain, 0, frozenset(finals), tuple(rows), evaluation))

    passes = Passes[MachineBody]()
    passes.register(Transformation(EXPAND, execute), trusted=True)
    schema = acceptor_schema(source.schema.input)
    return MachineIR(
        passes.plan(
            source, EXPAND.definition, lambda s: validate_snapshot(s, source.context, schema), checkers=checkers
        ),
        schema,
    )
