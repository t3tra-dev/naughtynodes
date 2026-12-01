"""Real-time pushdown acceptance; an unbounded structured config is not a control handle."""

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.foundation.storage import observe_immutable, require_immutable
from naughtynodes.machine.builders.acceptor import from_rows
from naughtynodes.machine.labels import BooleanSource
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
    Enumerable,
    EpsilonFree,
    FiniteControl,
    Passes,
    Scope,
    Terminating,
    Transformation,
    Verdict,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.finite import validate_input
from naughtynodes.semantics.stack import StackConfig, StackUpdate, stack_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class StackRule:
    source: int
    input: int
    target: int
    update: StackUpdate


@dataclass(frozen=True, slots=True)
class StackRelation:
    domain: Type[object]
    alphabet: Type[object]
    locations: int
    initial: StackConfig
    finals: frozenset[int]
    rules: tuple[StackRule, ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)

    def __post_init__(self) -> None:
        require_immutable((self.initial, self.finals, self.rules))
        if type(self.finals) is not frozenset or type(self.rules) is not tuple:
            raise ContractError("Stack terminals and rules require immutable set/sequence representations.")
        size = self.domain.context.domain_size(self.domain)
        if size is None or self.alphabet.context is not self.domain.context:
            raise ContractError("Stack machines require finite input and a shared context.")
        if type(self.locations) is not int or self.locations < 1:
            raise ContractError("Stack control must be nonempty and finite.")
        if self.initial.stack.domain != self.alphabet:
            raise ContractError("Initial stack belongs to another domain.")
        for location in (self.initial.location, *self.finals, *(q for r in self.rules for q in (r.source, r.target))):
            if type(location) is not int or not 0 <= location < self.locations:
                raise ContractError("Invalid stack control reference.")
        for rule in self.rules:
            if type(rule.input) is not int or not 0 <= rule.input < size or rule.update.pop.domain != self.alphabet:
                raise ContractError("Invalid stack rule domain; this model consumes one event per rule.")
            if rule.update.pop.encoding != self.encoding or rule.update.push.encoding != self.encoding:
                raise ContractError("Stack updates must use the initial configuration's symbol representation.")

    @property
    def encoding(self) -> ScalarEncoding:
        """One fixed element interpretation for initial values, updates and complete configs."""
        return self.initial.stack.encoding

    @property
    def schema(self) -> MachineSchema:
        return stack_schema(self.domain, self.alphabet)

    def observe(self, evaluation: Evaluation) -> None:
        observe_immutable(self, evaluation)
        evaluation.observe(self.identity, states=self.locations, transitions=len(self.rules))

    def step(self, config: StackConfig, label: int, evaluation: Evaluation) -> tuple[StackConfig, ...]:
        evaluation.consume(operations=1)
        self._require_config(config)
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        if type(label) is not int or not 0 <= label < size:
            raise ContractError("Stack successor query has an invalid input event.")
        result: list[StackConfig] = []
        for rule in self.rules:
            evaluation.consume(operations=1)
            if rule.source == config.location and rule.input == label:
                updated = rule.update.apply(config.stack, evaluation)
                if updated is not None:
                    evaluation.consume(bytes=40, transitions=1)
                    result.append(StackConfig(rule.target, updated))
        evaluation.consume(bytes=8 * len(result))
        return tuple(result)

    def accepting(self, config: StackConfig) -> bool:
        self._require_config(config)
        return config.location in self.finals and not config.stack.indices

    def _require_config(self, config: StackConfig) -> None:
        if (
            type(config.location) is not int
            or not 0 <= config.location < self.locations
            or config.stack.encoding != self.encoding
        ):
            raise ContractError("Config is outside this stack machine's control or symbol representation.")

    def accepts(self, word: tuple[int, ...], evaluation: Evaluation) -> bool:
        self.observe(evaluation)
        validate_input(self.domain, word, evaluation)
        evaluation.consume(states=1, bytes=64)
        current = {self.initial}
        for label in word:
            following: set[StackConfig] = set()
            for config in current:
                for target in self.step(config, label, evaluation):
                    evaluation.consume(operations=1 + len(target.stack.indices))
                    if target not in following:
                        evaluation.consume(states=1, bytes=48)
                        following.add(target)
            current = following
        for config in current:
            evaluation.consume(operations=1)
            if self.accepting(config):
                return True
        return False


def _relation(snapshot: Snapshot[object]) -> StackRelation:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, StackRelation):
        raise MissingImplementation("Stack semantics are unavailable for this representation.")
    return snapshot.body.relation


class StackCursor:
    """Owned query-local handles for complete configs; opening does not enumerate the stack space."""

    initial = 0
    epsilon_free = True

    def __init__(self, relation: StackRelation, evaluation: Evaluation) -> None:
        self.relation, self.evaluation = relation, evaluation
        self.algebra = FinitePredicate.algebra(relation.domain, evaluation)
        evaluation.consume(bytes=96)
        self.configs: list[StackConfig] = []
        self.indices: dict[StackConfig, int] = {}
        self.rows: dict[int, tuple[tuple[FinitePredicate[object], int], ...]] = {}
        self._closed = False
        self.intern(relation.initial)

    def close(self) -> None:
        self._closed = True
        self.configs.clear()
        self.indices.clear()
        self.rows.clear()

    def _require_open(self) -> None:
        if self._closed:
            raise ContractError("Stack cursor is closed.")

    def _config(self, state: int) -> StackConfig:
        self._require_open()
        if type(state) is not int or not 0 <= state < len(self.configs):
            raise ContractError("Unknown complete-stack-config handle.")
        return self.configs[state]

    def intern(self, config: StackConfig) -> int:
        self._require_open()
        self.evaluation.consume(operations=1 + len(config.stack.indices))
        found = self.indices.get(config)
        if found is not None:
            return found
        self.evaluation.consume(states=1, bytes=80)
        handle = len(self.configs)
        self.configs.append(config)
        self.indices[config] = handle
        return handle

    def accepting(self, state: int) -> bool:
        config = self._config(state)
        self.evaluation.consume(operations=1)
        return self.relation.accepting(config)

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        config = self._config(state)
        if state not in self.rows:
            request = self.evaluation
            request.consume(bytes=64)
            labels: set[int] = set()
            for rule in self.relation.rules:
                request.consume(operations=1)
                if rule.source == config.location and rule.input not in labels:
                    request.consume(bytes=32)
                    labels.add(rule.input)
            row: list[tuple[FinitePredicate[object], int]] = []
            for label in labels:
                for target in self.relation.step(config, label, request):
                    handle = self.intern(target)
                    request.consume(bytes=64)
                    row.append((FinitePredicate(self.algebra.domain, frozenset({label})), handle))
            request.consume(bytes=8 * len(row))
            self.rows[state] = tuple(row)
        return self.rows[state]


def boolean_source(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, StackRelation):
        return None
    relation = snapshot.body.relation

    def witness(guard: FinitePredicate[object], evaluation: Evaluation) -> object:
        symbols = guard.domain.context.domain_values(guard.domain)
        if symbols is None:
            raise MissingImplementation("No semantic symbols are bound to the stack input domain.")
        evaluation.consume(operations=len(guard.indices))
        return symbols[min(guard.indices)]

    return BooleanSource(lambda e: StackCursor(relation, e), witness, total=True)


def acceptance_kernels() -> Kernels[MachineBody, tuple[int, ...], bool]:
    result = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("naughtynodes.stack", "accepts"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    result.register(
        Kernel(
            DefinitionKey("naughtynodes.stack", "reference"),
            lambda s: isinstance(s.body.relation, StackRelation),
            lambda s, word, e: _relation(s).accepts(word, e),
        )
    )
    return result


def install_checkers(checkers: Checkers) -> None:
    # StackRule consumes one symbol and performs a finite prefix replacement.
    # Unbounded stack values do not prevent finite-input runs from terminating.
    for property_ in (FiniteControl, *(p.within(s) for p in (EpsilonFree, Terminating) for s in Scope)):
        definition = DefinitionKey("naughtynodes.stack", f"{property_.definition.name}.{property_.scope.name}")
        if checkers.contains(definition):
            continue
        checkers.register(
            Checker(
                definition,
                property_,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
                supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, StackRelation),
            ),
            trusted=True,
        )
    # Finite words over the finite stack alphabet can be listed by increasing
    # length. Finite control and pure prefix replacement give effective rows;
    # breadth-first search over finite input/rules enumerates reachable configs.
    # This is not a promise that either enumeration finishes or fits a table.
    for scope in Scope:
        definition = DefinitionKey("naughtynodes.stack", f"enumerable.{scope.name}")
        if not checkers.contains(definition):
            checkers.register(
                Checker(
                    definition,
                    Enumerable.within(scope),
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: (
                        isinstance(s.body, MachineBody)
                        and isinstance(s.body.relation, StackRelation)
                        and s.context.domain_size(s.body.relation.alphabet) is not None
                    ),
                ),
                trusted=True,
            )


UNFOLD = OptimizationContract(
    DefinitionKey("naughtynodes.stack", "unfold-bounded"),
    (STAGE,),
    STAGE,
    effects=frozenset({CONFIGURATION, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


def unfold(source: MachineIR, *, max_depth: int, checkers: Checkers | None = None) -> MachineIR:
    """Verify a reachable stack bound while exploring; never silently truncate an enabled transition."""
    if type(max_depth) is not int or max_depth < 0:
        raise ContractError("Stack depth bound must be a nonnegative integer.")

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = _relation(snapshot)
        size = relation.domain.context.domain_size(relation.domain)
        assert size is not None
        configs: list[StackConfig] = []
        indices: dict[StackConfig, int] = {}

        def intern(config: StackConfig) -> int:
            evaluation.consume(operations=1 + len(config.stack.indices))
            if len(config.stack.indices) > max_depth:
                raise PreconditionError("A reachable stack exceeds the proposed bound.")
            if config not in indices:
                evaluation.consume(states=1, bytes=80)
                indices[config] = len(configs)
                configs.append(config)
            return indices[config]

        intern(relation.initial)
        rows: list[tuple[tuple[int, int], ...]] = []
        finals: set[int] = set()
        for i, config in enumerate(configs):
            row: list[tuple[int, int]] = []
            if relation.accepting(config):
                evaluation.consume(bytes=32)
                finals.add(i)
            for label in range(size):
                evaluation.consume(operations=1)
                for target in relation.step(config, label, evaluation):
                    index = intern(target)
                    evaluation.consume(bytes=32)
                    row.append((label, index))
            evaluation.consume(bytes=8 * (1 + len(row)))
            rows.append(tuple(row))
        evaluation.consume(bytes=8 * (len(rows) + len(finals)))
        return evaluation.snapshot(from_rows(relation.domain, 0, frozenset(finals), tuple(rows), evaluation))

    passes = Passes[MachineBody]()
    passes.register(Transformation(UNFOLD, execute), trusted=True)
    schema = acceptor_schema(source.schema.input)
    return MachineIR(
        passes.plan(
            source,
            UNFOLD.definition,
            lambda s: validate_snapshot(s, source.context, schema),
            checkers=checkers,
        ),
        schema,
    )
