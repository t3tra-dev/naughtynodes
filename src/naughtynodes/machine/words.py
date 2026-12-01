"""Demand execution and composition of deterministic, real-time partial word functions."""

from collections.abc import Callable, Generator, Hashable, Iterator
from dataclasses import dataclass, field
from functools import partial

from naughtynodes._native import Transducer as NativeTransducer
from naughtynodes._native import TransducerComposition, TransducerStorage
from naughtynodes.algebra.output_monoids import symbols_of, word_type
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding
from naughtynodes.algorithms import BinaryKernel, BindingCheck, Kernel, Kernels, StreamKernel
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import (
    Call,
    IRHandle,
    OperationContract,
    OptimizationContract,
    Ref,
    Request,
    Subject,
)
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.foundation.semantics import Pending, SemanticMapping
from naughtynodes.foundation.storage import OwnedStorage, Ownership, Resident, StorageContract
from naughtynodes.machine.preparation import prepare_finite, select_binary
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.reindex import comparison_adapter
from naughtynodes.machine.repr import (
    STAGE,
    SUBSEQUENTIAL,
    MachineBody,
    MachineIR,
    TransducerRelation,
    validate_snapshot,
)
from naughtynodes.planning import PlanCache, Planner
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Passes,
    Premise,
    Scope,
    Sequential,
    Terminating,
    Transformation,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.semantics.words import (
    INDEX_WORD_INPUT,
    INDEX_WORD_RESULT,
    PIPELINE_FINAL,
    WORD_FUNCTION,
    pipeline_schema,
    subsequential_schema,
)
from naughtynodes.transition import MachineSchema, Selection
from naughtynodes.word_execution import (
    PipelineStepper,
    WordSession,
    WordSource,
    WordStepper,
    bind_kernels,
    input_universe,
    is_defined,
    require_range,
    validate_source,
)


@dataclass(frozen=True, slots=True)
class RegisterWords:
    relation: RegisterOutputRelation

    @property
    def schema(self) -> MachineSchema:
        return self.relation.schema

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.relation.program.encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.relation.program.scalar(self.relation.output_domain)

    @property
    def input_universe(self) -> ScalarEncoding:
        return self.relation.program.encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        self.relation.observe(evaluation)
        evaluation.consume(states=1, bytes=80)
        return _RegisterStepper(self.relation)


class _RegisterStepper:
    def __init__(self, relation: RegisterOutputRelation) -> None:
        self.relation = relation
        self.current = relation.program.initial

    def close(self) -> None:
        pass

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        program = self.relation.program
        values = program.evaluate(self.current.values, event, evaluation)
        values.locate(location=self.current.location)
        selected: int | None = None
        for index, rule in enumerate(program.rules):
            values.locate(rule=index)
            evaluation.consume(operations=1)
            if rule.source == self.current.location and values[rule.guard.index]:
                if selected is not None:
                    message = "Unique word selection encountered overlapping rules."
                    raise ContractError(
                        message, diagnostic=values.diagnostic(rule.guard.index, message, "selection-overlap")
                    )
                selected = index
                if self.relation.selection is Selection.PRIORITY:
                    break
        if selected is None:
            return None
        rule = program.rules[selected]
        evaluation.consume(operations=len(rule.updates), states=1, transitions=1, bytes=64 + 8 * len(rule.updates))
        updated = program.update(selected, values)
        emission = self.relation.emissions[selected]
        result = emission.evaluate(values)
        self.current = RegisterConfig(rule.target, updated)
        return result

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        terminal = self.relation.terminals[self.current.location]
        if terminal is None or self.relation.terminal is None:
            return None
        values = self.relation.program.evaluate(self.current.values, None, evaluation)
        values.locate(location=self.current.location)
        if not values[self.relation.terminal.index]:
            return None
        return terminal.evaluate(values)


@dataclass(frozen=True, slots=True)
class WordFactor:
    """Keep the stage-local source for registered adapters, alongside its execution capability."""

    source: MachineIR
    provider: WordSource

    def __post_init__(self) -> None:
        validate_source(self.provider, self.source.schema)

    @property
    def schema(self) -> MachineSchema:
        return self.source.schema

    @property
    def defined(self) -> bool:
        return is_defined(self.provider)

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.provider.input_encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.provider.output_encoding

    @property
    def input_universe(self) -> ScalarEncoding | None:
        return input_universe(self.provider)

    def open(self, evaluation: Evaluation) -> WordStepper:
        evaluation.snapshot(self.source)
        return self.provider.open(evaluation)


@dataclass(frozen=True, slots=True)
class ComposedWords:
    schema: MachineSchema
    factors: tuple[WordFactor, ...] = field(repr=False)
    registrations: tuple[Capability[object, WordSource], ...] = field(default=(), kw_only=True, repr=False)
    input_format: DefinitionKey | None = field(default=None, kw_only=True)
    output_constraint: ScalarEncoding | None = field(default=None, kw_only=True)
    input_encoding: ScalarEncoding = field(init=False)
    output_encoding: ScalarEncoding = field(init=False)
    input_universe: ScalarEncoding | None = field(init=False)

    def __post_init__(self) -> None:
        if type(self.factors) is not tuple or not self.factors:
            raise ContractError("A word pipeline needs immutable factors.")
        object.__setattr__(self, "input_encoding", self.factors[0].input_encoding)
        object.__setattr__(self, "output_encoding", self.factors[-1].output_encoding)
        object.__setattr__(self, "input_universe", self.factors[0].input_universe)
        if type(self.registrations) is not tuple or any(
            type(entry.resolve) is not PureFunction for entry in self.registrations
        ):
            raise ContractError("Published word alternatives require pinned executable registrations.")
        if self.input_format is not None and self.input_encoding.format(INDEX_WORD_INPUT) != self.input_format:
            raise ContractError("Word composition changed its declared input interpretation.")
        if self.output_constraint is not None and not self.output_constraint.covers(self.output_encoding):
            raise ContractError("Word composition exceeded its declared output representation.")
        if self.output_constraint == self.output_encoding:
            object.__setattr__(self, "output_constraint", self.output_encoding)
        if self.schema != pipeline_schema(tuple(f.schema for f in self.factors)):
            raise ContractError("Word pipeline does not match its factors' complete schemas.")
        for left, right in zip(self.factors, self.factors[1:]):
            if not right.input_encoding.covers(left.output_encoding):
                raise ContractError(
                    "Word composition requires compatible intermediate value representations and ranges."
                )
        if self.schema.input != self.input_encoding.domain or self.schema.output != word_type(
            self.output_encoding.domain
        ):
            raise ContractError("Word pipeline domains do not match its observation.")

    def open(self, evaluation: Evaluation) -> WordStepper:
        def occurrences() -> Iterator[WordFactor]:
            evaluation.consume(bytes=8 * len(self.factors))
            pending = list(reversed(self.factors))
            while pending:
                evaluation.consume(operations=1)
                factor = pending.pop()
                if isinstance(factor.provider, ComposedWords):
                    evaluation.consume(bytes=8 * len(factor.provider.factors))
                    pending.extend(reversed(factor.provider.factors))
                else:
                    yield factor

        return PipelineStepper(occurrences(), evaluation)


def factor_nodes[K: Hashable](
    root: WordFactor, evaluation: Evaluation, key: Callable[[WordFactor], K]
) -> Iterator[WordFactor]:
    """Postorder sharing follows the consumer's requirements, independently of runtime occurrences."""
    evaluation.consume(bytes=16)
    pending = [(root, False)]
    seen: set[K] = set()
    while pending:
        evaluation.consume(operations=1)
        factor, complete = pending.pop()
        identity = key(factor)
        if identity in seen:
            continue
        if complete or not isinstance(factor.provider, ComposedWords):
            evaluation.consume(bytes=16)
            seen.add(identity)
            yield factor
        else:
            evaluation.consume(bytes=16 * (1 + len(factor.provider.factors)))
            pending.append((factor, True))
            pending.extend((child, False) for child in reversed(factor.provider.factors))


class _WordChoices:
    """Request-local, incrementally discovered providers; no continuation is opened here."""

    def __init__(self, advance: Callable[[Evaluation], Generator[Request[object], object, WordSource | None]]) -> None:
        self.advance = advance
        self.values: list[WordSource] = []
        self.boundaries: set[tuple[ScalarEncoding, ScalarEncoding, ScalarEncoding | None]] = set()
        self.complete = False

    def at(self, index: int) -> Request[WordSource | None]:
        def read(evaluation: Evaluation) -> Generator[Request[object], object, WordSource | None]:
            while len(self.values) <= index and not self.complete:
                value = yield from self.advance(evaluation)
                if value is None:
                    self.complete = True
                else:
                    # Preparation checks these boundaries, never provider execution.
                    # Equivalent boundaries cannot repair a failed input/output condition.
                    evaluation.consume(operations=1)
                    boundary = value.input_encoding, value.output_encoding, input_universe(value)
                    if boundary in self.boundaries:
                        continue
                    evaluation.consume(bytes=56)
                    self.boundaries.add(boundary)
                    self.values.append(value)
            return self.values[index] if index < len(self.values) else None

        return Request((self, index), read)


class _WordPreparation:
    """Backtrack through retained factor definitions using the iterative request evaluator."""

    def __init__(self) -> None:
        self.composed: dict[int, _WordChoices] = {}
        self.unproven = False

    def exclude(self, error: MissingImplementation | PreconditionError, evaluation: Evaluation) -> None:
        error.raise_if_cleanup_failed()
        self.unproven |= isinstance(error, PreconditionError)
        evaluation.record(Diagnostic("excluded-word-provider", str(error)))

    def providers(self, factor: WordFactor, registrations: tuple[Capability[object, WordSource], ...]) -> _WordChoices:
        offset, nested_index = -1, 0
        nested: _WordChoices | None = None
        seen: set[int] = set()
        owners: list[WordSource] = []

        def advance(evaluation: Evaluation) -> Generator[Request[object], object, WordSource | None]:
            nonlocal offset, nested_index, nested
            while True:
                if nested is not None:
                    value = yield from nested.at(nested_index)
                    nested_index += 1
                    if value is not None:
                        return value
                    nested = None
                if offset == len(registrations):
                    return None
                evaluation.consume(operations=1)
                try:
                    provider = (
                        factor.provider
                        if offset == -1
                        else registrations[offset].resolve(evaluation.snapshot(factor.source))
                    )
                except (MissingImplementation, PreconditionError) as error:
                    self.exclude(error, evaluation)
                    offset += 1
                    continue
                offset += 1
                if provider is None or id(provider) in seen:
                    continue
                validate_source(provider, factor.schema)
                evaluation.consume(bytes=24)
                seen.add(id(provider))
                owners.append(provider)  # Retain identities for the lifetime of this search.
                if isinstance(provider, ComposedWords):
                    nested, nested_index = self.compositions(provider, evaluation), 0
                else:
                    return provider

        return _WordChoices(advance)

    def compositions(self, owner: ComposedWords, evaluation: Evaluation) -> _WordChoices:
        existing = self.composed.get(id(owner))
        if existing is not None:
            return existing
        initial = True
        choices: tuple[_WordChoices, ...] = ()
        offsets: list[int] = []
        selected: list[WordFactor] = []
        index = 0

        def advance(evaluation: Evaluation) -> Generator[Request[object], object, WordSource | None]:
            nonlocal initial, choices, offsets, index
            if initial:
                initial = False
                return owner
            if not choices:
                evaluation.consume(bytes=96 * len(owner.factors))
                choices = tuple(self.providers(factor, owner.registrations) for factor in owner.factors)
                offsets = [0] * len(choices)
            while index >= 0:
                evaluation.consume(operations=1)
                provider = yield from choices[index].at(offsets[index])
                if provider is None:
                    offsets[index] = 0
                    index -= 1
                    if selected:
                        selected.pop()
                    continue
                offsets[index] += 1
                try:
                    if selected:
                        require_range(selected[-1].output_encoding, provider.input_encoding, evaluation)
                    elif owner.input_format is not None:
                        _require_input_format(owner.input_format, provider.input_encoding)
                    last = index + 1 == len(choices)
                    if last and owner.output_constraint is not None:
                        require_range(provider.output_encoding, owner.output_constraint, evaluation)
                except (MissingImplementation, PreconditionError) as error:
                    self.exclude(error, evaluation)
                    continue
                evaluation.consume(bytes=32)
                factor = WordFactor(owner.factors[index].source, provider)
                if last:
                    if all(
                        before.provider is after.provider
                        for before, after in zip(owner.factors, (*selected, factor), strict=True)
                    ):
                        continue
                    evaluation.consume(bytes=64 + 8 * len(choices))
                    return ComposedWords(
                        owner.schema,
                        (*selected, factor),
                        registrations=owner.registrations,
                        input_format=owner.input_format,
                        output_constraint=owner.output_constraint,
                    )
                evaluation.consume(bytes=8)
                selected.append(factor)
                index += 1
            return None

        evaluation.consume(bytes=96)
        result = _WordChoices(advance)
        self.composed[id(owner)] = result
        return result


def _require_input_format(expected: DefinitionKey, actual: ScalarEncoding) -> None:
    if expected != actual.format(INDEX_WORD_INPUT):
        raise MissingImplementation("Word value representations do not match the declared input interpretation.")


def _prepare_words[R](provider: WordSource, evaluation: Evaluation, accept: Callable[[WordSource, Evaluation], R]) -> R:
    try:
        return accept(provider, evaluation)
    except (MissingImplementation, PreconditionError) as error:
        error.raise_if_cleanup_failed()
        if not isinstance(provider, ComposedWords):
            raise
        preparation = _WordPreparation()
        preparation.exclude(error, evaluation)
        reason = str(error)
    choices = preparation.compositions(provider, evaluation)
    index = 1  # The retained provider has already been checked.
    while (candidate := evaluation.resolve(choices.at(index))) is not None:
        index += 1
        try:
            return accept(candidate, evaluation)
        except (MissingImplementation, PreconditionError) as error:
            preparation.exclude(error, evaluation)
            reason = str(error)
    failure = PreconditionError if preparation.unproven else MissingImplementation
    raise failure("No applicable word composition provider: " + reason)


FINITE_COMPOSITION = OptimizationContract(
    DefinitionKey("naughtynodes.words", "finite-composition"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping.preserve(WORD_FUNCTION),
    materializes=True,
)


FINITE_COMPOSITION_REQUIRES = (FiniteConfigurations.within(Scope.REACHABLE),)


def finite_composition(source: MachineIR, planner: Planner, checkers: Checkers) -> MachineIR:
    """Prepare finite factors using the host registry, retaining shared native composition nodes."""
    from naughtynodes.machine.operations import compose as compose_native

    schema = subsequential_schema(source.schema.input, symbols_of(source.schema.output))

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        if not isinstance(relation, ComposedWords):
            raise MissingImplementation("Finite word composition requires a declared factor DAG.")
        cache, shared = PlanCache(), dict[int, MachineIR]()
        for factor in factor_nodes(WordFactor(source, relation), evaluation, lambda factor: factor.source.reference):
            key = id(factor.source.reference)
            provider = factor.provider
            if not isinstance(provider, ComposedWords):
                shared[key] = prepare_finite(
                    factor.source, SUBSEQUENTIAL, planner, checkers, evaluation, cache, adapt=comparison_adapter
                )
                continue
            evaluation.consume(bytes=32)
            result = shared[id(provider.factors[0].source.reference)]
            for following in provider.factors[1:]:
                evaluation.consume(operations=1, bytes=32)
                result = compose_native(result, shared[id(following.source.reference)])
                evaluation.snapshot(result)
            shared[key] = result
        return evaluation.snapshot(shared[id(source.reference)])

    passes = Passes[MachineBody]()
    passes.register(Transformation(FINITE_COMPOSITION, execute, FINITE_COMPOSITION_REQUIRES), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            FINITE_COMPOSITION.definition,
            lambda s: validate_snapshot(s, source.context, schema),
            checkers=checkers,
        ),
        schema,
    )


def install_preparations(planner: Planner, checkers: Checkers) -> None:
    from naughtynodes.machine import unfold

    planner.register_preparation(
        unfold.OUTPUT_CONTRACT,
        partial(unfold.unfold_output, checkers=checkers),
        establishes=unfold.ESTABLISHES,
        provides=(SUBSEQUENTIAL,),
        requires=unfold.REQUIRES,
        supports=unfold.supports_output,
    )
    planner.register_preparation(
        FINITE_COMPOSITION,
        partial(finite_composition, planner=planner, checkers=checkers),
        provides=(SUBSEQUENTIAL,),
        requires=FINITE_COMPOSITION_REQUIRES,
        supports=lambda s: (
            s.schema.terminal == PIPELINE_FINAL
            and s.context.domain_size(s.schema.input) is not None
            and s.context.domain_size(symbols_of(s.schema.output)) is not None
        ),
    )


def _validate_native(schema: MachineSchema, value: NativeTransducer) -> None:
    if (
        schema.input.context.identity != value.context_id
        or schema.input.identity != value.domain_id
        or symbols_of(schema.output).identity != value.output_domain_id
    ):
        raise ContractError("Native word provider has different semantic domains.")


_NATIVE_WORDS = StorageContract(
    DefinitionKey("naughtynodes.words", "native-owner"),
    NativeTransducer,
    _validate_native,
    lambda source: tuple(
        Resident(("native", r.identity), r.states, r.transitions, r.bytes) for r in source.residents()
    ),
    Ownership.SHARED_NATIVE,
)


@dataclass(frozen=True, slots=True)
class NativeWords:
    owner: OwnedStorage[MachineSchema, NativeTransducer]

    @property
    def defined(self) -> bool:
        return True

    @property
    def schema(self) -> MachineSchema:
        return self.owner.binding

    @property
    def input_encoding(self) -> ScalarEncoding:
        size = self.schema.input.context.domain_size(self.schema.input)
        assert size is not None
        return ScalarEncoding(self.schema.input, 0, size - 1, interpretation=CANONICAL_SCALAR)

    @property
    def output_encoding(self) -> ScalarEncoding:
        domain = symbols_of(self.schema.output)
        size = domain.context.domain_size(domain)
        assert size is not None
        return ScalarEncoding(domain, 0, size - 1, interpretation=CANONICAL_SCALAR)

    def open(self, evaluation: Evaluation) -> WordStepper:
        self.owner.observe(evaluation)
        pending = [self.owner.payload]
        parts: list[WordSource] = []
        while pending:
            evaluation.consume(operations=1, bytes=16)
            node = pending.pop()
            if isinstance(node, TransducerComposition):
                pending.extend((node.right, node.left))
            else:
                assert isinstance(node, TransducerStorage)
                context = self.schema.input.context
                schema = subsequential_schema(
                    context.lookup_type(node.domain_id), context.lookup_type(node.output_domain_id)
                )
                parts.append(_FiniteWords(_NATIVE_WORDS.publish(schema, node, trusted_native=True)))
        return PipelineStepper(tuple(parts), evaluation)


@dataclass(frozen=True, slots=True)
class _FiniteWords(NativeWords):
    def open(self, evaluation: Evaluation) -> WordStepper:
        table = self.owner.payload
        assert isinstance(table, TransducerStorage)
        self.owner.observe(evaluation)
        return _FiniteStepper(table)


class _FiniteStepper:
    def __init__(self, storage: TransducerStorage) -> None:
        self.storage = storage
        self.state = storage.initial

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        with native_errors(evaluation):
            result = self.storage.step(self.state, event, limits(evaluation))
        charge(evaluation, result.usage)
        self.state = result.state
        return None if result.output is None else tuple(result.output)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        with native_errors(evaluation):
            result = self.storage.terminal(self.state, limits(evaluation))
        charge(evaluation, result.usage)
        return None if result.output is None else tuple(result.output)

    def close(self) -> None:
        pass


@dataclass(frozen=True, slots=True)
class _WordCost:
    # Affine estimates per input symbol and at EOF, composed over the definition DAG.
    growth: int
    terminal: int
    batch_rate: int
    batch_end: int
    step_rate: int
    step_end: int
    occurrences: int
    prefix: int | None
    identity: bool


def _native_cost(source: MachineIR, evaluation: Evaluation) -> _WordCost | None:
    if not source.reference.cached:
        return None  # Estimation must not materialize an unselected preparation.
    relation = evaluation.snapshot(source).body.relation
    if not isinstance(relation, TransducerRelation):
        return None
    storage = relation.storage

    def inspect(request: Evaluation) -> Generator[Request[object], object, _WordCost | None]:
        request.consume(bytes=32)
        pending = [(storage, False)]
        profiles: dict[int, _WordCost] = {}
        while pending:
            node, complete = pending.pop()
            if node.identity in profiles:
                continue
            request.consume(operations=1, bytes=32)
            if isinstance(node, TransducerComposition) and not complete:
                pending.extend(((node, True), (node.right, False), (node.left, False)))
                continue
            if isinstance(node, TransducerStorage):
                growth, terminal = node.max_emission_size, node.max_terminal_size
                width = source.context.domain_size(source.context.lookup_type(node.domain_id))
                assert width is not None
                slots = width * node.state_count
                missing = slots - node.transition_count
                # Uniform control/event coverage is a heuristic for early rejection,
                # not a claim about this word, reachable controls, or correctness.
                prefix = (slots + missing - 1) // missing if missing else None
                cost = _WordCost(
                    growth,
                    terminal,
                    2 + growth,
                    2 + terminal,
                    8 + 4 * growth,
                    4 + 4 * terminal,
                    1,
                    prefix,
                    node.identity_function,
                )
            else:
                assert isinstance(node, TransducerComposition)
                left, right = profiles[node.left.identity], profiles[node.right.identity]
                # Equal definition and an identity word function guarantee a repeated
                # cache key. Other definitions may reuse keys, but are not assumed to.
                reuse = node.left.identity == node.right.identity and left.identity
                prefixes = [p for p in (left.prefix, right.prefix if left.growth else None) if p is not None]
                cost = _WordCost(
                    left.growth * right.growth,
                    left.terminal * right.growth + right.terminal,
                    left.batch_rate + (0 if reuse else left.growth * right.batch_rate) + 5 + left.growth,
                    left.batch_end + (0 if reuse else left.terminal * right.batch_rate + right.batch_end) + 7,
                    left.step_rate + left.growth * right.step_rate,
                    left.step_end + left.terminal * right.step_rate + right.step_end,
                    left.occurrences + right.occurrences,
                    min(prefixes) if prefixes else None,
                    left.identity and right.identity,
                )
            bits = sum(
                v.bit_length()
                for v in (
                    cost.growth,
                    cost.terminal,
                    cost.batch_rate,
                    cost.batch_end,
                    cost.step_rate,
                    cost.step_end,
                    cost.occurrences,
                )
            )
            request.consume(operations=max(1, bits // 64), bytes=80 + (bits + 7) // 8)
            if bits > 4096:
                request.record(Diagnostic("unknown-cost", "Word expansion exceeds estimator precision."))
                return None
            profiles[node.identity] = cost
        result = profiles[storage.identity]
        request.record(
            Diagnostic(
                "word-cost",
                "Definition sharing and input coverage estimates",
                (
                    ("definitions", str(len(profiles))),
                    ("occurrences", str(result.occurrences)),
                    ("expected_prefix", str(result.prefix)),
                    ("identity_function", str(result.identity)),
                ),
            )
        )
        return result
        yield

    return evaluation.resolve(Request(("native-word-cost", storage.identity), inspect))


def batch_cost(
    _source: Subject[object], target: MachineIR, word: tuple[int, ...], _workload: Workload, evaluation: Evaluation
) -> CostEstimate:
    cost = _native_cost(target, evaluation)
    if cost is None:
        return CostEstimate()
    operations = len(word) * cost.batch_rate + cost.batch_end
    return CostEstimate(0, operations, 4 * operations)


def step_cost(
    _source: Subject[object], target: MachineIR, word: tuple[int, ...], _workload: Workload, evaluation: Evaluation
) -> CostEstimate:
    cost = _native_cost(target, evaluation)
    if cost is None:
        return CostEstimate()
    prefix = len(word) if cost.prefix is None else min(len(word), cost.prefix)
    return CostEstimate(
        64 * cost.occurrences,
        prefix * cost.step_rate + cost.step_end,
        128 * cost.occurrences + 8 * (prefix * cost.growth + cost.terminal),
    )


def _resolve(snapshot: Snapshot[object]) -> WordSource | None:
    if isinstance(snapshot.body, MachineBody):
        relation = snapshot.body.relation
        if isinstance(relation, TransducerRelation):
            return NativeWords(_NATIVE_WORDS.publish(relation.schema, relation.storage, trusted_native=True))
        if isinstance(relation, RegisterOutputRelation) and relation.evaluable:
            return RegisterWords(relation)
        if isinstance(relation, ComposedWords):
            return relation
    return None


WORD_STEPS = Capability(DefinitionKey("naughtynodes.words", "real-time-steps"), PureFunction(_resolve))


def _factor_correspondence(
    sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
) -> bool:
    if not isinstance(target.body, MachineBody) or not isinstance(target.body.relation, ComposedWords):
        return False
    factors = target.body.relation.factors
    evaluation.consume(operations=len(factors))
    return len(sources) == len(factors) and all(
        source is evaluation.snapshot(factor.source) for source, factor in zip(sources, factors, strict=True)
    )


def install_checkers(registry: Checkers) -> None:
    definition = DefinitionKey("naughtynodes.words", "register-functional")
    if not registry.contains(definition):
        registry.register(
            Checker(
                definition,
                Functional,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
                supports=lambda s: (
                    isinstance(s.body, MachineBody) and isinstance(s.body.relation, RegisterOutputRelation)
                ),
            ),
            trusted=True,
        )
    properties = (
        Functional,
        Sequential,
        *(p.within(scope) for p in (FiniteControl, FiniteConfigurations, Terminating) for scope in Scope),
    )
    for property_ in properties:
        definition = DefinitionKey("naughtynodes.words", f"compose-{property_.definition.name}.{property_.scope.name}")
        if registry.contains(definition):
            continue
        registry.register_derivation(
            Derivation(
                definition, property_, STAGE, (Premise(STAGE, (property_,)),), _factor_correspondence, repeated=True
            ),
            trusted=True,
        )

        def inspect(
            snapshot: Snapshot[object], evaluation: Evaluation, *, definition: DefinitionKey = definition
        ) -> Assessment | Derive:
            assert isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, ComposedWords)
            evaluation.consume(
                operations=len(snapshot.body.relation.factors), bytes=8 * len(snapshot.body.relation.factors)
            )
            sources = tuple(f.source for f in snapshot.body.relation.factors)
            target = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, sources, target)

        registry.register(
            Checker(
                definition,
                property_,
                STAGE,
                inspect,
                supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, ComposedWords),
            ),
            trusted=True,
        )


def kernels(
    capability: Capability[object, WordSource] = WORD_STEPS,
) -> Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]:
    from naughtynodes.machine.operations import TRANSDUCE

    definition = DefinitionKey("naughtynodes.words", "run-configs")

    def prepare(
        registry: Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None],
        snapshot: Snapshot[MachineBody],
        evaluation: Evaluation,
        accept: BindingCheck[MachineBody, tuple[int, ...], tuple[int, ...] | None],
    ) -> Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]:
        def check(
            provider: WordSource, request: Evaluation
        ) -> Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]:
            validate_source(provider, snapshot.body.schema)
            bound = bind_kernels(registry, definition, provider, request)
            accept(bound)
            return bound

        return capability.prepare(snapshot, evaluation, lambda p, e: _prepare_words(p, e, check))

    def open_(_snapshot: Snapshot[MachineBody], _evaluation: Evaluation) -> WordSession:
        raise ContractError("Word kernels must bind a provider before execution.")

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        result = open_(snapshot, evaluation).feed(word, final=True)
        assert not isinstance(result, Pending)
        return result

    result = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        TRANSDUCE,
        STAGE,
        result=INDEX_WORD_RESULT,
        inputs=INDEX_WORD_INPUT,
        prepare=prepare,
    )
    result.register(
        Kernel(
            definition,
            lambda _: True,
            run,
            stream=StreamKernel(open_),
        )
    )
    return result


def compose(
    left: MachineIR,
    right: MachineIR,
    capability: Capability[object, WordSource] = WORD_STEPS,
    *,
    input_encoding: ScalarEncoding | None = None,
    output_encoding: ScalarEncoding | None = None,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
) -> MachineIR:
    if planner is not None:
        capability = planner.providers.extend(STAGE, capability)
    if (
        left.context is not right.context
        or left.observation is None
        or right.observation is None
        or left.observation.meaning != WORD_FUNCTION
        or right.observation.meaning != WORD_FUNCTION
        or symbols_of(left.schema.output) != right.schema.input
    ):
        raise ContractError("Word composition requires matching observations and intermediate domains.")
    if (input_encoding is not None and input_encoding.domain != left.schema.input) or (
        output_encoding is not None and output_encoding.domain != symbols_of(right.schema.output)
    ):
        raise ContractError("Word composition codecs must belong to its input and output domains.")
    schema = pipeline_schema((left.schema, right.schema))
    registrations = tuple(
        entry if type(entry.resolve) is PureFunction else Capability(entry.definition, PureFunction(entry.resolve))
        for entry in capability.registrations
    )

    def build(
        lhs: Snapshot[MachineBody], rhs: Snapshot[MachineBody], evaluation: Evaluation
    ) -> tuple[WordSource, WordSource]:
        # Preparations retain each factor's declared config type. A change of
        # config semantics requires its own adapter before forming this pipeline.
        def select_left(a: WordSource, request: Evaluation) -> tuple[WordSource, WordSource]:
            validate_source(a, lhs.body.schema)
            if input_encoding is not None:
                _require_input_format(input_encoding.format(INDEX_WORD_INPUT), a.input_encoding)

            def select_right(b: WordSource, request: Evaluation) -> tuple[WordSource, WordSource]:
                validate_source(b, rhs.body.schema)
                require_range(a.output_encoding, b.input_encoding, request)
                if output_encoding is not None:
                    require_range(b.output_encoding, output_encoding, request)
                request.consume(operations=2, bytes=64)
                return a, b

            return capability.prepare(rhs, request, lambda b, e: _prepare_words(b, e, select_right))

        return capability.prepare(lhs, evaluation, lambda a, e: _prepare_words(a, e, select_left))

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        prepared: dict[tuple[object, object], tuple[WordSource, WordSource]] = {}

        def bind(lhs: Snapshot[MachineBody], rhs: Snapshot[MachineBody], request: Evaluation) -> bool:
            if rhs.body.schema != right.schema:
                return False
            pair = lhs.identity, rhs.identity
            if pair not in prepared:
                request.consume(bytes=64)
                prepared[pair] = build(lhs, rhs, request)
            return True

        dispatch = Kernels[MachineBody, Snapshot[MachineBody], tuple[WordSource, WordSource]](
            DefinitionKey("naughtynodes.words", "compose"), STAGE
        )
        dispatch.register(
            BinaryKernel(
                DefinitionKey("naughtynodes.words", "compose-steps"),
                lambda snapshot: snapshot.body.schema == left.schema,
                lambda lhs, rhs, _e: prepared[(lhs.identity, rhs.identity)],
                supports_argument=bind,
                capabilities=(capability,),
                right_capabilities=(capability,),
            )
        )
        a_source, b_source, selected = select_binary(
            left,
            right,
            dispatch,
            planner if planner is not None else Planner(),
            checkers if checkers is not None else default_checkers(),
            evaluation,
        )
        a, b = selected()
        relation = ComposedWords(
            schema,
            (WordFactor(a_source, a), WordFactor(b_source, b)),
            registrations=registrations,
            input_format=None if input_encoding is None else input_encoding.format(INDEX_WORD_INPUT),
            output_constraint=output_encoding,
        )
        return evaluation.snapshot(MachineIR.from_relation(relation))

    call = Call(
        left.context,
        OperationContract(DefinitionKey("naughtynodes.words", "compose"), (STAGE, STAGE), STAGE),
        (left.reference, right.reference),
        execute,
        lambda s: validate_snapshot(s, left.context, schema),
        observation=schema.observation,
    )
    return MachineIR(Ref.deferred(call), schema)
