"""Observation and correspondence contracts, independent of models and IR stages."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import (
    ContextMismatch,
    ContractError,
    Diagnostic,
    DiagnosticError,
    MissingImplementation,
)
from naughtynodes.foundation.ir import Attribute, AttributeKey, Attributes, attribute_key, validate_attribute
from naughtynodes.foundation.registry import DefinitionKey

if TYPE_CHECKING:
    from naughtynodes.foundation.evaluation import Evaluation

IDENTITY = DefinitionKey("naughtynodes", "identity-correspondence")
type MappingKey = DefinitionKey | tuple[DefinitionKey, ...]


def _keys(key: MappingKey) -> tuple[DefinitionKey, ...]:
    if isinstance(key, DefinitionKey):
        return () if key == IDENTITY else (key,)
    if type(key) is not tuple or len(key) < 2 or any(k == IDENTITY for k in key):
        raise ContractError("A composed correspondence declares at least two nonidentity definitions in order.")
    return key


@dataclass(frozen=True, slots=True)
class Observation:
    """A query's semantic domain and result; representation encodings are separate."""

    meaning: DefinitionKey
    input: Type[object]
    result: Type[object]
    parameters: Attributes = field(default=(), compare=False)
    parameters_key: AttributeKey = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.input.context is not self.result.context:
            raise ContextMismatch("Observation domains must share a context.")
        object.__setattr__(self, "parameters_key", attribute_key(self.parameters))
        if len({key for key, _ in self.parameters}) != len(self.parameters):
            raise ContractError("Observation parameters must have unique names.")


@runtime_checkable
class Observable(Protocol):
    @property
    def observation(self) -> Observation | None: ...


def observation_of(value: object) -> Observation | None:
    return value.observation if isinstance(value, Observable) else None


@dataclass(frozen=True, slots=True)
class InputWindow:
    """Query-local coordinates; a batch has no intermediate committed boundary."""

    previous: int
    received: int
    committed: int | None
    terminal: bool


@dataclass(frozen=True, slots=True)
class QueryContract:
    """Result/input consistency, separate from membership of a result value domain."""

    extent: Callable[[object, Evaluation], int]
    validate: Callable[[object, InputWindow, Evaluation], None]

    def open(self, evaluation: Evaluation) -> QueryValidation:
        evaluation.consume(bytes=32)
        return QueryValidation(self)


class QueryValidation:
    def __init__(self, contract: QueryContract) -> None:
        self.contract = contract
        self.received = 0
        self.committed = 0

    def receive(self, argument: object, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        size = self.contract.extent(argument, evaluation)
        if type(size) is not int or size < 0:
            raise ContractError("Query input extent must be a nonnegative integer.")
        self.received += size

    def publish(self, value: object, position: int | None, terminal: bool, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        end = self.received if position is None else position
        if type(end) is not int or not self.committed <= end <= self.received:
            raise ContractError("Result committed boundary is outside the received input window.")
        if not isinstance(value, Pending):
            self.contract.validate(value, InputWindow(self.committed, self.received, position, terminal), evaluation)
        self.committed = end


@dataclass(frozen=True, slots=True, eq=False)
class _ValuePair:
    left: object
    right: object

    def __hash__(self) -> int:
        return hash((id(self.left), id(self.right)))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ValuePair) and self.left is other.left and self.right is other.right


def equal_values(left: object, right: object, evaluation: Evaluation) -> bool:
    """Strict, budgeted equality of immutable value records; opaque results supply their own comparison."""
    from naughtynodes.foundation.storage import require_immutable

    # A dataclass's fields describe its whole value only after its publication
    # boundary has been checked, including inherited storage and metadata.
    try:
        require_immutable(left, evaluation)
        require_immutable(right, evaluation)
    except ContractError as error:
        raise MissingImplementation(
            "Opaque observation results need an explicit budgeted equality operation."
        ) from error
    evaluation.consume(bytes=16)
    pending = [(_ValuePair(left, right), False)]
    completed: set[_ValuePair] = set()
    active: set[_ValuePair] = set()
    while pending:
        evaluation.consume(operations=1)
        pair, ready = pending.pop()
        if pair in completed:
            continue
        if ready:
            active.remove(pair)
            completed.add(pair)
            continue
        if pair in active:
            raise ContractError("Immutable observation values cannot contain a cycle.")
        a, b = pair.left, pair.right
        if type(a) is not type(b):
            return False
        if isinstance(a, Type):
            if a != b:
                return False
        elif a is None or type(a) in (bool, float):
            if a != b:
                return False
        elif type(a) is int:
            other = cast(int, b)
            evaluation.consume(operations=max(1, (max(a.bit_length(), other.bit_length()) + 31) // 32))
            if a != other:
                return False
        elif type(a) in (str, bytes):
            a = cast(str | bytes, a)
            other = cast(str | bytes, b)
            evaluation.consume(operations=1 + min(len(a), len(other)))
            if a != other:
                return False
        elif type(a) is tuple:
            lhs, rhs = cast(tuple[object, ...], a), cast(tuple[object, ...], b)
            if len(lhs) != len(rhs):
                return False
            evaluation.consume(bytes=48)
            active.add(pair)
            pending.append((pair, True))
            for x, y in zip(lhs, rhs, strict=True):
                evaluation.consume(operations=1, bytes=16)
                pending.append((_ValuePair(x, y), False))
            continue
        elif is_dataclass(a) and not isinstance(a, type) and getattr(a, "__dataclass_params__").frozen:
            evaluation.consume(bytes=48)
            active.add(pair)
            pending.append((pair, True))
            for member in fields(a):
                if member.compare:
                    evaluation.consume(operations=1, bytes=16)
                    pending.append((_ValuePair(getattr(a, member.name), getattr(b, member.name)), False))
            continue
        else:
            raise MissingImplementation("Opaque observation results need an explicit budgeted equality operation.")
        evaluation.consume(bytes=32)
        completed.add(pair)
    return True


@dataclass(frozen=True, slots=True)
class ResultContract:
    """Executable validation of one value representation, bound to a semantic result domain."""

    # Nominal representation identity; callbacks and Python classes do not establish compatibility.
    definition: DefinitionKey
    validate: Callable[[Type[object], object, Evaluation], None]
    query: QueryContract | None = None
    # Semantic equality may depend on the nominal result domain (e.g. symbol aliases).
    # Without a model-specific procedure, immutable value records compare structurally.
    equal: Callable[[Type[object], object, object, Evaluation], bool] | None = None

    def check(self, domain: Type[object], value: object, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        try:
            self.validate(domain, value, evaluation)
        except ContractError as error:
            diagnostic = error.diagnostic.with_context(
                result_contract=str(self.definition), domain=str(domain.definition)
            )
            raise type(error)(str(error), diagnostic=diagnostic) from error

    def compare(self, domain: Type[object], left: object, right: object, evaluation: Evaluation) -> bool:
        self.check(domain, left, evaluation)
        self.check(domain, right, evaluation)
        result = (
            equal_values(left, right, evaluation) if self.equal is None else self.equal(domain, left, right, evaluation)
        )
        if type(result) is not bool:
            raise ContractError("Observation equality must return a Boolean decision.")
        return result

    def check_query(self, argument: object, value: object, evaluation: Evaluation) -> None:
        if self.query is not None:
            validation = self.query.open(evaluation)
            validation.receive(argument, evaluation)
            validation.publish(value, None, True, evaluation)


@dataclass(frozen=True, slots=True)
class SymbolPermutation:
    """Explicit bijection of finite symbol indices, never inferred from a callback."""

    images: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.images) is not tuple
            or any(type(i) is not int or not 0 <= i < len(self.images) for i in self.images)
            or len(set(self.images)) != len(self.images)
        ):
            raise ContractError("A symbol permutation must be a total finite bijection.")

    def validate(self, source: Type[object], target: Type[object], evaluation: Evaluation) -> None:
        evaluation.consume(operations=1 + len(self.images))
        if (
            source.context is not target.context
            or source.context.domain_size(source) != len(self.images)
            or target.context.domain_size(target) != len(self.images)
        ):
            raise ContractError("Symbol bijection does not cover both declared finite domains.")

    def inverse(self, evaluation: Evaluation) -> SymbolPermutation:
        evaluation.consume(operations=2 * len(self.images), bytes=24 * len(self.images))
        values = [0] * len(self.images)
        for source, target in enumerate(self.images):
            values[target] = source
        return SymbolPermutation(tuple(values))

    def then(self, other: SymbolPermutation, evaluation: Evaluation) -> SymbolPermutation:
        if len(self.images) != len(other.images):
            raise ContractError("Symbol bijections have disconnected cardinalities.")
        evaluation.consume(operations=3 * len(self.images), bytes=24 * len(self.images))
        return SymbolPermutation(tuple(other.images[i] for i in self.images))

    def word(self, value: object, evaluation: Evaluation) -> tuple[int, ...] | None:
        if value is None:
            return None
        if type(value) is not tuple:
            raise ContractError("Symbol bijections require immutable index words.")
        result: list[int] = []
        for index in cast(tuple[object, ...], value):
            evaluation.consume(operations=1)
            if type(index) is not int or not 0 <= index < len(self.images):
                raise ContractError("Word symbol is outside the bijection domain.")
            evaluation.consume(bytes=8)
            result.append(self.images[index])
        evaluation.consume(bytes=8 * len(result))
        return tuple(result)


@dataclass(frozen=True, slots=True)
class Correspondence:
    """A result conversion using provenance from the matching input conversion."""

    definition: MappingKey
    source: Type[object]
    target: Type[object]
    # Conversions charge work and allocations incrementally, including failed
    # validation. They share the query's request, just like stage-local kernels.
    convert: Callable[[object, Attribute, Evaluation], object]
    accepts: DefinitionKey = field(kw_only=True)
    result: ResultContract = field(kw_only=True)
    # Prefix-safe observers may convert each committed chunk independently.
    # Other observers must explicitly retain their own continuation state.
    prefix_safe: bool = False
    stream: Callable[[Evaluation], ResultContinuation] | None = None
    permutation: SymbolPermutation | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not _keys(self.definition):
            raise ContractError("Identity correspondence is intrinsic and cannot be redefined.")
        if self.source.context is not self.target.context:
            raise ContractError("Cross-context correspondences require an explicit context import first.")
        if self.prefix_safe and self.stream is not None:
            raise ContractError("Choose a prefix-safe result observer or a stateful continuation.")

    def apply(self, value: object, provenance: Attribute, evaluation: Evaluation) -> object:
        converted = self.convert(value, provenance, evaluation)
        self.result.check(self.target, converted, evaluation)
        return converted


@dataclass(frozen=True, slots=True)
class AdaptedInput:
    value: object
    provenance: Attribute = None


@dataclass(frozen=True, slots=True)
class Pending:
    """No observable result is available yet; this is distinct from semantic rejection."""


PENDING = Pending()


class Continuation[A, R](Protocol):
    """A sequence query; position is the absolute committed input boundary."""

    @property
    def closed(self) -> bool: ...

    @property
    def position(self) -> int: ...

    @property
    def pending_size(self) -> int: ...

    def feed(self, value: A, *, final: bool = False) -> R | Pending: ...

    def close(self) -> None: ...


class InputContinuation(Protocol):
    """Mutable request-local conversion, independent of immutable correspondence definitions."""

    @property
    def pending_size(self) -> int: ...

    def prepare(self, value: object, final: bool, evaluation: Evaluation) -> AdaptedInput: ...

    def release(self, position: int, evaluation: Evaluation) -> int:
        """Map a committed target boundary and release the corresponding source prefix."""
        ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ObservedChunk:
    value: object
    # Absolute boundary in the forward binding's target-input coordinates. Its matching
    # input continuation maps this boundary back only after observation succeeds.
    position: int
    terminal: bool = False


class ResultContinuation(Protocol):
    def observe(
        self, value: object, provenance: Attribute, position: int, final: bool, evaluation: Evaluation, /
    ) -> ObservedChunk:
        """Observe a chunk (possibly Pending), retaining unfinished results and provenance as needed."""
        ...

    def close(self) -> None: ...


def validate_adapted_input(result: object, evaluation: Evaluation) -> AdaptedInput:
    if not isinstance(result, AdaptedInput):
        raise ContractError("Input conversion must return its value and request-local provenance.")
    validate_attribute(result.provenance, evaluation)
    return result


@dataclass(frozen=True, slots=True)
class InputCorrespondence:
    definition: MappingKey
    source: Type[object]
    target: Type[object]
    apply: Callable[[object, Evaluation], AdaptedInput]
    accepts: DefinitionKey = field(kw_only=True)
    produces: DefinitionKey = field(kw_only=True)
    stream: Callable[[Evaluation], InputContinuation] | None = None
    restore_position: Callable[[int, Attribute, Evaluation], int | None] | None = None
    permutation: SymbolPermutation | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not _keys(self.definition) or self.source.context is not self.target.context:
            raise ContractError("An input correspondence needs a nonidentity definition in one context.")

    def prepare(self, value: object, evaluation: Evaluation) -> AdaptedInput:
        return validate_adapted_input(self.apply(value, evaluation), evaluation)

    def observe_failure(self, diagnostic: Diagnostic, provenance: Attribute, evaluation: Evaluation) -> Diagnostic:
        """Restore an exact input position, retaining the innermost coordinate and original failure."""
        details = dict(diagnostic.details)
        position = details.pop("position", None)
        if position is None:
            return diagnostic
        details.setdefault("internal_position", position)
        details.setdefault("internal_domain", str(self.target.definition))
        details.setdefault("internal_domain_id", str(self.target.identity))
        details["position_domain"] = str(self.source.definition)
        details["position_domain_id"] = str(self.source.identity)
        details["position_mapping"] = "unavailable"
        try:
            evaluation.consume(operations=1)
            restored = (
                None if self.restore_position is None else self.restore_position(int(position), provenance, evaluation)
            )
            if restored is not None:
                if type(restored) is not int or restored < 0:
                    raise ContractError("Diagnostic input positions must be nonnegative integers or unknown.")
                details["position"] = str(restored)
                details["position_mapping"] = "exact"
        except Exception as error:
            # Diagnostic restoration must never replace the kernel failure, including exhausted requests.
            details["position_mapping_failure"] = type(error).__name__
        return replace(diagnostic, details=tuple(details.items()))


@dataclass(frozen=True, slots=True)
class QueryInterpretation:
    """Explicit interpretation of the source observer, e.g. existential substring acceptance."""

    definition: DefinitionKey
    apply: Callable[[Callable[[object], object], object, Evaluation], object]

    def __post_init__(self) -> None:
        if self.definition == IDENTITY:
            raise ContractError("Identity observation cannot be redefined.")


@dataclass(frozen=True, slots=True)
class SemanticMapping:
    """A declaration of admissible observations, not a proof of an implementation."""

    sources: frozenset[DefinitionKey]
    target: DefinitionKey | None = None
    input_map: MappingKey = IDENTITY
    result_map: MappingKey = IDENTITY
    requires: frozenset[DefinitionKey] = frozenset()
    reference_query: DefinitionKey = IDENTITY
    result_observer: MappingKey | None = None

    def __post_init__(self) -> None:
        if not self.sources or type(self.sources) is not frozenset or type(self.requires) is not frozenset:
            raise ContractError("A semantic mapping needs immutable, nonempty source observation declarations.")
        _keys(self.input_map)
        _keys(self.result_map)
        if self.result_observer is not None and not _keys(self.result_observer):
            raise ContractError("Identity result observation is intrinsic.")

    @classmethod
    def preserve(cls, *meanings: DefinitionKey) -> SemanticMapping:
        return cls(frozenset(meanings))

    def accepts(self, source: Observation | None) -> bool:
        return source is not None and source.meaning in self.sources

    def bind(
        self,
        source: Observation,
        target: Observation,
        *,
        inputs: InputCorrespondence | None = None,
        results: Correspondence | None = None,
        query: QueryInterpretation | None = None,
        observer: Correspondence | None = None,
    ) -> SemanticBinding:
        return SemanticBinding(self, source, target, inputs, results, query, observer)


@dataclass(frozen=True, slots=True)
class SemanticBinding:
    mapping: SemanticMapping
    source: Observation
    target: Observation
    inputs: InputCorrespondence | None = None
    results: Correspondence | None = None
    query: QueryInterpretation | None = None
    observer: Correspondence | None = None
    # Retain grouping as well as atomic boundaries: a nested composition can
    # have its own prerequisites on its source, beyond those of its parts.
    parts: tuple[SemanticBinding, ...] = field(default=(), kw_only=True)
    conditional: bool = field(init=False)
    executable: bool = field(init=False)
    streamable: bool = field(init=False)

    def __post_init__(self) -> None:
        mapping, source, target = self.mapping, self.source, self.target
        if type(self.parts) is not tuple:
            raise ContractError("Composed binding boundaries must be immutable.")
        object.__setattr__(self, "conditional", bool(mapping.requires) or any(part.conditional for part in self.parts))
        if self.parts:
            current = source
            for part in self.parts:
                if part.source != current:
                    raise ContractError("Composed bindings require a connected sequence of boundaries.")
                current = part.target
            if current != target:
                raise ContractError("Composed bindings must reach their declared target.")
            reversible = all(p.results is None or p.observer is not None for p in self.parts)
            for key, parts in (
                (mapping.input_map, tuple(p.mapping.input_map for p in self.parts)),
                (mapping.result_map, tuple(p.mapping.result_map for p in self.parts)),
                (
                    mapping.result_observer,
                    tuple(p.mapping.result_observer for p in reversed(self.parts)) if reversible else (),
                ),
                (mapping.reference_query, tuple(p.mapping.reference_query for p in self.parts)),
            ):
                if (() if key is None else _keys(key)) != tuple(
                    item for keys in parts if keys is not None for item in _keys(keys)
                ):
                    raise ContractError("Composed binding definitions disagree with their atomic boundaries.")
        if self.inputs is not None and not isinstance(cast(object, self.inputs), InputCorrespondence):
            raise ContractError("Input mappings must return request-local provenance through InputCorrespondence.")
        if any(
            item is not None and not isinstance(cast(object, item), Correspondence)
            for item in (self.results, self.observer)
        ):
            raise ContractError(
                "Result mappings and observers require provenance-aware Correspondence implementations."
            )
        if source.input.context is not target.input.context:
            raise ContractError("Semantic mappings cannot silently change context.")
        if not mapping.accepts(source) or target.meaning != (mapping.target or source.meaning):
            raise ContractError("Transformation does not preserve its declared observation semantics.")
        if mapping.target is None and source.parameters_key != target.parameters_key:
            raise ContractError("Observation parameters require an explicit semantic mapping.")
        if mapping.reference_query == IDENTITY:
            if self.query is not None:
                raise ContractError("Identity observation cannot install a different reference query.")
        elif self.query is None or self.query.definition != mapping.reference_query:
            raise ContractError("The semantic mapping needs its declared reference query interpretation.")
        for key, correspondence, origin, destination in (
            (mapping.input_map, self.inputs, source.input, target.input),
            (mapping.result_map, self.results, source.result, target.result),
        ):
            if key == IDENTITY:
                if correspondence is not None or origin != destination:
                    raise ContractError("Identity correspondence requires identical semantic domains.")
            elif (
                correspondence is None
                or correspondence.definition != key
                or correspondence.source != origin
                or correspondence.target != destination
            ):
                raise ContractError("A nonidentity mapping requires the declared, domain-bound correspondence.")
        observer = self.observer
        if mapping.result_observer is None:
            if observer is not None:
                raise ContractError("Result observation must be declared by the semantic mapping.")
        elif (
            observer is None
            or observer.definition != mapping.result_observer
            or observer.source != target.result
            or observer.target != source.result
        ):
            raise ContractError("Result observation must map target results to the source result domain.")
        if (
            self.results is not None
            and observer is not None
            and (
                self.results.accepts != observer.result.definition or self.results.result.definition != observer.accepts
            )
        ):
            raise ContractError("Forward results and their observer have disconnected value representations.")

        # Suitability is immutable declaration metadata. Combine direct children
        # once; walking a shared composition as a tree can expand exponentially.
        # A reverse observer must be explicit, never inferred from a forward map.
        executable = (
            mapping.reference_query == IDENTITY
            and source.parameters_key == target.parameters_key
            and (source.meaning == target.meaning or (mapping.target is not None and observer is not None))
            and (mapping.result_map == IDENTITY or observer is not None)
            and all(part.executable for part in self.parts)
        )
        streamable = executable and (
            all(part.streamable for part in self.parts)
            if self.parts
            else (
                (self.inputs is None or self.inputs.stream is not None)
                and (observer is None or observer.prefix_safe or observer.stream is not None)
            )
        )
        object.__setattr__(self, "executable", executable)
        object.__setattr__(self, "streamable", streamable)

    def prepare_input(self, value: object, evaluation: Evaluation) -> AdaptedInput:
        if not self.executable:
            raise ContractError("This correspondence cannot execute the original observation.")
        evaluation.consume(operations=1)
        return AdaptedInput(value) if self.inputs is None else self.inputs.prepare(value, evaluation)

    def observe_result(self, value: object, provenance: Attribute, evaluation: Evaluation) -> object:
        if not self.executable:
            raise ContractError("This correspondence cannot restore the original observation.")
        evaluation.consume(operations=1)
        return value if self.observer is None else self.observer.apply(value, provenance, evaluation)


def binding_steps(bindings: tuple[SemanticBinding, ...], evaluation: Evaluation) -> tuple[SemanticBinding, ...]:
    """Expose the same observation boundaries for separate and composed routes."""
    if not any(binding.parts for binding in bindings):
        return bindings
    evaluation.consume(bytes=8 * len(bindings))
    pending = list(reversed(bindings))
    result: list[SemanticBinding] = []
    while pending:
        evaluation.consume(operations=1)
        binding = pending.pop()
        if binding.parts:
            evaluation.consume(bytes=8 * len(binding.parts))
            pending.extend(reversed(binding.parts))
        else:
            evaluation.consume(bytes=8)
            result.append(binding)
    return tuple(result)


def observe_failure(
    error: DiagnosticError,
    bindings: tuple[SemanticBinding, ...],
    provenance: tuple[Attribute, ...],
    evaluation: Evaluation,
) -> None:
    """Walk only completed input correspondences, before request-local traces are released."""
    for binding, trace in zip(reversed(bindings), reversed(provenance), strict=True):
        if binding.inputs is not None:
            error.diagnostic = binding.inputs.observe_failure(error.diagnostic, trace, evaluation)
    evaluation.record(error.diagnostic)


def compose_bindings(
    mapping: SemanticMapping,
    source: Observation,
    target: Observation,
    bindings: tuple[SemanticBinding, ...],
    evaluation: Evaluation,
) -> SemanticBinding:
    """Bind a whole route to its declared ordered correspondences, without inventing inverses.

    A changed reference query may precede encodings. Moving a query interpretation
    through an encoding needs an explicit adapter and is deliberately not inferred.
    Intermediate obligations belong to their Calls, not to the original snapshot.
    """
    components = bindings
    bindings = binding_steps(bindings, evaluation)
    current = source
    query: QueryInterpretation | None = None
    encoded = False
    for binding in bindings:
        evaluation.consume(operations=1, bytes=8)
        if binding.source != current:
            raise ContractError("Observation route has disconnected domains or parameters.")
        if binding.query is not None:
            if query is not None or encoded:
                raise ContractError("Reference query composition across encodings requires an explicit adapter.")
            query = binding.query
        encoded |= binding.inputs is not None or binding.results is not None
        current = binding.target
    if current != target:
        raise ContractError("Observation route does not reach the declared target.")

    def combined_key(keys: tuple[MappingKey, ...]) -> MappingKey:
        flattened = tuple(key for part in keys for key in _keys(part))
        return flattened[0] if len(flattened) == 1 else flattened

    def traces(provenance: Attribute) -> tuple[Attribute, ...]:
        if all(binding.inputs is None for binding in bindings):
            return (None,) * len(bindings)
        if not isinstance(provenance, tuple) or len(provenance) != len(bindings):
            raise ContractError("Composed observation requires the matching input provenance.")
        return provenance

    def prepare(value: object, request: Evaluation) -> AdaptedInput:
        provenance: list[Attribute] = []
        try:
            for binding in bindings:
                request.consume(operations=1, bytes=8)
                converted = AdaptedInput(value) if binding.inputs is None else binding.inputs.prepare(value, request)
                value = converted.value
                provenance.append(converted.provenance)
        except DiagnosticError as error:
            observe_failure(error, bindings[: len(provenance)], tuple(provenance), request)
            raise
        return AdaptedInput(value, tuple(provenance))

    def restore_position(position: int, provenance: Attribute, request: Evaluation) -> int | None:
        for binding, trace in zip(reversed(bindings), reversed(traces(provenance)), strict=True):
            part = binding.inputs
            if part is not None:
                request.consume(operations=1)
                if part.restore_position is None:
                    return None
                restored = part.restore_position(position, trace, request)
                if restored is None:
                    return None
                if type(restored) is not int or restored < 0:
                    raise ContractError("Diagnostic input positions must be nonnegative integers or unknown.")
                position = restored
        return position

    def combine(reverse: bool) -> Correspondence | None:
        ordered = tuple(reversed(tuple(enumerate(bindings)))) if reverse else tuple(enumerate(bindings))
        parts = tuple((i, b.observer if reverse else b.results) for i, b in ordered)
        present = tuple((i, part) for i, part in parts if part is not None)
        if not present:
            return None
        for (_, left), (_, right) in zip(present, present[1:]):
            if left.result.definition != right.accepts:
                raise ContractError("Result correspondences have disconnected value representations.")

        def apply(value: object, provenance: Attribute, request: Evaluation) -> object:
            associated = traces(provenance)
            for position, (index, part) in enumerate(present):
                request.consume(operations=1)
                # The composed boundary checks the final value; intermediate boundaries
                # must still validate before passing it to the next conversion.
                convert = part.convert if position == len(present) - 1 else part.apply
                value = convert(value, associated[index], request)
            return value

        return Correspondence(
            combined_key(tuple(part.definition for _, part in present)),
            present[0][1].source,
            present[-1][1].target,
            apply,
            accepts=present[0][1].accepts,
            result=present[-1][1].result,
            prefix_safe=all(part.prefix_safe for _, part in present),
            permutation=permutation(tuple(part.permutation for _, part in present)),
        )

    def permutation(parts: tuple[SymbolPermutation | None, ...]) -> SymbolPermutation | None:
        result: SymbolPermutation | None = None
        for part in parts:
            if part is None:
                return None
            result = part if result is None else result.then(part, evaluation)
        return result

    inputs = tuple(b.inputs for b in bindings if b.inputs is not None)
    for left, right in zip(inputs, inputs[1:]):
        if left.produces != right.accepts:
            raise ContractError("Input correspondences have disconnected value representations.")
    reversible = all(binding.results is None or binding.observer is not None for binding in bindings)
    binding = mapping.bind(
        source,
        target,
        inputs=InputCorrespondence(
            combined_key(tuple(part.definition for part in inputs)),
            source.input,
            target.input,
            prepare,
            accepts=inputs[0].accepts,
            produces=inputs[-1].produces,
            restore_position=restore_position,
            permutation=permutation(tuple(part.permutation for part in inputs)),
        )
        if inputs
        else None,
        results=combine(False),
        query=query,
        observer=combine(True) if reversible else None,
    )
    return replace(binding, parts=components)


@dataclass(frozen=True, slots=True)
class ObservationMismatch:
    input: object
    expected: object
    actual: object


@dataclass(frozen=True, slots=True)
class SampleComparison:
    """A finite comparison report. It never constitutes property Evidence."""

    checked: int
    mismatch: ObservationMismatch | None


def compare_observations(
    binding: SemanticBinding,
    inputs: Iterable[Attribute],
    source: Callable[[object], object],
    target: Callable[[object], object],
    *,
    source_result: ResultContract,
    target_result: ResultContract | None = None,
    limit: int = 256,
    evaluation: Evaluation | None = None,
) -> SampleComparison:
    """Observers implement the queries declared in the binding, including query modes."""
    if limit < 0:
        raise ContractError("A sample limit must be nonnegative.")
    if evaluation is None:
        from naughtynodes.foundation.evaluation import Evaluation

        evaluation = Evaluation()
    checked = 0
    target_result = target_result or (source_result if binding.results is None else binding.results.result)
    steps = binding_steps((binding,), evaluation)
    representation = source_result.definition
    for part in steps:
        evaluation.consume(operations=1)
        if part.results is not None:
            if part.results.accepts != representation:
                raise ContractError("Observation comparison has disconnected result representations.")
            representation = part.results.result.definition
    if representation != target_result.definition:
        raise ContractError("Observation comparison requires a result representation correspondence.")
    if binding.observer is not None:
        for part in reversed(steps):
            if part.observer is not None:
                if part.observer.accepts != representation:
                    raise ContractError("Result observer has disconnected value representations.")
                representation = part.observer.result.definition
        if representation != source_result.definition:
            raise ContractError("Result observer does not restore the source representation.")
    iterator = iter(inputs)
    while checked < limit:
        try:
            value = next(iterator)
        except StopIteration:
            break
        evaluation.consume(operations=1)
        arguments: list[object] = [value]
        traces: list[Attribute] = []
        for part in steps:
            evaluation.consume(operations=1, bytes=16)
            prepared = (
                AdaptedInput(arguments[-1]) if part.inputs is None else part.inputs.prepare(arguments[-1], evaluation)
            )
            arguments.append(prepared.value)
            traces.append(prepared.provenance)
        observed = source(value) if binding.query is None else binding.query.apply(source, value, evaluation)
        source_result.check(binding.source.result, observed, evaluation)
        source_result.check_query(value, observed, evaluation)
        expected, result = observed, source_result
        for part, trace, argument in zip(steps, traces, arguments[1:], strict=True):
            if part.results is not None:
                expected = part.results.apply(expected, trace, evaluation)
                result = part.results.result
            result.check_query(argument, expected, evaluation)
        actual = target(arguments[-1])
        checked += 1
        equal = target_result.compare(binding.target.result, expected, actual, evaluation)
        target_result.check_query(arguments[-1], actual, evaluation)
        if not equal:
            return SampleComparison(checked, ObservationMismatch(value, expected, actual))
        if binding.observer is not None:
            restored, result = actual, target_result
            for part, trace, argument in zip(reversed(steps), reversed(traces), reversed(arguments[:-1]), strict=True):
                if part.observer is not None:
                    restored = part.observer.apply(restored, trace, evaluation)
                    result = part.observer.result
                result.check_query(argument, restored, evaluation)
            if not source_result.compare(binding.source.result, restored, observed, evaluation):
                return SampleComparison(checked, ObservationMismatch(value, observed, restored))
    return SampleComparison(checked, None)
