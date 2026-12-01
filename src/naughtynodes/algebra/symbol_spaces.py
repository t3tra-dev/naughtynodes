"""Input domains and their scalar representations; enumeration is an independent capability."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Protocol

from naughtynodes.foundation.context import Context, Type, default_context
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey

# Finite domains use their Context's ordered indices; scalar value domains use
# their intrinsic values. An opaque domain's provider explicitly declares which
# interpretation it implements. Alternative numberings need distinct keys.
CANONICAL_SCALAR = DefinitionKey("naughtynodes.scalar", "canonical")


def _integer_bounds(domain: Type[object]) -> tuple[int | None, int | None]:
    if domain.python_type is not int or domain.parameters:
        raise ContractError("Expected an integer event domain.")
    parts = domain.definition.name.split(":")
    if len(parts) != 2:
        raise ContractError("Invalid integer event domain definition.")
    try:
        low, high = (None if part == "*" else int(part, 16) for part in parts)
    except ValueError as error:
        raise ContractError("Invalid integer domain bound.") from error
    if ":".join("*" if bound is None else hex(bound) for bound in (low, high)) != domain.definition.name:
        raise ContractError("Integer event bounds require canonical definitions.")
    if low is not None and high is not None and low > high:
        raise ContractError("Integer domain bounds are reversed.")
    return low, high


def _intrinsic_bounds(domain: Type[object]) -> tuple[int | None, int | None] | None:
    size = domain.context.domain_size(domain)
    if size is not None:
        return 0, size - 1
    if domain.definition.namespace == "naughtynodes.integer-events":
        return _integer_bounds(domain)
    return None


@dataclass(frozen=True, slots=True, init=False)
class FiniteSymbols[S: Hashable]:
    symbols: tuple[S, ...]
    type: Type[S]

    def __init__(self, symbols: Iterable[S], *, context: Context | None = None) -> None:
        values = tuple(symbols)
        owner = context or default_context()
        element_type = type(values[0]) if values else None
        object.__setattr__(self, "symbols", values)
        object.__setattr__(self, "type", owner.domain_type(len(values), element_type, values=values))

    @property
    def context(self) -> Context:
        return self.type.context

    def index(self, symbol: S) -> int:
        index = self.context.domain_index(self.type, symbol)
        if index is None:
            message = f"Symbol is outside this domain: {symbol!r}"
            raise ContractError(message, diagnostic=Diagnostic("input-domain", message))
        return index

    @property
    def encoding(self) -> ScalarEncoding:
        return ScalarEncoding(self.type, 0, len(self.symbols) - 1, interpretation=CANONICAL_SCALAR)

    def encode(self, symbol: S, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1, bytes=8)
        return self.index(symbol)

    def decode(self, value: int, evaluation: Evaluation) -> S:
        evaluation.consume(operations=1, bytes=8)
        if not self.encoding.contains(value):
            raise ContractError("Output is outside the finite symbol domain.")
        return self.symbols[value]


class ScalarKind(Enum):
    INTEGER = auto()
    BOOLEAN = auto()


@dataclass(frozen=True, slots=True)
class ScalarEncoding:
    """A nominal domain, an interpretation of values, and independent range restrictions.

    Equal interpretation keys promise equal meanings for every represented value
    in this domain. Bounds constrain values; they never identify a numbering.
    """

    domain: Type[object]
    minimum: int | None = None
    maximum: int | None = None
    kind: ScalarKind = ScalarKind.INTEGER
    interpretation: DefinitionKey = field(kw_only=True)

    def __post_init__(self) -> None:
        if type(self.kind) is not ScalarKind:
            raise ContractError("Scalar representations need a declared value kind.")
        if type(self.interpretation) is not DefinitionKey:
            raise ContractError("Scalar interpretation needs an explicit nominal definition.")
        if any(v is not None and type(v) is not int for v in (self.minimum, self.maximum)):
            raise ContractError("Scalar bounds must be integers.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            # Empty finite alphabets have no represented input values.
            if self.domain.context.domain_size(self.domain) != 0:
                raise ContractError("Scalar input bounds are reversed.")
        bounds = _intrinsic_bounds(self.domain) if self.interpretation == CANONICAL_SCALAR else None
        if bounds is not None:
            low, high = bounds
            if (
                self.kind is not ScalarKind.INTEGER
                or (low is not None and (self.minimum is None or self.minimum < low))
                or (high is not None and (self.maximum is None or self.maximum > high))
            ):
                raise ContractError("Canonical scalar range exceeds its semantic domain.")

    def contains(self, value: object) -> bool:
        return (
            isinstance(value, (int, bool))
            and type(value) is (bool if self.kind is ScalarKind.BOOLEAN else int)
            and (self.minimum is None or value >= self.minimum)
            and (self.maximum is None or value <= self.maximum)
        )

    def same_interpretation(self, other: ScalarEncoding) -> bool:
        return (self.domain, self.kind, self.interpretation) == (other.domain, other.kind, other.interpretation)

    def covers(self, other: ScalarEncoding, evaluation: Evaluation | None = None) -> bool:
        """Every value the producer promises can be accepted, in the same interpretation."""
        if evaluation is not None:
            evaluation.consume(
                operations=1
                + sum(
                    max(1, (v.bit_length() + 31) // 32)
                    for v in (self.minimum, self.maximum, other.minimum, other.maximum)
                    if v is not None
                )
            )
        if not self.same_interpretation(other):
            return False

        def bounds(encoding: ScalarEncoding) -> tuple[int | None, int | None]:
            low, high = encoding.minimum, encoding.maximum
            if encoding.kind is ScalarKind.BOOLEAN:
                low, high = max(0, low) if low is not None else 0, min(1, high) if high is not None else 1
            return low, high

        low, high = bounds(self)
        before, after = bounds(other)
        if before is not None and after is not None and before > after:
            return True
        return (low is None or (before is not None and low <= before)) and (
            high is None or (after is not None and after <= high)
        )

    def require_complete(self) -> None:
        """Scalar program fields bind a whole known domain, not a provider's input restriction."""
        intrinsic = intrinsic_encoding(self.domain)
        if intrinsic is not None and self != intrinsic:
            raise ContractError("Scalar binding disagrees with its complete semantic domain.")

    def format(self, container: DefinitionKey) -> DefinitionKey:
        """Bind a container's value interpretation without making bounds part of its identity."""
        if self.interpretation == CANONICAL_SCALAR and self.kind is ScalarKind.INTEGER:
            return container
        return container.derive(self.interpretation, DefinitionKey("naughtynodes.scalar-kind", self.kind.name.lower()))

    @property
    def finite(self) -> bool:
        return self.minimum is not None and self.maximum is not None


def intrinsic_encoding(domain: Type[object]) -> ScalarEncoding | None:
    """Known complete canonical domains; opaque interpretations require their owner's declaration."""
    bounds = _intrinsic_bounds(domain)
    return None if bounds is None else ScalarEncoding(domain, *bounds, interpretation=CANONICAL_SCALAR)


class InputDomain[S: Hashable](Protocol):
    @property
    def type(self) -> Type[S]: ...

    @property
    def context(self) -> Context: ...

    @property
    def encoding(self) -> ScalarEncoding: ...

    def encode(self, symbol: S, evaluation: Evaluation) -> int: ...


class ScalarDomain[S: Hashable](InputDomain[S], Protocol):
    """Value emission also needs decoding; input-only consumers do not require it."""

    def decode(self, value: int, evaluation: Evaluation) -> S: ...


@dataclass(frozen=True, slots=True, init=False)
class IntegerSymbols:
    """Integer events are stored as values; no table of individual symbols is constructed."""

    type: Type[int]
    encoding: ScalarEncoding

    def __init__(
        self, *, minimum: int | None = None, maximum: int | None = None, context: Context | None = None
    ) -> None:
        owner = context or default_context()
        if any(bound is not None and type(bound) is not int for bound in (minimum, maximum)):
            raise ContractError("Integer domain bounds must be integers.")
        key = ":".join("*" if bound is None else hex(bound) for bound in (minimum, maximum))
        domain = owner.intern_type(DefinitionKey("naughtynodes.integer-events", key), int)
        object.__setattr__(self, "type", domain)
        object.__setattr__(self, "encoding", ScalarEncoding(domain, minimum, maximum, interpretation=CANONICAL_SCALAR))

    @classmethod
    def from_type(cls, type_: Type[object]) -> IntegerSymbols:
        """Recover the intrinsic integer domain; representation bounds remain part of its nominal identity."""
        if (
            type_.definition.namespace != "naughtynodes.integer-events"
            or type_.python_type is not int
            or type_.parameters
        ):
            raise ContractError("Expected an integer event domain.")
        low, high = _integer_bounds(type_)
        result = cls(minimum=low, maximum=high, context=type_.context)
        if result.type != type_:
            raise ContractError("Integer event bounds require canonical definitions.")
        return result

    @property
    def context(self) -> Context:
        return self.type.context

    def encode(self, symbol: int, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1, bytes=8)
        if not self.encoding.contains(symbol):
            message = "Input is outside the integer event domain."
            raise ContractError(message, diagnostic=Diagnostic("input-domain", message))
        evaluation.consume(operations=max(1, (symbol.bit_length() + 31) // 32))
        return symbol

    def decode(self, value: int, evaluation: Evaluation) -> int:
        return self.encode(value, evaluation)
