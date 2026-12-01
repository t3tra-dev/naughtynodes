"""Executable path aggregation, with explicit laws required by individual optimizations."""

from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey

IDEMPOTENT_ADD = DefinitionKey("naughtynodes.law", "idempotent-addition")
SEMIRING = DefinitionKey("naughtynodes.law", "semiring")
ZERO_SUM_FREE = DefinitionKey("naughtynodes.law", "zero-sum-free")
NO_ZERO_DIVISORS = DefinitionKey("naughtynodes.law", "no-zero-divisors")


@dataclass(frozen=True, slots=True)
class KleeneStar[W]:
    """A pinned algebra capability for sum(n >= 0, value**n), wherever that sum is defined.

    An unavailable or non-summable value must raise a diagnostic, never return a
    finite approximation. Resource exhaustion is independent of summability.
    """

    semiring: DefinitionKey
    apply: Callable[[W, Evaluation], W]


@dataclass(frozen=True, slots=True)
class Semiring[W]:
    definition: DefinitionKey
    zero: W
    one: W
    add: Callable[[W, W, Evaluation], W]
    multiply: Callable[[W, W, Evaluation], W]
    laws: frozenset[DefinitionKey]
    is_zero: Callable[[W, Evaluation], bool]

    def require(self, *laws: DefinitionKey) -> None:
        missing = tuple(law for law in laws if law not in self.laws)
        if missing:
            message = "Path aggregation does not declare the algebraic laws required by this algorithm."
            raise MissingImplementation(
                message,
                diagnostic=Diagnostic(
                    "missing-algebraic-laws",
                    message,
                    (("semiring", str(self.definition)), ("laws", ", ".join(map(str, missing)))),
                ),
            )

    def coalesce[K: Hashable](self, entries: Iterable[tuple[K, W]], evaluation: Evaluation) -> dict[K, W]:
        """Combine identical continuation/output keys by addition, using distributivity, not idempotence."""
        self.require(SEMIRING)
        result: dict[K, W] = {}
        for key, value in entries:
            evaluation.consume(operations=1, bytes=48 if key not in result else 0)
            result[key] = self.add(result.get(key, self.zero), value, evaluation)
        return result

    def aggregate(self, paths: Iterable[W], evaluation: Evaluation) -> W:
        result = self.zero
        for weight in paths:
            evaluation.consume(operations=1)
            result = self.add(result, weight, evaluation)
        return result


def _boolean(left: bool, right: bool, evaluation: Evaluation, *, multiply: bool) -> bool:
    evaluation.consume(operations=1)
    if type(left) is not bool or type(right) is not bool:
        raise ContractError("Boolean path weights must be Boolean values.")
    return left and right if multiply else left or right


BOOLEAN = Semiring(
    DefinitionKey("naughtynodes.semiring", "boolean"),
    False,
    True,
    lambda left, right, evaluation: _boolean(left, right, evaluation, multiply=False),
    lambda left, right, evaluation: _boolean(left, right, evaluation, multiply=True),
    frozenset({SEMIRING, IDEMPOTENT_ADD, ZERO_SUM_FREE, NO_ZERO_DIVISORS}),
    lambda value, evaluation: not _boolean(value, False, evaluation, multiply=False),
)


def _boolean_star(value: bool, evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    if type(value) is not bool:
        raise ContractError("Boolean closure requires a Boolean weight.")
    return True


BOOLEAN_STAR = KleeneStar(BOOLEAN.definition, _boolean_star)


def _natural(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ContractError("Natural path weights must be nonnegative integers.")
    return value


def _arithmetic(left: int, right: int, evaluation: Evaluation, *, multiply: bool) -> int:
    evaluation.consume(operations=1)
    _natural(left)
    _natural(right)
    a, b = (left.bit_length() + 31) // 32, (right.bit_length() + 31) // 32
    # Logical limb work/allocation, not Python allocator or peak-memory measurements.
    evaluation.consume(operations=a * b if multiply else max(a, b), bytes=4 * (a + b if multiply else max(a, b) + 1))
    return left * right if multiply else left + right


def _natural_zero(value: int, evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    return _natural(value) == 0


NATURAL = Semiring(
    DefinitionKey("naughtynodes.semiring", "natural-counts"),
    0,
    1,
    lambda left, right, evaluation: _arithmetic(left, right, evaluation, multiply=False),
    lambda left, right, evaluation: _arithmetic(left, right, evaluation, multiply=True),
    frozenset({SEMIRING, ZERO_SUM_FREE, NO_ZERO_DIVISORS}),
    _natural_zero,
)
