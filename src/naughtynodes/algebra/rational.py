"""Exact nonnegative rational path sums; geometric closure is explicitly partial."""

from dataclasses import dataclass
from math import gcd

from naughtynodes.algebra.semiring import NO_ZERO_DIVISORS, SEMIRING, ZERO_SUM_FREE, KleeneStar, Semiring
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, PreconditionError


@dataclass(frozen=True, slots=True)
class Rational:
    numerator: int
    denominator: int = 1

    def __post_init__(self) -> None:
        if (
            type(self.numerator) is not int
            or type(self.denominator) is not int
            or self.numerator < 0
            or self.denominator <= 0
        ):
            raise ContractError("A path weight must be a nonnegative rational with a positive denominator.")
        divisor = gcd(self.numerator, self.denominator)
        object.__setattr__(self, "numerator", self.numerator // divisor)
        object.__setattr__(self, "denominator", self.denominator // divisor)


def _cost(values: tuple[Rational, ...], evaluation: Evaluation) -> None:
    evaluation.consume(operations=1)
    if any(type(value) is not Rational for value in values):
        raise ContractError("Rational path algebra requires canonical Rational values.")
    limbs = sum(1 + (v.numerator.bit_length() + v.denominator.bit_length() + 31) // 32 for v in values)
    # Integer products, cross-sums, reduction and their temporary storage. This
    # is logical work/allocation, not a claim about Python allocator peak usage.
    evaluation.consume(operations=8 * limbs * limbs, bytes=64 + 32 * limbs)


def _add(a: Rational, b: Rational, evaluation: Evaluation) -> Rational:
    _cost((a, b), evaluation)
    return Rational(a.numerator * b.denominator + b.numerator * a.denominator, a.denominator * b.denominator)


def _multiply(a: Rational, b: Rational, evaluation: Evaluation) -> Rational:
    _cost((a, b), evaluation)
    return Rational(a.numerator * b.numerator, a.denominator * b.denominator)


def _zero(value: Rational, evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    if type(value) is not Rational:
        raise ContractError("Expected a rational path weight.")
    return value.numerator == 0


def _star(value: Rational, evaluation: Evaluation) -> Rational:
    _cost((value,), evaluation)
    if value.numerator >= value.denominator:
        message = "The nonnegative rational geometric sum is not finite."
        raise PreconditionError(message, diagnostic=Diagnostic("non-summable-epsilon", message))
    return Rational(value.denominator, value.denominator - value.numerator)


RATIONAL = Semiring(
    DefinitionKey("naughtynodes.semiring", "nonnegative-rational"),
    Rational(0),
    Rational(1),
    _add,
    _multiply,
    frozenset({SEMIRING, ZERO_SUM_FREE, NO_ZERO_DIVISORS}),
    _zero,
)
RATIONAL_STAR = KleeneStar(RATIONAL.definition, _star)
