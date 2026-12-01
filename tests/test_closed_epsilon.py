"""Closed path sums are algebra capabilities, not Boolean deduplication or iteration limits."""

from fractions import Fraction
from itertools import product
from random import Random

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.rational import RATIONAL, RATIONAL_STAR, Rational
from naughtynodes.algebra.semiring import BOOLEAN, BOOLEAN_STAR, NATURAL, SEMIRING, KleeneStar, Semiring
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.machine.paths import PathArc, PathGraph, eliminate_epsilon, epsilon_closure
from naughtynodes.machine.rational import RationalArc, RationalRelation
from naughtynodes.machine.rational import eliminate_epsilon as eliminate_machine
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor, RationalMachine
from naughtynodes.properties import Checkers, FiniteConfigurations, Proven
from naughtynodes.standard import install_checkers


def inverse_epsilon(matrix: tuple[tuple[Rational, ...], ...]) -> tuple[tuple[Fraction, ...], ...]:
    """Independent exact linear solve (I - E)^-1, using signed arithmetic."""
    count = len(matrix)
    rows = [
        [Fraction(int(i == j)) - Fraction(v.numerator, v.denominator) for j, v in enumerate(row)]
        + [Fraction(int(i == j)) for j in range(count)]
        for i, row in enumerate(matrix)
    ]
    for k in range(count):
        pivot = rows[k][k]
        rows[k] = [v / pivot for v in rows[k]]
        for i in range(count):
            if i != k:
                factor = rows[i][k]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[k], strict=True)]
    return tuple(tuple(row[count:]) for row in rows)


@pytest.mark.parametrize("count", (1, 2, 3, 5))
def test_rational_closure_matches_an_independent_linear_solver(count: int) -> None:
    rng = Random(120 + count)
    matrix = tuple(tuple(Rational(rng.randrange(3), 4 * count) for _ in range(count)) for _ in range(count))
    graph = PathGraph(
        tuple(tuple(PathArc(None, j, (), w) for j, w in enumerate(row)) for row in matrix),
        tuple(() for _ in matrix),
    )
    result = epsilon_closure(graph, RATIONAL, RATIONAL_STAR, Evaluation())
    assert tuple(tuple(Fraction(w.numerator, w.denominator) for w in row) for row in result) == inverse_epsilon(matrix)


def rational_machine() -> RationalMachine[str]:
    domain = FiniteSymbols[str](("a", "b"))
    relation = RationalRelation(
        domain.type,
        0,
        (Rational(1), Rational(3)),
        (
            (RationalArc(None, 0, Rational(1, 2)), RationalArc(0, 1, Rational(2))),
            (RationalArc(None, 1, Rational(1, 3)), RationalArc(1, 0, Rational(1))),
        ),
    )
    return RationalMachine(domain, MachineIR.from_relation(relation))


def test_cyclic_epsilon_elimination_preserves_exact_path_sums() -> None:
    source = rational_machine()
    checks = Checkers()
    install_checkers(checks)
    assert isinstance(checks.evaluate(source.ir, FiniteConfigurations, Evaluation()), Proven)
    target_ir = eliminate_machine(source.ir, checkers=checks)
    target = RationalMachine(source.input_domain, target_ir)
    assert source.weight(()) == Rational(2)
    assert source.weight(("a",)) == Rational(18)
    assert source.weight(("a", "b")) == Rational(12)
    assert source.weight(("b",)) == Rational(0)
    for count in range(5):
        for word in product(("a", "b"), repeat=count):
            assert source.weight(word) == target.weight(word)
    proof = checks.evaluate(target_ir, FiniteConfigurations, Evaluation())
    assert isinstance(proof, Proven)
    proof.evidence.verify(Evaluation().snapshot(target_ir), FiniteConfigurations)
    with pytest.raises(ContractError):
        ExistentialAcceptor(source.input_domain, source.ir)


def test_cycles_require_the_weight_algebras_own_closure() -> None:
    # Natural counting has no finite answer for a positive epsilon loop.
    natural = PathGraph(((PathArc(None, 0, (), 1),),), ((((), 1),),))
    with pytest.raises(PreconditionError):
        eliminate_epsilon(natural, NATURAL, Evaluation())
    boolean = PathGraph(((PathArc(None, 0, (), True),),), ((((), True),),))
    assert epsilon_closure(boolean, BOOLEAN, BOOLEAN_STAR, Evaluation()) == ((True,),)
    assert eliminate_epsilon(boolean, BOOLEAN, Evaluation(), star=BOOLEAN_STAR).finals == ((((), True),),)
    wrong = KleeneStar[bool](DefinitionKey("tests", "other-weight-algebra"), lambda value, _: value)
    with pytest.raises(ContractError):
        epsilon_closure(boolean, BOOLEAN, wrong, Evaluation())


@pytest.mark.parametrize("weight", (Rational(1), Rational(3, 2)))
def test_non_summable_closure_never_publishes_an_approximation(weight: Rational) -> None:
    domain = FiniteSymbols[str](("a",))
    source = MachineIR.from_relation(
        RationalRelation(domain.type, 0, (Rational(1),), ((RationalArc(None, 0, weight),),))
    )
    planned = eliminate_machine(source)
    request = Evaluation()
    with pytest.raises(PreconditionError) as failure:
        request.snapshot(planned)
    assert failure.value.diagnostic.code == "non-summable-epsilon"
    assert request.usage.operations > 0 and request.usage.bytes > 0
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(planned)


def test_summability_checks_combined_cycles_and_parallel_contributions() -> None:
    combined = PathGraph(
        ((PathArc(None, 1, (), Rational(2)),), (PathArc(None, 0, (), Rational(1)),)),
        ((), ()),
    )
    with pytest.raises(PreconditionError):
        epsilon_closure(combined, RATIONAL, RATIONAL_STAR, Evaluation())
    parallel = PathGraph(((PathArc(None, 0, (), Rational(1, 4)), PathArc(None, 0, (), Rational(1, 4))),), ((),))
    assert epsilon_closure(parallel, RATIONAL, RATIONAL_STAR, Evaluation()) == ((Rational(2),),)


def test_output_cycles_need_a_word_series_capability() -> None:
    graph = PathGraph(((PathArc(None, 0, (0,), Rational(1, 2)),),), ((((), Rational(1)),),))
    with pytest.raises(MissingImplementation, match="output words"):
        eliminate_epsilon(graph, RATIONAL, Evaluation(), star=RATIONAL_STAR)


def test_closure_resources_and_large_exact_weights_are_accounted() -> None:
    source = rational_machine()
    request = Evaluation()
    request.snapshot(source.ir)
    with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
        request.snapshot(eliminate_machine(source.ir))
    huge = Rational(1 << 100_000)
    limited = Evaluation(ResourceBudget(max_bytes=128))
    with pytest.raises(ResourceLimit):
        RATIONAL.multiply(huge, huge, limited)
    assert limited.usage.operations > 0
    graph = PathGraph(((PathArc(None, 0, (), Rational(1, 2)),),), ((),))
    with pytest.raises(ResourceLimit):
        epsilon_closure(graph, RATIONAL, RATIONAL_STAR, Evaluation(ResourceBudget(max_operations=2)))


type Matrix = tuple[bool, bool, bool, bool]


def test_generic_closure_preserves_noncommutative_multiplication_order() -> None:
    # A second interpretation: 2x2 Boolean relations. Multiplication is not commutative.
    def add(a: Matrix, b: Matrix, e: Evaluation) -> Matrix:
        e.consume(operations=4, bytes=32)
        return (a[0] or b[0], a[1] or b[1], a[2] or b[2], a[3] or b[3])

    def multiply(a: Matrix, b: Matrix, e: Evaluation) -> Matrix:
        e.consume(operations=8, bytes=32)
        return (
            (a[0] and b[0]) or (a[1] and b[2]),
            (a[0] and b[1]) or (a[1] and b[3]),
            (a[2] and b[0]) or (a[3] and b[2]),
            (a[2] and b[1]) or (a[3] and b[3]),
        )

    zero: Matrix = (False, False, False, False)
    identity: Matrix = (True, False, False, True)
    algebra = Semiring(
        DefinitionKey("tests", "boolean-matrices"),
        zero,
        identity,
        add,
        multiply,
        frozenset({SEMIRING}),
        lambda value, _: not any(value),
    )
    star = KleeneStar(algebra.definition, lambda value, e: add(identity, value, e))
    a: Matrix = (False, True, False, False)
    b: Matrix = (False, False, True, False)
    graph = PathGraph(((PathArc(None, 1, (), a),), (PathArc(None, 2, (), b),), ()), ((), (), ()))
    result = epsilon_closure(graph, algebra, star, Evaluation())
    assert result[0][2] == (True, False, False, False)
    assert result[0][2] != multiply(b, a, Evaluation())
