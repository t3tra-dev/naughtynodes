"""Closure applicability is checked before choosing a kernel, and successful work is shared."""

import pytest
from tests.test_closed_epsilon import rational_machine

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.rational import Rational
from naughtynodes.algebra.semiring import KleeneStar, Semiring
from naughtynodes.algorithms import Kernel
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine import rational
from naughtynodes.machine.paths import PathGraph
from naughtynodes.machine.paths import eliminate_epsilon as compute_paths
from naughtynodes.machine.rational import RationalArc, RationalRelation, eliminate_epsilon, weight_kernels
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models import RationalMachine
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers
from naughtynodes.semantics.rational import RATIONAL_RESULT
from naughtynodes.semantics.weights import WEIGHTED_RELATION
from naughtynodes.semantics.words import INDEX_WORD_INPUT


def unreachable_cycle() -> tuple[FiniteSymbols[str], MachineIR]:
    domain = FiniteSymbols[str](("a",))
    relation = RationalRelation(
        domain.type,
        0,
        (Rational(1), Rational(0)),
        (
            (),
            (RationalArc(None, 1, Rational(1)),),
        ),
    )
    return domain, MachineIR.from_relation(relation)


def test_failed_full_closure_does_not_prevent_a_reachable_query_candidate() -> None:
    domain, source = unreachable_cycle()
    checks = Checkers()
    kernels = weight_kernels(checkers=checks)
    executed: list[tuple[int, ...]] = []
    expected = Evaluation().snapshot(source)

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> Rational:
        assert snapshot is expected
        evaluation.consume(operations=1)
        executed.append(word)
        return Rational(0 if word else 1)

    kernels.register(
        Kernel(
            DefinitionKey("tests.rational", "reachable"),
            lambda s: s is expected,
            run,
            priority=-1,
        )
    )
    runtime = Execution[tuple[int, ...], Rational](
        WEIGHTED_RELATION,
        Planner(),
        checkers=checks,
        inputs=INDEX_WORD_INPUT,
        result=RATIONAL_RESULT.definition,
    )
    runtime.register(DefinitionKey("tests.rational", "query"), MachineIR, kernels)
    source_facade = RationalMachine(domain, source, runtime=runtime)
    request = Evaluation()
    assert source_facade.weight((), evaluation=request) == Rational(1)
    assert source_facade.weight(("a",)) == Rational(0)
    assert executed == [(), (0,)]
    assert any(d.code == "non-summable-epsilon" for d in request.diagnostics)
    selected = [d.message for d in request.diagnostics if d.code == "selected-kernel"]
    assert selected == ["tests.rational.reachable"]
    assert request.usage.operations > 1 and request.usage.bytes > 0


@pytest.mark.parametrize("cache_size", (0, 8))
def test_preparation_execution_and_transform_reuse_one_analysis(
    monkeypatch: pytest.MonkeyPatch,
    cache_size: int,
) -> None:
    source = rational_machine()
    checks = Checkers(cache_size=cache_size)
    calls: list[PathGraph[Rational]] = []

    # Wrap the concrete algorithm without changing the registered Analysis identity.
    def inspect(
        graph: PathGraph[Rational],
        weights: Semiring[Rational],
        evaluation: Evaluation,
        *,
        star: KleeneStar[Rational] | None = None,
    ) -> PathGraph[Rational]:
        calls.append(graph)
        return compute_paths(graph, weights, evaluation, star=star)

    monkeypatch.setattr(rational, "eliminate_paths", inspect)
    request = Evaluation()
    kernels = weight_kernels(checkers=checks)
    selected = kernels.select(source.ir, (0,), request, checkers=checks)
    assert len(calls) == 1
    assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    assert selected() == Rational(18) and len(calls) == 1
    transformed = eliminate_epsilon(source.ir, checkers=checks)
    request.snapshot(transformed)
    assert len(calls) == 1
    copied = MachineIR.from_relation(Evaluation().snapshot(source.ir).body.relation)
    assert kernels.run(copied, (), request, checkers=checks) == Rational(2)
    assert len(calls) == 2  # Identical content does not make a different snapshot the same analysis subject.


def test_exhausted_preparation_does_not_turn_into_another_candidate() -> None:
    source = rational_machine()
    checks = Checkers()
    kernels = weight_kernels(checkers=checks)
    ran: list[bool] = []

    def fallback(_s: Snapshot[MachineBody], _word: tuple[int, ...], _e: Evaluation) -> Rational:
        ran.append(True)
        return Rational(0)

    kernels.register(Kernel(DefinitionKey("tests.rational", "unused"), lambda _: True, fallback, priority=-1))
    request = Evaluation()
    request.snapshot(source.ir)
    with request.allowance(ResourceBudget(max_bytes=96)), pytest.raises(ResourceLimit):
        kernels.select(source.ir, (), request, checkers=checks)
    assert not ran
    assert kernels.run(source.ir, (), Evaluation(), checkers=checks) == Rational(2)


def test_invalid_input_is_not_reclassified_as_closure_inapplicability() -> None:
    _, source = unreachable_cycle()
    request = Evaluation()
    with pytest.raises(ContractError) as failure:
        weight_kernels(checkers=Checkers()).select(source, (0, 99), request)
    assert failure.value.diagnostic.code == "input-domain"
    assert dict(failure.value.diagnostic.details)["position"] == "1"


def test_unsummable_analysis_does_not_publish_an_execution_or_a_snapshot() -> None:
    _, source = unreachable_cycle()
    checks = Checkers()
    kernels = weight_kernels(checkers=checks)
    request = Evaluation()
    with pytest.raises(PreconditionError):
        kernels.select(source, (), request, checkers=checks)
    assert not any(d.code == "selected-kernel" for d in request.diagnostics)
    transformed = eliminate_epsilon(source, checkers=checks)
    with pytest.raises(PreconditionError):
        request.snapshot(transformed)
    assert not transformed.reference.cached
