"""Boolean capabilities own real resources across selection, execution and enumeration."""

from __future__ import annotations

import os
from collections.abc import Generator
from dataclasses import dataclass, replace
from typing import Literal

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import closing
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.analysis import EQUIVALENT, Equivalent, Inequivalent, LanguageDifference
from naughtynodes.machine.labels import (
    BooleanCursor,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    enumerate_reachable,
    install_equivalence,
    install_label_checkers,
    label_equivalent,
    open_boolean,
)
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.predicate_product import (
    make_product,
    product_enumeration,
    product_source,
)
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.properties import Checkers
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema

type Failure = Literal["none", "open", "initial", "accepting", "successors"]
opened: list[Cursor] = []


@dataclass(frozen=True)
class Provider:
    domain: Type[object]
    failure: Failure = "none"
    accepted: bool = True
    partial: bool = False
    epsilon: bool = False
    close_error: bool = False

    @property
    def schema(self) -> MachineSchema:
        return acceptor_schema(self.domain)

    def source(self) -> BooleanSource[FinitePredicate[object]]:
        return BooleanSource(self.open, total=True)

    def open(self, evaluation: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
        if self.failure == "open":
            raise ResourceLimit("Provider open failed.")
        cursor = Cursor(self, evaluation)
        opened.append(cursor)
        return cursor

    def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
        algebra = FinitePredicate.algebra(self.domain, evaluation)
        return LabelGraph(algebra, 0, (((algebra.universe, 0),),), ((),))


class Cursor:
    def __init__(self, owner: Provider, evaluation: Evaluation) -> None:
        self.owner, self.evaluation = owner, evaluation
        self.algebra = FinitePredicate.algebra(owner.domain, evaluation)
        if owner.partial:
            self.algebra = replace(self.algebra, intersection=None)
        self.initial = -1 if owner.failure == "initial" else 0
        self.epsilon_free = not owner.epsilon
        self.fd = os.open(os.devnull, os.O_RDONLY)
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1
        if self.close_count == 1:
            os.close(self.fd)
            if self.owner.close_error:
                raise MissingImplementation("Provider cleanup failed.")

    def accepting(self, state: int) -> bool:
        os.fstat(self.fd)
        self.evaluation.consume(operations=1)
        if self.owner.failure == "accepting":
            raise ContractError("Invalid acceptance decision.")
        return self.owner.accepted

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        os.fstat(self.fd)
        self.evaluation.consume(operations=1)
        if self.owner.failure == "successors":
            raise ContractError("Invalid successor query.")
        return ((self.algebra.universe, 0),)


def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    product = product_source(snapshot, SOURCE)
    if product is not None:
        return product
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Provider):
        return snapshot.body.relation.source()
    return None


def labels(snapshot: Snapshot[object]) -> Provider | None:
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Provider):
        return snapshot.body.relation
    return None


SOURCE = Capability(DefinitionKey("tests.boolean.cleanup", "source"), resolve)


@pytest.fixture(autouse=True)
def resources() -> Generator[None]:
    opened.clear()
    yield
    for cursor in opened:
        if cursor.close_count == 0:
            os.close(cursor.fd)


def assert_closed(count: int | None = None) -> None:
    assert opened
    if count is not None:
        assert len(opened) == count
    assert all(cursor.close_count == 1 for cursor in opened)
    for cursor in opened:
        with pytest.raises(OSError):
            os.fstat(cursor.fd)


def comparisons(
    source: Capability[object, BooleanSource[FinitePredicate[object]]] = SOURCE,
) -> tuple[Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]], Checkers]:
    kernels = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(kernels, source)
    checks = Checkers()
    install_label_checkers(checks, Capability(DefinitionKey("tests.boolean.cleanup", "labels"), labels), trusted=True)
    return kernels, checks


@pytest.mark.parametrize("outcome", ("equivalent", "different", "initial", "accepting", "successors", "budget"))
def test_direct_comparison_closes_on_results_invalid_queries_and_budget(outcome: str) -> None:
    domain = FiniteSymbols(("a",)).type
    mode: Failure = (
        "initial"
        if outcome == "initial"
        else "accepting"
        if outcome == "accepting"
        else ("successors" if outcome == "successors" else "none")
    )
    left, right = Provider(domain, mode), Provider(domain, accepted=outcome != "different")
    request = Evaluation(ResourceBudget(max_states=0) if outcome == "budget" else None)
    if outcome in ("equivalent", "different"):
        result = label_equivalent(left.source(), right.source(), request)
        assert isinstance(result, Equivalent if outcome == "equivalent" else LanguageDifference)
    else:
        with pytest.raises(ResourceLimit if outcome == "budget" else ContractError):
            label_equivalent(left.source(), right.source(), request)
    assert_closed(1 if outcome == "initial" else 2)


def test_second_open_failure_closes_first_and_preserves_cleanup_diagnostic() -> None:
    domain = FiniteSymbols(("a",)).type
    request = Evaluation()
    with pytest.raises(ResourceLimit, match="Provider open failed") as failure:
        label_equivalent(Provider(domain, close_error=True).source(), Provider(domain, "open").source(), request)
    assert failure.value.diagnostic.cleanup_failed
    assert any(d.code == "cleanup-failure" for d in request.diagnostics)
    assert_closed(1)


@pytest.mark.parametrize("consumer", ("comparison", "product"))
def test_success_cannot_hide_cleanup_failure_and_all_owners_are_attempted(consumer: str) -> None:
    domain = FiniteSymbols(("a",)).type
    provider = Provider(domain, close_error=True)
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="Provider cleanup failed") as failure:
        if consumer == "comparison":
            label_equivalent(provider.source(), provider.source(), request)
        else:
            left, right = (MachineIR.from_relation(provider) for _ in range(2))
            make_product(request.snapshot(left), request.snapshot(right), SOURCE, request)
    assert failure.value.diagnostic.cleanup_failed
    assert len([d for d in request.diagnostics if d.code == "cleanup-failure"]) >= 2
    assert_closed(2)


def test_preparation_keeps_no_live_cursor_and_each_execution_opens_its_own() -> None:
    source = MachineIR.from_relation(Provider(FiniteSymbols(("a",)).type))
    kernels, checks = comparisons()
    request = Evaluation()
    selected = kernels.select(source, request.snapshot(source), request, checkers=checks)
    assert_closed(2)  # Safe even if the caller never invokes the selected computation.
    for count in (4, 6):
        assert isinstance(selected(), Equivalent)
        assert_closed(count)
    kernels.select(source, request.snapshot(source), request, checkers=checks)
    assert_closed(6)  # The preparation cache contains reusable providers, not closed handles.


def test_ambiguous_kernel_selection_releases_every_prepared_cursor() -> None:
    source = MachineIR.from_relation(Provider(FiniteSymbols(("a",)).type))
    kernels, checks = comparisons()
    install_equivalence(kernels, Capability(DefinitionKey("tests.boolean.cleanup", "second-kernel"), resolve))
    request = Evaluation()
    with pytest.raises(ContractError, match="Ambiguous"):
        kernels.select(source, request.snapshot(source), request, checkers=checks)
    assert_closed(4)


@pytest.mark.parametrize("close_error", (False, True))
def test_excluded_providers_close_and_cleanup_failure_prevents_fallback(close_error: bool) -> None:
    original = Provider(FiniteSymbols(("a",)).type)
    source = MachineIR.from_relation(original)

    def partial(_snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]]:
        return replace(original, partial=True, close_error=close_error).source()

    bundle = Capability(DefinitionKey("tests.boolean.cleanup", "partial"), partial).combine(SOURCE)
    kernels, checks = comparisons(bundle)
    request = Evaluation()
    if close_error:
        with pytest.raises(MissingImplementation) as failure:
            kernels.run(source, request.snapshot(source), request, checkers=checks)
        assert failure.value.diagnostic.cleanup_failed
        assert all(cursor.owner.partial for cursor in opened)
    else:
        assert isinstance(kernels.run(source, request.snapshot(source), request, checkers=checks), Equivalent)
        assert any(cursor.owner.partial for cursor in opened)
        assert any(not cursor.owner.partial for cursor in opened)
    assert_closed()


def test_execution_failure_closes_selected_cursors_without_reselecting() -> None:
    source = MachineIR.from_relation(Provider(FiniteSymbols(("a",)).type, "successors"))
    kernels, checks = comparisons()
    request = Evaluation()
    selected = kernels.select(source, request.snapshot(source), request, checkers=checks)
    assert_closed(2)
    with pytest.raises(ContractError, match="successor"):
        selected()
    assert_closed(4)
    assert sum(d.code == "selected-kernel" for d in request.diagnostics) == 1


@pytest.mark.parametrize("failure", ("open", "initial", "budget"))
def test_product_initialization_closes_partially_opened_factors(failure: str) -> None:
    domain = FiniteSymbols(("a",)).type
    left = MachineIR.from_relation(
        Provider(domain, "open" if failure == "open" else ("initial" if failure == "initial" else "none"))
    )
    right = MachineIR.from_relation(Provider(domain))
    first, second = Evaluation().snapshot(left), Evaluation().snapshot(right)
    request = Evaluation(ResourceBudget(max_states=0) if failure == "budget" else None)
    with pytest.raises(ContractError if failure == "initial" else ResourceLimit):
        make_product(first, second, SOURCE, request)
    assert_closed(1 if failure == "open" else 2)


@pytest.mark.parametrize("consumer", ("acceptance", "enumeration", "cursor"))
@pytest.mark.parametrize("limited", (False, True))
def test_product_consumers_close_on_completion_or_exhaustion(consumer: str, limited: bool) -> None:
    domain = FiniteSymbols(("a",)).type
    left, right = (MachineIR.from_relation(Provider(domain)) for _ in range(2))
    preparation = Evaluation()
    body = make_product(preparation.snapshot(left), preparation.snapshot(right), SOURCE, preparation)
    source = MachineIR.from_relation(body.relation)
    assert_closed(2)
    request = Evaluation(ResourceBudget(max_transitions=0) if limited else None)

    def run() -> None:
        if consumer == "acceptance":
            assert acceptance_kernels().run(source, (0,), request)
        elif consumer == "enumeration":
            enumeration = product_enumeration(request.snapshot(source), SOURCE)
            assert enumeration is not None
            graph, finals = enumeration.read(request)
            assert len(graph.rows) == 1 and finals == frozenset({0})
            # Published labels remain usable after their producing cursor closes.
            assert graph.analyze(Evaluation()).reachable == frozenset({0})
        else:
            with closing(open_boolean(SOURCE.require(request.snapshot(source)), request), request) as cursor:
                graph, _ = enumerate_reachable(cursor, request)
                assert len(graph.rows) == 1
            cursor.close()  # An owning product closes each factor at most once.
            with pytest.raises(ContractError, match="closed"):
                cursor.successors(0)

    if limited:
        with pytest.raises(ResourceLimit):
            run()
    else:
        run()
    assert_closed(4)


@pytest.mark.parametrize("failure", (False, True))
def test_epsilon_adapter_releases_original_cursor_and_reuses_only_the_graph(failure: bool) -> None:
    provider = Provider(FiniteSymbols(("a",)).type, epsilon=True)
    source = MachineIR.from_relation(provider)
    reads: list[int] = []

    def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
        reads.append(1)
        if failure:
            raise ContractError("Epsilon graph construction failed.")
        return provider.graph(request), frozenset({0})

    enumeration = Capability[object, BooleanEnumeration[FinitePredicate[object]]](
        DefinitionKey("tests.boolean.cleanup", "epsilon"), lambda _s: BooleanEnumeration(read)
    )
    kernels, checks = comparisons()
    # A fresh registry selects only the explicitly supplied epsilon adapter.
    kernels = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(kernels, SOURCE, enumeration=enumeration)
    request = Evaluation()
    if failure:
        with pytest.raises(ContractError, match="Epsilon graph"):
            kernels.select(source, request.snapshot(source), request, checkers=checks)
        assert_closed(1)
    else:
        selected = kernels.select(source, request.snapshot(source), request, checkers=checks)
        assert_closed(2)
        assert isinstance(selected(), Equivalent)
        assert isinstance(selected(), Equivalent)
        assert reads == [1, 1]
        assert_closed(2)
