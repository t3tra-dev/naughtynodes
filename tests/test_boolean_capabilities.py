"""Demand queries, enumeration, construction, and finite proofs are independent contracts."""

from dataclasses import dataclass, replace
from typing import cast

import pytest

from naughtynodes._native import determinize as native_determinize
from naughtynodes._native import minimize as native_minimize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate, PredicateAlgebra
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.machine.analysis import (
    EquivalenceUnknown,
    Equivalent,
    equivalence_kernels,
    equivalent,
    install_checkers,
)
from naughtynodes.machine.labels import (
    FINITE_BUILDER,
    FINITE_ENUMERATION,
    FINITE_SOURCE,
    BooleanBuilder,
    BooleanCursor,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    LabelSource,
    install_determinizer,
    install_equivalence,
    install_label_checkers,
    install_minimizer,
    install_product,
    subset_construction,
)
from naughtynodes.machine.operations import PRODUCT, materialize, product, product_kernels
from naughtynodes.machine.opt import DETERMINIZE, MINIMIZE, finite_kernels
from naughtynodes.machine.predicate_product import (
    install_product_checkers,
    product_builder,
    product_enumeration,
    product_labels,
    product_source,
)
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Proven,
    Scope,
    Unknown,
    Verdict,
)
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class Periodic:
    schema: MachineSchema
    period: int


@dataclass
class Cursor:
    algebra: PredicateAlgebra[FinitePredicate[object]]
    period: int
    evaluation: Evaluation
    initial = 0
    epsilon_free = True

    def close(self) -> None:
        pass

    def accepting(self, state: int) -> bool:
        self.evaluation.consume(operations=1)
        return state == 0

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        self.evaluation.consume(operations=1, bytes=32)
        return ((self.algebra.universe, (state + 1) % self.period),)


def periodic(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    combined = product_source(snapshot, SOURCE)
    if combined is not None:
        return combined
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Periodic):
        relation = snapshot.body.relation
        return BooleanSource(
            lambda e: Cursor(FinitePredicate.algebra(relation.schema.input, e), relation.period, e), total=True
        )
    return None


SOURCE = Capability(DefinitionKey("tests.boolean", "periodic-source"), periodic)


def test_source_only_providers_compose_without_enumeration_builder_or_finite_evidence() -> None:
    domain = FiniteSymbols[str](("a",))
    schema = acceptor_schema(domain.type)
    left = MachineIR.from_relation(Periodic(schema, 23))
    right = MachineIR.from_relation(Periodic(schema, 29))
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, SOURCE)
    first = product(left, right, kernels=kernels)
    nested = product(first, left, kernels=kernels)
    source = ExistentialAcceptor(domain, nested)
    assert not nested.reference.cached
    request = Evaluation(ResourceBudget(max_states=10))
    assert source.accepts((), evaluation=request)
    assert request.usage.states < 10
    assert not source.accepts(("a",), budget=ResourceBudget(max_states=10))
    snapshot = request.snapshot(source)
    assert SOURCE.resolve(snapshot) is not None
    assert product_enumeration(snapshot, SOURCE) is not None
    assert product_builder(snapshot, SOURCE) is None
    assert FINITE_ENUMERATION.resolve(snapshot) is None
    # The native destination builder can exist independently of a readable source graph.
    assert FINITE_BUILDER.resolve(snapshot) is not None
    checks = Checkers()
    assert isinstance(checks.evaluate(source, FiniteConfigurations.within(Scope.REACHABLE), Evaluation()), Unknown)
    comparisons = equivalence_kernels()
    install_equivalence(comparisons, SOURCE, priority=10)
    result = equivalent(nested, nested, kernels=comparisons, checkers=checks)
    assert isinstance(result, EquivalenceUnknown)
    with pytest.raises((MissingImplementation, PreconditionError)):
        materialize(nested, Evaluation())


@pytest.mark.parametrize("same_definition", (False, True))
def test_nested_products_retain_each_factor_provider(same_definition: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    schema = acceptor_schema(domain.type)
    left, right, third = (MachineIR.from_relation(Periodic(schema, period)) for period in (2, 3, 5))
    request = Evaluation()
    a, b, c = (request.snapshot(source) for source in (left, right, third))
    name = DefinitionKey("tests.boolean", "bound-source")
    first = Capability[object, BooleanSource[FinitePredicate[object]]](
        name, lambda s: periodic(s) if s is a or s is b else None
    )
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, first)
    inner = product(left, right, kernels=kernels)
    inside = request.snapshot(inner)
    assert ExistentialAcceptor(domain, inner).accepts(("a",) * 6)
    resolved: list[Snapshot[object]] = []

    def outer(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        resolved.append(snapshot)
        return product_source(snapshot, first) if snapshot is inside else periodic(snapshot) if snapshot is c else None

    last = Capability(name if same_definition else DefinitionKey("tests.boolean", "other-source"), outer)
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, last)
    combined = product(inner, third, kernels=kernels)
    source = ExistentialAcceptor(domain, combined)
    for size in (0, 1, 6, 30):
        assert source.accepts(("a",) * size) == (size % 30 == 0)
    assert resolved and all(snapshot is inside or snapshot is c for snapshot in resolved)
    snapshot = request.snapshot(combined)
    enumeration = product_enumeration(snapshot, last)
    assert enumeration is not None
    graph, finals = enumeration.read(request)
    assert graph.scope is Scope.REACHABLE and len(graph.rows) == 30 and finals == frozenset((0,))


def test_product_flattening_preserves_a_selected_provider_adapter() -> None:
    domain = FiniteSymbols[str](("a",))
    schema = acceptor_schema(domain.type)
    left, right, third = (MachineIR.from_relation(Periodic(schema, period)) for period in (2, 3, 5))
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, SOURCE)
    inner = product(left, right, kernels=kernels)
    inside = Evaluation().snapshot(inner)
    selected = SOURCE.require(inside)
    opened: list[bool] = []

    def open_adapter(request: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
        opened.append(True)
        return selected.open(request)

    adapter = Capability[object, BooleanSource[FinitePredicate[object]]](
        SOURCE.definition,
        lambda s: BooleanSource(open_adapter, total=True) if s is inside else periodic(s),
    )
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, adapter)
    source = ExistentialAcceptor(domain, product(inner, third, kernels=kernels))
    Evaluation().snapshot(source)
    opened.clear()
    assert source.accepts(("a",) * 30)
    assert opened == [True]


def test_products_with_distinct_interfaces_flatten_without_recursive_cursor_opening() -> None:
    domain = FiniteSymbols[str](("a",))
    leaf = MachineIR.from_relation(Periodic(acceptor_schema(domain.type), 2))
    snapshot = Evaluation().snapshot(leaf)
    previous = SOURCE
    nested = leaf
    for index in range(400):

        def resolve(
            value: Snapshot[object], previous: Capability[object, BooleanSource[FinitePredicate[object]]] = previous
        ) -> BooleanSource[FinitePredicate[object]] | None:
            return periodic(value) if value is snapshot else product_source(value, previous)

        provider = Capability(DefinitionKey("tests.boolean", f"product-source-{index}"), resolve)
        kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
        install_product(kernels, provider)
        nested = product(nested, leaf, kernels=kernels)
        previous = provider
    source = ExistentialAcceptor(domain, nested)
    assert source.accepts(())
    request = Evaluation(ResourceBudget(max_states=4))
    assert source.accepts(("a", "a"), evaluation=request)
    assert request.usage.states <= 4


def test_source_only_product_can_prove_its_completed_reachable_closure() -> None:
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    left, right = (MachineIR.from_relation(Periodic(schema, period)) for period in (23, 29))
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, SOURCE)
    combined = product(left, right, kernels=kernels)
    checks = Checkers(cache_size=0)
    labels = Capability[object, LabelSource[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "product-labels"), lambda s: product_labels(s, SOURCE)
    )
    install_label_checkers(checks, labels, trusted=True)
    # Cursor configs and the separate enumerated graph both allocate state records.
    request = Evaluation(ResourceBudget(max_states=2000))
    proof = checks.evaluate(combined, FiniteConfigurations.within(Scope.REACHABLE), request)
    assert isinstance(proof, Proven)
    snapshot = request.snapshot(combined)
    proof.evidence.verify(snapshot, FiniteConfigurations.within(Scope.REACHABLE))
    assert isinstance(checks.evaluate(combined, FiniteConfigurations, request), Unknown)
    enumeration = product_enumeration(snapshot, SOURCE)
    assert enumeration is not None
    counts = request.usage.states, request.usage.transitions
    graph, finals = enumeration.read(request)
    assert (request.usage.states, request.usage.transitions) == counts  # Reuse the completed graph.
    assert len(graph.rows) == 667 and finals == frozenset((0,))
    assert sum(d.code == "reachable-exploration" for d in request.diagnostics) == 1
    # Closure does not confer a builder or facts about either original factor.
    assert product_builder(snapshot, SOURCE) is None
    assert isinstance(checks.evaluate(left, FiniteConfigurations, request), Unknown)


def test_product_needs_no_difference_partition_law_or_witness() -> None:
    domain = FiniteSymbols(("a",))
    schema = acceptor_schema(domain.type)

    def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        combined = product_source(snapshot, partial)
        if combined is not None:
            return combined
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Periodic):
            period = snapshot.body.relation.period
            return BooleanSource(
                lambda e: Cursor(
                    replace(FinitePredicate.algebra(domain.type, e), difference=None, laws=frozenset(), witness=None),
                    period,
                    e,
                ),
                total=True,
            )
        return None

    partial = Capability(DefinitionKey("tests.boolean", "intersection-only"), resolve)
    left, right = (MachineIR.from_relation(Periodic(schema, period)) for period in (2, 3))
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, partial)
    combined = ExistentialAcceptor(domain, product(left, right, kernels=kernels))
    for size in range(8):
        assert combined.accepts(("a",) * size) == (size % 6 == 0)

    algebra = replace(FinitePredicate.algebra(cast(Type[object], domain.type), Evaluation()), difference=None)
    graph = LabelGraph(algebra, 0, (((algebra.universe, 0),),), ((),))
    enumeration = BooleanEnumeration(lambda _: (graph, frozenset({0})))
    builder = FINITE_BUILDER.require(Evaluation().snapshot(left))
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="difference"):
        subset_construction(enumeration, builder, request)
    assert request.usage.states == 0  # Reject before subset expansion or result publication.


@pytest.mark.parametrize("minimize", (False, True))
def test_one_enumerator_can_select_between_independent_result_builders(
    acceptor: ExistentialAcceptor[str], minimize: bool
) -> None:
    calls: list[str] = []

    def implementation(name: str, snapshot: Snapshot[object]) -> BooleanBuilder[FinitePredicate[object]] | None:
        destination = FINITE_BUILDER.resolve(snapshot)
        if destination is None:
            return None

        def publish(
            graph: LabelGraph[FinitePredicate[object]], finals: frozenset[int], evaluation: Evaluation
        ) -> Snapshot[MachineBody]:
            calls.append(name)
            return destination.publish(graph, finals, evaluation)

        return BooleanBuilder(publish, accepts=destination.accepts)

    first = Capability[object, BooleanBuilder[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "first-builder"), lambda s: implementation("first", s)
    )
    second = Capability[object, BooleanBuilder[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "second-builder"), lambda s: implementation("second", s)
    )
    absent = Capability[object, BooleanBuilder[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "unavailable-builder"), lambda _: None
    )
    operation, install = (MINIMIZE, install_minimizer) if minimize else (DETERMINIZE, install_determinizer)
    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](operation.definition, STAGE)
    for priority, builder in enumerate((first, second, absent)):
        install(kernels, FINITE_ENUMERATION, builder, priority=priority)
    result = kernels.run(acceptor.ir, None, Evaluation())
    assert calls == ["second"] and result.body.schema == acceptor.ir.schema


@pytest.mark.parametrize("minimize", (False, True))
@pytest.mark.parametrize("missing", ("intersection", "difference", "emptiness", "laws"))
def test_partition_requirements_exclude_inapplicable_candidates_before_execution(
    acceptor: ExistentialAcceptor[str], minimize: bool, missing: str
) -> None:
    reads: list[int] = []

    def resolve(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
        source = FINITE_ENUMERATION.resolve(snapshot)
        if source is None:
            return None

        def read(evaluation: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
            reads.append(1)
            graph, finals = source.read(evaluation)
            algebra = graph.algebra
            match missing:
                case "intersection":
                    algebra = replace(algebra, intersection=None)
                case "difference":
                    algebra = replace(algebra, difference=None)
                case "emptiness":
                    algebra = replace(algebra, is_empty=None)
                case _:
                    algebra = replace(algebra, laws=frozenset())
            return replace(graph, algebra=algebra), finals

        return BooleanEnumeration(read)

    partial = Capability(DefinitionKey("tests.boolean", "partial-partition"), resolve)
    contract, native, install = (
        (MINIMIZE, native_minimize, install_minimizer)
        if minimize
        else (DETERMINIZE, native_determinize, install_determinizer)
    )
    checks = Checkers()
    install_checkers(checks)
    kernels = finite_kernels(contract, native)
    install(kernels, partial, FINITE_BUILDER, priority=10)
    request = Evaluation()
    result = kernels.run(acceptor.ir, None, request, checkers=checks)
    assert result.body.schema == acceptor.ir.schema and reads == [1]
    assert any(dict(d.details).get("phase") == "applicability" for d in request.diagnostics)
    assert any(d.code == "selected-kernel" and "naughtynodes.native" in d.message for d in request.diagnostics)
    unsupported = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)
    install(unsupported, partial, FINITE_BUILDER)
    with pytest.raises(MissingImplementation, match="Label partition requires"):
        unsupported.run(acceptor.ir, None, Evaluation(), checkers=checks)


@pytest.mark.parametrize("minimize", (False, True))
@pytest.mark.parametrize("same_definition", (False, True))
def test_partition_selects_a_suitable_registration_from_one_capability_bundle(
    acceptor: ExistentialAcceptor[str], minimize: bool, same_definition: bool
) -> None:
    reads: list[str] = []

    def provider(partial: bool) -> Capability[object, BooleanEnumeration[FinitePredicate[object]]]:
        def resolve(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
            source = FINITE_ENUMERATION.resolve(snapshot)
            if source is None:
                return None

            def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
                reads.append("partial" if partial else "complete")
                graph, finals = source.read(request)
                return (replace(graph, algebra=replace(graph.algebra, difference=None)) if partial else graph), finals

            return BooleanEnumeration(read)

        return Capability(DefinitionKey("tests.boolean.bundle", "shared" if same_definition else str(partial)), resolve)

    first, last = provider(True), provider(False)
    bundle = first.combine(last, first)
    contract, install = (MINIMIZE, install_minimizer) if minimize else (DETERMINIZE, install_determinizer)
    registry = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)
    install(registry, bundle, FINITE_BUILDER)
    request, checks = Evaluation(), Checkers()
    install_checkers(checks)
    result = registry.run(acceptor, None, request, checkers=checks)
    assert result.body.schema == acceptor.ir.schema
    assert reads == ["partial", "complete"]  # Preflight and execution retain the chosen graph.
    assert any(d.code == "excluded-capability" for d in request.diagnostics)
    assert any(d.code == "selected-capability" for d in request.diagnostics)


@pytest.mark.parametrize("failure", (ContractError, ResourceLimit))
def test_capability_bundle_does_not_hide_failed_preparation(
    acceptor: ExistentialAcceptor[str], failure: type[ContractError] | type[ResourceLimit]
) -> None:
    reads: list[str] = []

    def bad(_snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]]:
        def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
            reads.append("first")
            request.consume(operations=7)
            raise failure("provider failed")

        return BooleanEnumeration(read)

    def following(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
        reads.append("second")
        return FINITE_ENUMERATION.resolve(snapshot)

    first = Capability(DefinitionKey("tests.boolean.bundle", "failing"), bad)
    second = Capability(DefinitionKey("tests.boolean.bundle", "following"), following)
    registry = Kernels[MachineBody, None, Snapshot[MachineBody]](DETERMINIZE.definition, STAGE)
    install_determinizer(registry, first.combine(second), FINITE_BUILDER)
    request = Evaluation()
    with pytest.raises(failure, match="provider failed"):
        registry.run(acceptor, None, request)
    assert reads == ["first"] and request.usage.operations >= 7


@pytest.mark.parametrize("minimize", (False, True))
def test_partition_preflight_and_execution_share_validated_enumeration(
    acceptor: ExistentialAcceptor[str], minimize: bool
) -> None:
    reads: list[int] = []

    def resolve(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
        source = FINITE_ENUMERATION.resolve(snapshot)
        if source is None:
            return None

        def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
            reads.append(1)
            return source.read(request)

        return BooleanEnumeration(read)

    enumeration = Capability(DefinitionKey("tests.boolean", "counted-partition"), resolve)
    contract, install = (MINIMIZE, install_minimizer) if minimize else (DETERMINIZE, install_determinizer)
    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)
    install(kernels, enumeration, FINITE_BUILDER)
    checks = Checkers()
    install_checkers(checks)
    request = Evaluation()
    execute = kernels.select(acceptor.ir, None, request, checkers=checks)
    assert reads == [1]
    execute()
    assert reads == [1]
    kernels.run(acceptor.ir, None, Evaluation(), checkers=checks)
    assert reads == [1, 1]  # Cursors and preparation data belong to one Evaluation.


@pytest.mark.parametrize("failure", (ContractError, ResourceLimit))
def test_partition_preflight_does_not_hide_contract_or_resource_failures(
    acceptor: ExistentialAcceptor[str], failure: type[ContractError] | type[ResourceLimit]
) -> None:
    def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
        request.consume(operations=17, bytes=128)
        raise failure("Failed enumeration")

    enumeration = Capability[object, BooleanEnumeration[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "failed-partition"), lambda _s: BooleanEnumeration(read)
    )
    kernels = finite_kernels(DETERMINIZE, native_determinize)
    install_determinizer(kernels, enumeration, FINITE_BUILDER, priority=10)
    request = Evaluation()
    with pytest.raises(failure, match="Failed enumeration"):
        kernels.run(acceptor.ir, None, request)
    assert request.usage.operations >= 17 and request.usage.bytes >= 128
    assert not any(d.code == "selected-kernel" for d in request.diagnostics)


def test_partition_execution_failure_does_not_restart_with_another_kernel(acceptor: ExistentialAcceptor[str]) -> None:
    def publish(
        _graph: LabelGraph[FinitePredicate[object]], _finals: frozenset[int], _evaluation: Evaluation
    ) -> Snapshot[MachineBody]:
        raise MissingImplementation("Selected builder failed")

    builder = Capability[object, BooleanBuilder[FinitePredicate[object]]](
        DefinitionKey("tests.boolean", "failed-builder"),
        lambda _s: BooleanBuilder(publish, accepts=lambda _a, _e: True),
    )
    kernels = finite_kernels(DETERMINIZE, native_determinize)
    install_determinizer(kernels, FINITE_ENUMERATION, builder, priority=10)
    request = Evaluation()
    with pytest.raises(MissingImplementation, match="Selected builder failed"):
        kernels.run(acceptor.ir, None, request)
    selected = [d for d in request.diagnostics if d.code == "selected-kernel"]
    assert len(selected) == 1 and "naughtynodes.machine.labels" in selected[0].message


@dataclass
class PartialCursor:
    inner: BooleanCursor[FinitePredicate[object]]
    algebra: PredicateAlgebra[FinitePredicate[object]]

    def close(self) -> None:
        self.inner.close()

    @property
    def initial(self) -> int:
        return self.inner.initial

    @property
    def epsilon_free(self) -> bool:
        return self.inner.epsilon_free

    def accepting(self, state: int) -> bool:
        return self.inner.accepting(state)

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        return self.inner.successors(state)


@pytest.mark.parametrize("operation", ("product", "equivalence"))
@pytest.mark.parametrize("unsuitable", ("missing", "incompatible"))
def test_binary_algorithms_select_compatible_providers_from_one_bundle(
    acceptor: ExistentialAcceptor[str], operation: str, unsuitable: str
) -> None:
    opens: list[str] = []

    def provider(partial: bool) -> Capability[object, BooleanSource[FinitePredicate[object]]]:
        def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
            source = FINITE_SOURCE.resolve(snapshot)
            if source is None:
                return None

            def open(request: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
                opens.append("partial" if partial else "complete")
                cursor = source.open(request)
                if not partial:
                    return cursor
                algebra = (
                    replace(cursor.algebra, intersection=None)
                    if unsuitable == "missing"
                    else replace(cursor.algebra, representation=object())
                )
                return PartialCursor(cursor, algebra)

            return BooleanSource(open, source.witness, total=True)

        # A shared interface name does not merge distinct implementations.
        return Capability(DefinitionKey("tests.boolean.bundle", "binary"), resolve)

    bundle = provider(True).combine(provider(False))
    request, checks = Evaluation(), Checkers()
    install_checkers(checks)
    right = request.snapshot(MachineIR.from_relation(request.snapshot(acceptor).body.relation))
    if operation == "product":
        kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
        install_product(kernels, bundle)
        run = kernels.select(acceptor, right, request, checkers=checks)
        prepared = tuple(opens)
        body = run()
        assert tuple(opens) == prepared
        result = ExistentialAcceptor(acceptor.input_domain, MachineIR.from_relation(body.relation))
        assert result.accepts(("0", "1"))
    else:
        from naughtynodes.machine.analysis import EQUIVALENT, Inequivalent

        comparisons = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
            EQUIVALENT.definition, STAGE
        )
        install_equivalence(comparisons, bundle)
        run_comparison = comparisons.select(acceptor, right, request, checkers=checks)
        prepared = tuple(opens)
        assert isinstance(run_comparison(), Equivalent)
        assert tuple(opens) == (*prepared, "complete", "complete")
    assert "partial" in opens and "complete" in opens
    assert any(d.code == "excluded-capability" for d in request.diagnostics)


@pytest.mark.parametrize(
    "operation,missing",
    (
        ("product", "intersection"),
        ("product", "emptiness"),
        ("equivalence", "intersection"),
        ("equivalence", "difference"),
        ("equivalence", "emptiness"),
        ("equivalence", "laws"),
    ),
)
def test_binary_predicate_requirements_are_checked_before_selection(
    acceptor: ExistentialAcceptor[str], operation: str, missing: str
) -> None:
    def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        source = FINITE_SOURCE.resolve(snapshot)
        if source is None:
            return None

        def open(evaluation: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
            cursor = source.open(evaluation)
            algebra = cursor.algebra
            match missing:
                case "intersection":
                    algebra = replace(algebra, intersection=None)
                case "difference":
                    algebra = replace(algebra, difference=None)
                case "emptiness":
                    algebra = replace(algebra, is_empty=None)
                case _:
                    algebra = replace(algebra, laws=frozenset())
            return PartialCursor(cursor, algebra)

        return BooleanSource(open, source.witness, total=True)

    partial = Capability(DefinitionKey("tests.boolean", "partial-binary"), resolve)
    request = Evaluation()
    right = request.snapshot(acceptor)
    checks = Checkers()
    install_checkers(checks)
    if operation == "product":
        kernels = product_kernels()
        install_product(kernels, partial, priority=10)
        kernels.run(acceptor, right, request, checkers=checks)
    else:
        comparisons = equivalence_kernels()
        install_equivalence(comparisons, partial, priority=10)
        comparisons.run(acceptor, right, request, checkers=checks)
    assert any(dict(d.details).get("phase") == "applicability" for d in request.diagnostics)
    selected = [d for d in request.diagnostics if d.code == "selected-kernel"]
    assert len(selected) == 1 and "naughtynodes.native" in selected[0].message


@pytest.mark.parametrize("operation", ("product", "equivalence"))
def test_binary_preflight_reuses_preparation_and_propagates_failures(
    acceptor: ExistentialAcceptor[str], operation: str
) -> None:
    opens: list[Evaluation] = []
    failures: list[type[ContractError] | type[ResourceLimit]] = []

    def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        source = FINITE_SOURCE.resolve(snapshot)
        if source is None:
            return None

        def open(evaluation: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
            evaluation.consume(operations=7, bytes=64)
            opens.append(evaluation)
            if failures:
                raise failures[0]("Failed cursor preparation")
            return source.open(evaluation)

        return BooleanSource(open, source.witness, total=True)

    capability = Capability(DefinitionKey("tests.boolean", "counted-binary"), resolve)
    checks = Checkers()
    install_checkers(checks)
    products, comparisons = product_kernels(), equivalence_kernels()
    install_product(products, capability, priority=10)
    install_equivalence(comparisons, capability, priority=10)
    for _ in range(2):
        request = Evaluation()
        right = request.snapshot(acceptor)
        if operation == "product":
            selected = products.select(acceptor, right, request, checkers=checks)
        else:
            selected = comparisons.select(acceptor, right, request, checkers=checks)
        count = len(opens)
        assert opens[-1] is request
        selected()
        assert len(opens) == count + (0 if operation == "product" else 2)
    assert len(opens) == (2 if operation == "product" else 8)
    for failure in (ContractError, ResourceLimit):
        failures[:] = [failure]
        request = Evaluation()
        with pytest.raises(failure, match="Failed cursor preparation"):
            right = request.snapshot(acceptor)
            if operation == "product":
                products.run(acceptor, right, request, checkers=checks)
            else:
                comparisons.run(acceptor, right, request, checkers=checks)
        assert request.usage.operations >= 7 and request.usage.bytes >= 64
        assert not any(d.code == "selected-kernel" for d in request.diagnostics)


def test_comparison_preflight_checks_epsilon_closure_and_reuses_its_graph() -> None:
    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        first, last = b.state(), b.state()
        b.set_initial(first)
        b.set_final(last)
        b.transition(source=first, target=last, input=None)
        source = b.finish()
    capability = Capability(DefinitionKey("tests.boolean", "epsilon-source"), FINITE_SOURCE.resolve)
    registry = equivalence_kernels()
    install_equivalence(registry, capability, priority=10)
    request = Evaluation()
    assert isinstance(equivalent(source.ir, source.ir, kernels=registry, evaluation=request), Equivalent)
    assert any("epsilon closure" in d.message for d in request.diagnostics)
    assert any(d.code == "selected-kernel" and "naughtynodes.native" in d.message for d in request.diagnostics)
    reads: list[int] = []

    def resolve(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
        source = FINITE_ENUMERATION.resolve(snapshot)
        if source is None:
            return None

        def read(evaluation: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
            reads.append(1)
            return source.read(evaluation)

        return BooleanEnumeration(read)

    registry = equivalence_kernels()
    install_equivalence(
        registry,
        capability,
        enumeration=Capability(DefinitionKey("tests.boolean", "epsilon-graph"), resolve),
        priority=10,
    )
    request = Evaluation()
    selected = registry.select(source, request.snapshot(source), request)
    assert reads == [1, 1]
    assert isinstance(selected(), Equivalent) and reads == [1, 1]


def test_equivalence_selects_epsilon_enumeration_from_a_capability_bundle() -> None:
    from naughtynodes.machine.analysis import EQUIVALENT, Inequivalent

    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        first, last = builder.state(), builder.state()
        builder.set_initial(first)
        builder.set_final(last)
        builder.transition(source=first, target=last, input=None)
        source = builder.finish()
    reads: list[bool] = []

    def provider(partial: bool) -> Capability[object, BooleanEnumeration[FinitePredicate[object]]]:
        def resolve(snapshot: Snapshot[object]) -> BooleanEnumeration[FinitePredicate[object]] | None:
            enumeration = FINITE_ENUMERATION.resolve(snapshot)
            if enumeration is None:
                return None

            def read(request: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
                reads.append(partial)
                graph, finals = enumeration.read(request)
                return (replace(graph, algebra=replace(graph.algebra, difference=None)) if partial else graph), finals

            return BooleanEnumeration(read)

        return Capability(DefinitionKey("tests.boolean.bundle", "epsilon"), resolve)

    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(registry, FINITE_SOURCE, enumeration=provider(True).combine(provider(False)))
    request, checks = Evaluation(), Checkers()
    install_checkers(checks)
    selected = registry.select(source, request.snapshot(source), request, checkers=checks)
    assert reads == [True, False, True, False]
    assert isinstance(selected(), Equivalent) and reads == [True, False, True, False]


def test_product_derives_scoped_input_evidence_without_enumeration() -> None:
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    left, right = (MachineIR.from_relation(Periodic(schema, period)) for period in (23, 29))
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, SOURCE)
    first = product(left, right, kernels=kernels)
    combined = product(first, left, kernels=kernels)
    checks = Checkers(cache_size=0)
    install_product_checkers(checks, trusted=True)
    claims = (Deterministic, FiniteControl, FiniteConfigurations)
    for property_ in claims:
        scoped = property_.within(Scope.REACHABLE)
        checks.register(
            Checker(
                DefinitionKey("tests.boolean", property_.definition.name),
                scoped,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
                supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, Periodic),
            ),
            trusted=True,
        )
    request = Evaluation(ResourceBudget(max_states=10))
    snapshot = request.snapshot(combined)
    for property_ in claims:
        scoped = property_.within(Scope.REACHABLE)
        proof = checks.evaluate(combined, scoped, request)
        assert isinstance(proof, Proven)
        proof.evidence.verify(snapshot, scoped)
        assert proof.evidence.premises == (request.snapshot(first).identity, request.snapshot(left).identity)
        assert isinstance(checks.evaluate(combined, property_, request), Unknown)
    assert request.usage.states < 10  # No exploration of the 23 * 29 reachable state pairs.
    # A bounded exploration procedure is available; neither finite evidence nor
    # a destination builder follows from its availability.
    assert product_enumeration(snapshot, SOURCE) is not None and product_builder(snapshot, SOURCE) is None
    empty = Checkers()
    install_product_checkers(empty, trusted=True)
    assert isinstance(empty.evaluate(combined, FiniteConfigurations.within(Scope.REACHABLE), Evaluation()), Unknown)


def test_product_derivation_requires_host_trust(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.labels import FINITE_SOURCE

    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, FINITE_SOURCE)
    combined = product(acceptor.ir, acceptor.ir, kernels=kernels)
    original = Evaluation().snapshot(acceptor).identity
    for trusted in (False, True):
        checks = Checkers()
        install_product_checkers(checks, trusted=trusted)
        for property_ in (Deterministic, FiniteControl, FiniteConfigurations):
            checks.register(
                Checker(
                    DefinitionKey("tests.boolean", property_.definition.name),
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: s.identity == original,
                ),
                trusted=True,
            )
            result = checks.evaluate(combined, property_, Evaluation())
            assert isinstance(result, Proven if trusted else Unknown)
