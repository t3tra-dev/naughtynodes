"""Semantic domains do not identify manager-local predicate representations."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import BOOLEAN_PARTITION, FinitePredicate, PredicateAlgebra
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.machine.analysis import EQUIVALENT, Equivalent, Inequivalent, LanguageDifference, equivalent
from naughtynodes.machine.labels import (
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    enumerated_source,
    install_equivalence,
    install_product,
    label_equivalent,
)
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Assessment, Checker, Checkers, FiniteConfigurations, Scope, Verdict
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True)
class MaskMachine:
    schema: MachineSchema
    swapped: bool
    representation: object

    def algebra(self) -> PredicateAlgebra[int]:
        def intersect(a: int, b: int, e: Evaluation) -> int:
            e.consume(operations=1, bytes=8)
            return a & b

        def difference(a: int, b: int, e: Evaluation) -> int:
            e.consume(operations=1, bytes=8)
            return a & ~b

        def empty(mask: int, e: Evaluation) -> bool:
            e.consume(operations=1)
            return mask == 0

        def matches(mask: int, symbol: int, e: Evaluation) -> bool:
            e.consume(operations=1)
            return bool(mask & (1 << (1 - symbol if self.swapped else symbol)))

        return PredicateAlgebra(
            self.schema.input,
            3,
            lambda _: self.schema.input,
            intersect,
            difference,
            empty,
            frozenset({BOOLEAN_PARTITION}),
            matches=matches,
            representation=self.representation,
        )


def masks(snapshot: Snapshot[object]) -> BooleanSource[int] | None:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, MaskMachine):
        return None
    relation = snapshot.body.relation
    graph = LabelGraph(relation.algebra(), 0, (((1, 1),), ()), ((), ()))
    return enumerated_source(BooleanEnumeration(lambda _: (graph, frozenset({1}))))


def adapted(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, MaskMachine):
        return None
    relation = snapshot.body.relation
    domain = relation.schema.input

    def read(e: Evaluation) -> tuple[LabelGraph[FinitePredicate[object]], frozenset[int]]:
        # Explicitly translate local bit 0 to the canonical semantic symbol index.
        e.consume(operations=1, states=2, transitions=1, bytes=96)
        guard = FinitePredicate(domain, frozenset({1 if relation.swapped else 0}))
        return LabelGraph(FinitePredicate.algebra(domain, e), 0, (((guard, 1),), ()), ((), ())), frozenset({1})

    def witness(predicate: FinitePredicate[object], e: Evaluation) -> object:
        e.consume(operations=len(predicate.indices))
        values = domain.context.domain_values(domain)
        assert values is not None
        return values[min(predicate.indices)]

    return enumerated_source(BooleanEnumeration(read), witness=witness)


MASKS = Capability(DefinitionKey("tests.predicates", "local-masks"), masks)
ADAPTED = Capability(DefinitionKey("tests.predicates", "adapted-masks"), adapted)


def test_distinct_representations_cannot_be_compared_or_composed_without_an_adapter() -> None:
    domain = FiniteSymbols(("a", "b"))
    schema = acceptor_schema(domain.type)
    left = MachineIR.from_relation(MaskMachine(schema, False, object()))
    right = MachineIR.from_relation(MaskMachine(schema, True, object()))
    first, second = (MASKS.require(Evaluation().snapshot(s)) for s in (left, right))
    for provider, accepted in ((first, 0), (second, 1)):
        cursor = provider.open(Evaluation())
        assert cursor.algebra.matches is not None
        assert cursor.algebra.matches(1, accepted, Evaluation())
        assert not cursor.algebra.matches(1, 1 - accepted, Evaluation())
    with pytest.raises(MissingImplementation, match="compatibility adapter"):
        label_equivalent(first, second, Evaluation())

    checks = Checkers()
    checks.register(
        Checker(
            DefinitionKey("tests.predicates", "finite"),
            FiniteConfigurations.within(Scope.REACHABLE),
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
            supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, MaskMachine),
        ),
        trusted=True,
    )
    comparisons = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(comparisons, MASKS, priority=10)
    install_equivalence(comparisons, ADAPTED)
    request = Evaluation()
    result = comparisons.run(left, request.snapshot(right), request, checkers=checks)
    assert isinstance(result, Inequivalent)
    assert result.counterexample.decode(Evaluation()) == ("a",)
    assert result.left_accepts and not result.right_accepts
    assert any("compatibility adapter" in d.message for d in request.diagnostics)

    products = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(products, MASKS, priority=10)
    unsupported = product(left, right, kernels=products, checkers=checks)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(unsupported)
    assert not unsupported.reference.cached
    install_product(products, ADAPTED)
    combined = ExistentialAcceptor(domain, product(left, right, kernels=products, checkers=checks))
    request = Evaluation()
    assert not combined.accepts(("a",), evaluation=request)
    assert not combined.accepts(("b",))
    assert any("compatibility adapter" in d.message for d in request.diagnostics)


def test_shared_representation_is_explicit_and_default_is_conservative() -> None:
    domain = FiniteSymbols(("a", "b"))
    schema = acceptor_schema(domain.type)
    token = object()
    left, right = (MachineIR.from_relation(MaskMachine(schema, False, token)) for _ in range(2))
    first, second = (MASKS.require(Evaluation().snapshot(s)) for s in (left, right))
    result = label_equivalent(first, second, Evaluation())
    assert isinstance(result, Equivalent)
    a = PredicateAlgebra(domain.type, 3, lambda _: domain.type)
    b = PredicateAlgebra(domain.type, 3, lambda _: domain.type)
    a.require_compatible(a)
    with pytest.raises(MissingImplementation):
        a.require_compatible(b)


@pytest.mark.parametrize("registered", (False, True))
@pytest.mark.parametrize("switched", (False, True))
@pytest.mark.parametrize("graph_decoder", (False, True))
def test_epsilon_comparison_keeps_the_reader_bound_to_the_selected_predicates(
    registered: bool, switched: bool, graph_decoder: bool
) -> None:
    domain = FiniteSymbols[object](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        start, middle, end = (builder.state() for _ in range(3))
        builder.set_initial(start)
        builder.set_final(end)
        builder.transition(source=start, input=None, target=middle)
        builder.transition(source=middle, input=builder.symbol("a"), target=end)
        left = builder.finish()
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        builder.set_initial(builder.state())
        right = builder.finish()
    request = Evaluation()
    left_snapshot, right_snapshot = request.snapshot(left), request.snapshot(right)
    owner = object()
    raw = MaskMachine(left.ir.schema, switched, owner).algebra()
    graph_algebra = MaskMachine(left.ir.schema, False, object() if switched else owner).algebra()

    def graph_read(mask: int, evaluation: Evaluation) -> str:
        evaluation.consume(operations=1)
        return "a" if mask & 1 else "b"

    if graph_decoder:
        graph_algebra = replace(graph_algebra, witness=graph_read)

    @dataclass
    class Cursor:
        accepts: bool
        algebra: PredicateAlgebra[int] = raw
        initial = 0
        epsilon_free = False

        def close(self) -> None:
            pass

        def accepting(self, state: int) -> bool:
            return self.accepts and state == 2

        def successors(self, state: int) -> tuple[tuple[int, int], ...]:
            return ((2 if switched else 1, 2),) if self.accepts and state == 1 else ()

    def source(snapshot: Snapshot[object]) -> BooleanSource[int]:
        def read(mask: int, evaluation: Evaluation) -> str:
            evaluation.consume(operations=1)
            return "a" if mask & (2 if switched else 1) else "b"

        return BooleanSource(lambda _: Cursor(snapshot.identity == left_snapshot.identity), read, total=True)

    def enumeration(snapshot: Snapshot[object]) -> BooleanEnumeration[int]:
        def read(evaluation: Evaluation) -> tuple[LabelGraph[int], frozenset[int]]:
            evaluation.consume(operations=1, bytes=96)
            if snapshot.identity == left_snapshot.identity:
                return LabelGraph(graph_algebra, 0, ((), ((1, 2),), ()), ((1,), (), ())), frozenset({2})
            return LabelGraph(graph_algebra, 0, ((),), ((),)), frozenset()

        return BooleanEnumeration(read)

    if registered:
        kernels = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
            EQUIVALENT.definition, STAGE
        )
        install_equivalence(
            kernels,
            Capability(DefinitionKey("tests.predicates", "epsilon-cursor"), source),
            enumeration=Capability(DefinitionKey("tests.predicates", "epsilon-graph"), enumeration),
        )
        result = equivalent(left.ir, right.ir, kernels=kernels)
    else:
        result = label_equivalent(
            source(left_snapshot),
            source(right_snapshot),
            request,
            left_enumeration=enumeration(left_snapshot),
            right_enumeration=enumeration(right_snapshot),
        )
    assert isinstance(result, LanguageDifference)
    assert result.left_accepts and not result.right_accepts
    if switched and not graph_decoder:
        # Structural inequivalence remains useful even without a compatible reader.
        with pytest.raises(MissingImplementation, match="decoder"):
            result.counterexample.decode(Evaluation())
    else:
        word = result.counterexample.decode(Evaluation())
        assert word == ("a",)
        assert left.accepts(word) == result.left_accepts
        assert right.accepts(word) == result.right_accepts
