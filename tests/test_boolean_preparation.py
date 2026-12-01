"""Boolean laws and destination representations are prerequisites of prepared algorithms."""

from dataclasses import replace

import pytest
from tests.test_predicate_compatibility import MaskMachine

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.predicates import FinitePredicate, PredicateAlgebra
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit, Undefined
from naughtynodes.machine.config import ConfigRule, expression_types
from naughtynodes.machine.labels import (
    FINITE_BUILDER,
    FINITE_SOURCE,
    BooleanBuilder,
    BooleanCursor,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    install_determinizer,
    install_minimizer,
    install_product,
    minimize_labels,
    subset_construction,
)
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.opt import DETERMINIZE, MINIMIZE
from naughtynodes.machine.predicate_product import product_source
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor, RegisterMachine
from naughtynodes.planning import Planner


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("declared_total", (False, True))
def test_product_requires_total_boolean_queries_before_absorbing_rejection(
    reverse: bool,
    declared_total: bool,
) -> None:
    domain = FiniteSymbols(("a",))
    _, boolean = expression_types(domain.context)
    op = OpSchema(DefinitionKey("tests.boolean", "partial-terminal"), (), boolean, stage=STAGE)

    def partial(_args: object, _attributes: object, evaluation: Evaluation) -> bool:
        evaluation.consume(operations=17, bytes=32)
        raise Undefined("Partial terminal")

    with RegisterMachine.builder(input_domain=domain, fields=(), expressions=(ConfigRule(op, partial),)) as b:
        q = b.state()
        b.set_initial(q, values=())
        b.set_final(q)
        unknown = b.finish(accept=b.expression(op))
    with RegisterMachine.builder(input_domain=domain, fields=()) as b:
        b.set_initial(b.state(), values=())
        reject = b.finish(accept=b.boolean(False))
    with pytest.raises(Undefined, match="Partial terminal"):
        unknown.reference_accepts(())
    assert not reject.reference_accepts(())

    class Cursor:
        initial = 0
        epsilon_free = True

        def __init__(self, relation: RegisterRelation, request: Evaluation) -> None:
            self.relation, self.request = relation, request
            self.algebra = FinitePredicate.algebra(relation.program.domain, request)
            self.closed = False
            opened.append(self)

        def accepting(self, state: int) -> bool:
            return self.relation.accepts((), self.request)

        def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
            return ()

        def close(self) -> None:
            self.closed = True

    opened: list[Cursor] = []

    def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, RegisterRelation):
            return None
        relation = snapshot.body.relation

        def open_(evaluation: Evaluation) -> BooleanCursor[FinitePredicate[object]]:
            return Cursor(relation, evaluation)

        return BooleanSource(open_, total=declared_total)

    dispatch = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(dispatch, Capability(DefinitionKey("tests.boolean", "terminal-cursors"), resolve))
    # A declared-total provider is tested with itself so its broken query cannot
    # be hidden by a legitimate Boolean short circuit. Undeclared providers are
    # rejected for both orders even when the other factor always rejects.
    left, right = (unknown, unknown) if declared_total else (unknown, reject)
    if reverse:
        left, right = right, left
    result = ExistentialAcceptor(domain, product(left.ir, right.ir, kernels=dispatch, planner=Planner()))
    request = Evaluation()
    failure = ContractError if declared_total else MissingImplementation
    with pytest.raises(failure):
        result.accepts((), evaluation=request)
    if declared_total:
        assert opened and all(cursor.closed for cursor in opened)
        assert request.usage.operations >= 17 and request.usage.bytes >= 32
    else:
        assert not opened and not result.ir.reference.cached
        assert any("total providers" in d.message for d in request.diagnostics)


@pytest.mark.parametrize("reverse", (False, True))
def test_totality_is_checked_before_deduplicating_shared_factor_snapshots(reverse: bool) -> None:
    domain = FiniteSymbols(("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        b.set_initial(b.state())
        source = b.finish().ir
    inside = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(inside, FINITE_SOURCE)
    shared = product(source, source, kernels=inside, planner=Planner())

    def resolve(snapshot: Snapshot[object]) -> BooleanSource[FinitePredicate[object]] | None:
        inner = product_source(snapshot, FINITE_SOURCE)
        if inner is not None:
            return inner
        return replace(FINITE_SOURCE.require(snapshot), total=False)

    outside = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(outside, Capability(DefinitionKey("tests.boolean", "undeclared-outside"), resolve))
    left, right = (source, shared) if reverse else (shared, source)
    result = product(left, right, kernels=outside, planner=Planner())
    request = Evaluation()
    with pytest.raises(MissingImplementation):
        request.snapshot(result)
    assert not result.reference.cached
    assert any("total providers" in d.message for d in request.diagnostics)


@pytest.mark.parametrize("minimize", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
def test_transform_selects_a_compatible_enumeration_and_builder(minimize: bool, reverse: bool) -> None:
    domain = FiniteSymbols[object](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end)
        b.transition(source=start, input=b.symbol("a"), target=end)
        source = b.finish()
    request = Evaluation()
    snapshot = request.snapshot(source)
    destination = FINITE_BUILDER.require(snapshot)
    managers = tuple(MaskMachine(source.ir.schema, swap, object()) for swap in (False, True))
    calls: list[str] = []

    def enumeration(index: int) -> BooleanEnumeration[int]:
        def read(evaluation: Evaluation) -> tuple[LabelGraph[int], frozenset[int]]:
            calls.append(f"read-{index}")
            evaluation.consume(operations=7, bytes=48)
            graph = LabelGraph(managers[index].algebra(), 0, (((1 << index, 1),), ()), ((), ()))
            return graph, frozenset({1})

        return BooleanEnumeration(read)

    def publish(graph: LabelGraph[int], finals: frozenset[int], evaluation: Evaluation) -> Snapshot[MachineBody]:
        assert graph.algebra.representation is managers[1].representation
        calls.append("publish")
        evaluation.consume(operations=len(graph.rows), bytes=32 * len(graph.rows))
        rows = tuple(
            tuple(
                (FinitePredicate(domain.type, frozenset(v for v in (0, 1) if mask & (1 << (1 - v)))), target)
                for mask, target in row
            )
            for row in graph.rows
        )
        converted = LabelGraph(FinitePredicate.algebra(domain.type, evaluation), graph.initial, rows, graph.epsilon)
        return destination.publish(converted, finals, evaluation)

    def accepts(algebra: PredicateAlgebra[int], evaluation: Evaluation) -> bool:
        evaluation.consume(operations=3)
        return algebra.representation is managers[1].representation

    builder = BooleanBuilder(publish, accepts=accepts)
    entries = tuple(
        Capability[object, BooleanEnumeration[int]](
            DefinitionKey("tests.boolean", f"manager-{i}"), lambda _s, i=i: enumeration(i)
        )
        for i in ((1, 0) if reverse else (0, 1))
    )
    builders = Capability[object, BooleanBuilder[int]](
        DefinitionKey("tests.boolean", "unavailable"), lambda _s: BooleanBuilder(publish, accepts=lambda _a, _e: False)
    ).combine(Capability(DefinitionKey("tests.boolean", "swapped"), lambda _s: builder))
    contract, install = (MINIMIZE, install_minimizer) if minimize else (DETERMINIZE, install_determinizer)
    dispatch = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)
    install(dispatch, entries[0].combine(entries[1]), builders)
    result = dispatch.run(source.ir, None, request)
    output = ExistentialAcceptor(domain, MachineIR.from_relation(result.body.relation))
    assert output.accepts(("a",)) and not output.accepts(("b",))
    assert calls == (["read-1", "publish"] if reverse else ["read-0", "read-1", "publish"])
    assert any(d.code == "excluded-capability" for d in request.diagnostics)

    # Direct algorithm calls use the same preflight boundary, and an exhausted
    # preparation never constructs a result or runs a different algorithm.
    calls.clear()
    direct = minimize_labels if minimize else subset_construction
    with pytest.raises(MissingImplementation, match="predicate representation"):
        direct(enumeration(0), builder, Evaluation())
    assert calls == ["read-0"]
    calls.clear()
    with pytest.raises(ResourceLimit):
        dispatch.run(source.ir, None, Evaluation(ResourceBudget(max_bytes=0)))
    assert "publish" not in calls
