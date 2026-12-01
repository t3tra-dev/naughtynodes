"""Inductive finite-reachability proofs, independent enumeration, and safe scope transport."""

from itertools import product

import pytest
from tests.test_route_requirements import EncodedBackend

from naughtynodes import compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import Ref
from naughtynodes.machine.config_analysis import FINITE_REACHABLE, registered_bounds
from naughtynodes.machine.operations import accepts
from naughtynodes.machine.unfold import unfold
from naughtynodes.models import CounterMachine, RegisterMachine
from naughtynodes.properties import Checkers, FiniteConfigurations, Proven, Refuted, Unknown, check, default_checkers
from naughtynodes.transition import Consumption, Selection


def bounded(limit: int | None) -> CounterMachine[str]:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True) if limit is None else b.less(b.counter, b.integer(limit)),
            update=b.add(b.counter, b.integer(1)),
        )
        return b.finish(accept=b.boolean(True))


def test_bounds_are_reachable_facts_and_transport_with_explicit_correspondence() -> None:
    source = bounded(4)
    assert isinstance(check(source, FiniteConfigurations), Refuted)
    proof = check(source, FINITE_REACHABLE)
    assert isinstance(proof, Proven)
    encoded = compiler.lower(source, to=EncodedIR)
    result = check(encoded, FINITE_REACHABLE)
    assert isinstance(result, Proven) and result.evidence.premises == (proof.evidence.subject,)
    assert isinstance(check(encoded, FiniteConfigurations), Refuted)
    evaluation = Evaluation()
    registry = default_checkers()
    analysis = registered_bounds(registry)
    bounds = registry.analyze(analysis, evaluation.snapshot(source), evaluation)
    with evaluation.allowance(ResourceBudget(max_operations=4, max_bytes=256)):
        assert registry.analyze(analysis, evaluation.snapshot(source), evaluation) is bounds
    transformed = unfold(source.ir)
    assert not transformed.reference.cached
    for n in range(7):
        assert accepts(transformed, (0,) * n, Evaluation()) == source.accepts(("a",) * n)
    assert isinstance(check(transformed, FiniteConfigurations), Proven)
    # The required finite table can be constructed before Machine determinization and CSR lowering.
    artifact = Compiler(checkers=Checkers()).compile(source, target=EncodedBackend())
    assert artifact.run((0,) * 4).accepted and not artifact.run((0,) * 5).accepted


def test_unbounded_or_exhausted_analysis_is_unknown_and_never_a_refutation() -> None:
    source = bounded(None)
    assert isinstance(check(source, FINITE_REACHABLE), Unknown)
    pending = unfold(source.ir)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(pending)
    assert not pending.reference.cached
    bounded_source = bounded(100)
    result = check(bounded_source, FINITE_REACHABLE, budget=ResourceBudget(max_operations=0))
    assert isinstance(result, Unknown)


def test_multiple_field_bounds_enumeration_and_encoded_evidence_share_the_same_scope() -> None:
    domain = FiniteSymbols[str](("swap",))
    with RegisterMachine.builder(input_domain=domain, fields=("x", "y")) as b:
        q = b.state()
        b.set_initial(q, values=(1, 2))
        b.set_final(q)
        x, y = b.field("x"), b.field("y")
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": y, "y": x})
        source = b.finish(accept=b.equal(x, b.integer(2)))
    assert isinstance(check(source, FINITE_REACHABLE), Proven)
    assert isinstance(check(compiler.lower(source, to=EncodedIR), FINITE_REACHABLE), Proven)
    assert isinstance(check(source, FiniteConfigurations), Refuted)
    expanded = unfold(source.ir)
    for length in range(6):
        assert accepts(expanded, (0,) * length, Evaluation()) == source.reference_accepts(("swap",) * length)


def test_large_finite_proof_does_not_enumerate_and_expansion_remains_budgeted() -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q, counter=1 << 100)
        b.set_final(q)
        b.transition(
            source=q, target=q, guard=b.less(b.integer(0), b.counter), update=b.subtract(b.counter, b.integer(1))
        )
        source = b.finish(accept=b.boolean(True))
    evaluation = Evaluation(ResourceBudget(max_operations=10000))
    assert isinstance(default_checkers().evaluate(source, FINITE_REACHABLE, evaluation), Proven)
    assert evaluation.usage.states < 10
    pending = unfold(source.ir)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=20)).snapshot(pending)
    assert not pending.reference.cached


@pytest.mark.parametrize("selection", list(Selection))
def test_unfold_preserves_lookahead_epsilon_and_terminal_precedence(selection: Selection) -> None:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a", "b", "c")), selection=selection) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        zero, one = b.equal(b.counter, b.integer(0)), b.equal(b.counter, b.integer(1))
        b.transition(
            source=q, target=q, guard=b.both(b.at_end(), one), update=b.integer(0), consumption=Consumption.EPSILON
        )
        b.transition(
            source=q, target=q, guard=b.both(b.symbol("a"), zero), update=b.integer(1), consumption=Consumption.EPSILON
        )
        b.transition(source=q, target=q, guard=b.both(b.symbol("a"), one), update=b.integer(0))
        b.transition(source=q, target=q, guard=b.both(b.symbol("b"), zero), update=b.integer(1))
        source = b.finish(accept=zero)
    transformed = unfold(source.ir)
    for length in range(4):
        for word in product(("a", "b", "c"), repeat=length):
            indices = tuple(source.input_domain.index(symbol) for symbol in word)
            assert accepts(transformed, indices, Evaluation()) == source.reference_accepts(word)


def test_retained_snapshot_provenance_survives_unrelated_lowerings_and_checker_eviction() -> None:
    import gc
    from weakref import ref

    from naughtynodes.encoded.lowering import config_evidence

    pipeline = Compiler()
    source = bounded(4)
    encoded = pipeline.lower(source, to=EncodedIR)
    snapshot = Evaluation().snapshot(encoded)
    origin = ref(Evaluation().snapshot(source))
    registry = Checkers()
    config_evidence.install(registry)
    assert isinstance(registry.evaluate(encoded, FINITE_REACHABLE, Evaluation()), Proven)
    for _ in range(270):
        other = pipeline.lower(bounded(4), to=EncodedIR)
        assert isinstance(registry.evaluate(other, FINITE_REACHABLE, Evaluation()), Proven)
    fresh = Checkers()
    config_evidence.install(fresh)
    assert isinstance(fresh.evaluate(encoded, FINITE_REACHABLE, Evaluation()), Proven)
    # A live snapshot alone retains the checked source correspondence; no Ref is needed.
    del encoded, source
    gc.collect()
    assert origin() is not None
    retained = EncodedIR(
        Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None),
        snapshot.body.schema,
        snapshot.body.layout,
    )
    assert isinstance(fresh.evaluate(retained, FINITE_REACHABLE, Evaluation()), Proven)
    del retained, snapshot
    gc.collect()
    assert origin() is None


def test_conserved_sum_bounds_transfer_and_unfold_without_enumerating_for_the_proof() -> None:
    with RegisterMachine.builder(input_domain=FiniteSymbols[str](("a",)), fields=("x", "y")) as b:
        q = b.state()
        b.set_initial(q, values=(2, 0))
        b.set_final(q)
        x, y = b.field("x"), b.field("y")
        b.transition(
            source=q,
            target=q,
            guard=b.less(b.integer(0), x),
            updates={"x": b.subtract(x, b.integer(1)), "y": b.add(y, b.integer(1))},
        )
        source = b.finish(accept=b.boolean(True))
    evaluation = Evaluation()
    registry = Checkers()
    from naughtynodes.machine.config_analysis import install

    install(registry)
    assert isinstance(registry.evaluate(source, FINITE_REACHABLE, evaluation), Proven)
    assert evaluation.usage.states < 3
    bounds = registry.analyze(registered_bounds(registry), evaluation.snapshot(source), evaluation)
    assert bounds.conserved_sum == 2 and bounds.finite
    assert isinstance(check(compiler.lower(source, to=EncodedIR), FINITE_REACHABLE), Proven)
    expanded = unfold(source.ir)
    for n in range(5):
        assert accepts(expanded, (0,) * n, Evaluation()) == source.reference_accepts(("a",) * n) == (n <= 2)
    assert isinstance(check(source, FiniteConfigurations), Refuted)


def test_nonconserving_growth_cannot_gain_a_finite_sum_bound() -> None:
    with RegisterMachine.builder(input_domain=FiniteSymbols[str](("a",)), fields=("x", "y")) as b:
        q = b.state()
        b.set_initial(q, values=(1, 0))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"x": b.field("x"), "y": b.add(b.field("y"), b.integer(1))},
        )
        source = b.finish(accept=b.boolean(True))
    assert isinstance(check(source, FINITE_REACHABLE), Unknown)
