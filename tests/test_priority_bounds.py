"""Selection conditions participate in proofs without entering the pure config program."""

from dataclasses import replace

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import FINITE_REACHABLE, ConfigBounds, verify_invariant
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import RegisterTransducer
from naughtynodes.properties import Checkers, Proven, Unknown
from naughtynodes.standard import install_checkers
from naughtynodes.transition import Selection


def test_shadowed_update_does_not_invalidate_reachable_bounds() -> None:
    with RegisterTransducer.builder(
        input_domain=FiniteSymbols(("a",)), fields=("x",), selection=Selection.PRIORITY
    ) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field("x")})
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.add(b.field("x"), b.integer(1))})
        machine = b.finish(accept=b.boolean(True))
    checks = Checkers()
    install_checkers(checks)
    request = Evaluation()
    snapshot = request.snapshot(machine)
    bounds = ConfigBounds(((Interval(0, 0),),))
    assert isinstance(verify_invariant(snapshot, bounds, request, checkers=checks), Proven)
    assert isinstance(checks.evaluate(machine, FINITE_REACHABLE, request), Proven)
    assert machine.to_transducer().transduce(("a",) * 20) == machine.reference_transduce(("a",) * 20) == ()
    relation = snapshot.body.relation
    assert isinstance(relation, RegisterOutputRelation)
    unordered = MachineIR.from_relation(replace(relation, selection=Selection.UNIQUE))
    assert isinstance(verify_invariant(request.snapshot(unordered), bounds, request, checkers=checks), Unknown)


def test_negated_preceding_guard_refines_the_same_old_config_for_inference_and_verification() -> None:
    with RegisterTransducer.builder(
        input_domain=FiniteSymbols(("a",)), fields=("x",), selection=Selection.PRIORITY
    ) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.less(x, b.integer(2)), updates={"x": b.add(x, b.integer(1))})
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.subtract(x, b.integer(2))})
        machine = b.finish(accept=b.equal(x, b.integer(0)))
    checks = Checkers()
    install_checkers(checks)
    request = Evaluation()
    snapshot = request.snapshot(machine)
    assert isinstance(verify_invariant(snapshot, ConfigBounds(((Interval(0, 2),),)), request, checkers=checks), Proven)
    assert isinstance(verify_invariant(snapshot, ConfigBounds(((Interval(0, 1),),)), request, checkers=checks), Unknown)
    assert isinstance(checks.evaluate(machine, FINITE_REACHABLE, request), Proven)
    finite = machine.to_transducer()
    for length in range(12):
        expected = () if length % 3 == 0 else None
        assert finite.transduce(("a",) * length) == machine.reference_transduce(("a",) * length) == expected
