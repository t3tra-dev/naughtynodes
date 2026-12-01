"""Existential acceptance combines rejection, undefined paths, and accepting witnesses without rule priority."""

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit, Undefined
from naughtynodes.machine.config import ConfigRule, expression_types
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import RegisterMachine
from naughtynodes.transition import Consumption, Selection


@pytest.mark.parametrize("accept_first", (False, True))
@pytest.mark.parametrize("accepts", (False, True))
def test_path_failure_does_not_depend_on_rule_order(accept_first: bool, accepts: bool) -> None:
    domain = FiniteSymbols(("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x",)) as b:
        q, f, r = b.state(), b.state(), b.state()
        b.set_initial(q, values=(0,))
        if accepts:
            b.set_final(f)
        for target in (f, r) if accept_first else (r, f):
            b.transition(source=q, target=target, guard=b.boolean(True), updates={"x": b.field("x")})
        b.transition(
            source=r,
            target=r,
            guard=b.boolean(True),
            consumption=Consumption.EPSILON,
            updates={"x": b.subtract(b.field("x"), b.integer(1))},
        )
        source = b.finish(accept=b.boolean(True))
    for run in (source.reference_accepts, source.accepts):
        request = Evaluation()
        if accepts:
            assert run(("a",), evaluation=request)
        else:
            with pytest.raises(Undefined) as failed:
                run(("a",), evaluation=request)
            assert failed.value.diagnostic.code == "field-domain"
        assert request.usage.operations > 0 and request.usage.states >= 3


def test_partial_guard_is_unknown_not_rejection_and_budget_exhaustion_is_not_a_branch_outcome() -> None:
    domain = FiniteSymbols(("a",))
    integer, boolean = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.partial", "guard"), (integer,), boolean, stage=STAGE)

    def undefined(_args: tuple[object, ...], _attrs: object, request: Evaluation) -> bool:
        request.consume(operations=3)
        raise Undefined("undefined guard")

    for selection in (Selection.EXISTENTIAL, Selection.PRIORITY):
        with RegisterMachine.builder(
            input_domain=domain, fields=("x",), selection=selection, expressions=(ConfigRule(schema, undefined),)
        ) as b:
            q, f = b.state(), b.state()
            b.set_initial(q, values=(0,))
            b.set_final(f)
            b.transition(source=q, target=f, guard=b.expression(schema, b.field("x")), updates={"x": b.field("x")})
            b.transition(source=q, target=f, guard=b.boolean(True), updates={"x": b.field("x")})
            source = b.finish(accept=b.boolean(True))
        if selection is Selection.EXISTENTIAL:
            assert source.reference_accepts(("a",)) and source.accepts(("a",))
        else:
            with pytest.raises(Undefined, match="undefined guard"):
                source.accepts(("a",))
        with pytest.raises(ResourceLimit):
            source.reference_accepts(("a",), budget=ResourceBudget(max_operations=1))
