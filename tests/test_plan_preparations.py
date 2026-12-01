"""Semantic operands gate internal plans; both kinds of work use one bounded DAG evaluator."""

from dataclasses import replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_weighted_output import lower_view
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContextMismatch, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, Obligation, OperationContract, Ref, explain
from naughtynodes.machine.weighted_output import ELIMINATE_EPSILON
from naughtynodes.models import WeightedTransducer


def test_obligations_gate_shared_internal_plans_and_explanation_keeps_both_edges() -> None:
    context = Context()
    events: list[str] = []
    permitted = False

    def value(name: str, result: int, evaluation: Evaluation) -> int:
        events.append(name)
        return result

    operand = Ref.deferred(
        Call(
            context,
            OperationContract(DefinitionKey("tests", "operand"), (), None),
            (),
            lambda e: value("operand", 2, e),
            lambda _: None,
        )
    )
    internal = Ref.deferred(
        Call(
            context,
            OperationContract(DefinitionKey("tests", "internal"), (None,), None),
            (operand,),
            lambda e: value("internal", e.resolve(operand) * 3, e),
            lambda _: None,
        )
    )

    def verify(evaluation: Evaluation) -> None:
        assert evaluation.resolve(operand) == 2
        events.append("verify")
        if not permitted:
            raise PreconditionError("Not permitted")

    call = Call(
        context,
        OperationContract(DefinitionKey("tests", "outer"), (None,), None),
        (operand,),
        lambda e: value("outer", e.resolve(internal), e),
        lambda _: None,
        obligations=(Obligation(DefinitionKey("tests", "permission"), verify),),
        preparations=(internal, internal),
    )
    root = Ref.deferred(call)
    before = explain(root)
    assert before[-1].dependencies == (0,) and before[-1].preparations == (1, 1)
    with pytest.raises(PreconditionError):
        root.resolve(Evaluation())
    assert events == ["operand", "verify"] and not internal.cached and not root.cached
    permitted = True
    assert root.resolve(Evaluation()) == 6
    assert events == ["operand", "verify", "verify", "internal", "outer"]
    assert [s.definition for s in explain(root)] == [s.definition for s in before]
    with pytest.raises(ContextMismatch):
        replace(call, preparations=(Ref.ready(Context(), None, 0, lambda _: None),))


def test_nested_internal_plans_are_iterative_and_failed_allocations_are_retryable() -> None:
    context = Context()
    operand = Ref.ready(context, None, 0, lambda _: None)
    root = operand
    contract = OperationContract(DefinitionKey("tests", "nested-preparation"), (None,), None)
    for _ in range(1500):
        child = root
        root = Ref.deferred(
            Call(
                context,
                contract,
                (operand,),
                lambda e, child=child: e.resolve(child) + 1,
                lambda _: None,
                preparations=(child,),
            )
        )
    assert len(explain(root)) == 1501
    request = Evaluation()
    with request.allowance(ResourceBudget(max_bytes=2048)), pytest.raises(ResourceLimit, match="bytes"):
        root.resolve(request)
    assert 0 < request.usage.bytes <= 2048 and request.usage.operations > 0 and not root.cached
    assert root.resolve(request) == 1500
    usage = request.usage
    assert root.resolve(request) == 1500 and request.usage == usage
    with pytest.raises(ResourceLimit, match="bytes"):
        root.resolve(Evaluation(ResourceBudget(max_bytes=0)))


def test_impure_preparation_prevents_cross_request_result_reuse() -> None:
    context = Context()
    events: list[int] = []

    def internal(_evaluation: Evaluation) -> int:
        events.append(1)
        return len(events)

    child = Ref.deferred(
        Call(
            context,
            OperationContract(DefinitionKey("tests", "impure-preparation"), (), None, pure=False),
            (),
            internal,
            lambda _: None,
        )
    )
    root = Ref.deferred(
        Call(
            context,
            OperationContract(DefinitionKey("tests", "prepared-value"), (), None),
            (),
            lambda e: e.resolve(child),
            lambda _: None,
            preparations=(child,),
        )
    )
    assert not root.pure
    assert root.resolve(Evaluation()) == 1 and root.resolve(Evaluation()) == 2


def test_weighted_view_explains_epsilon_elimination_before_materialization() -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, target=r, input=None, output=b.word(("a",)), weight=2)
        source = b.finish()
    encoded = lower_view(source.ir)
    steps = explain(encoded)
    internal = next(step for step in steps if step.definition == ELIMINATE_EPSILON.definition)
    assert internal.materializes and internal.index in steps[-1].preparations
    assert steps[-1].dependencies == (0,) and not encoded.reference.cached
    request = Evaluation()
    request.snapshot(encoded)
    assert any(d.code == "materialization" and d.message == str(internal.definition) for d in request.diagnostics)
