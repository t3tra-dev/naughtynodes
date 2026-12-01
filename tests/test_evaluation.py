"""Plans stay deferred, validate results, and never cache failed evaluations."""

from typing import assert_type

import pytest

from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import (
    Call,
    Evaluation,
    OperationContract,
    OptimizationContract,
    Ref,
    ResourceBudget,
)
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor


def test_shared_dependencies_execute_once_and_failures_are_retryable() -> None:
    context = Context()
    calls: list[str] = []

    def child(evaluation: Evaluation) -> int:
        calls.append("child")
        return 7

    leaf = Ref.deferred(
        Call(context, OperationContract(DefinitionKey("tests", "child"), (), None), (), child, lambda _: None)
    )

    def parent(evaluation: Evaluation) -> int:
        calls.append("parent")
        evaluation.consume(states=2)
        return leaf.resolve(evaluation) + leaf.resolve(evaluation)

    plan = Ref.deferred(
        Call(
            context,
            OperationContract(DefinitionKey("tests", "parent"), (None, None), None),
            (leaf, leaf),
            parent,
            lambda _: None,
        )
    )
    assert calls == []
    with pytest.raises(ResourceLimit):
        plan.resolve(Evaluation(ResourceBudget(max_states=1)))
    assert calls == ["child", "parent"]
    assert plan.resolve(Evaluation()) == 14
    assert plan.resolve(Evaluation()) == 14
    assert calls == ["child", "parent", "parent"]


def test_cycle_is_rejected_without_leaking_evaluation_state() -> None:
    context = Context()
    holder: list[Ref[int]] = []

    def recursive(evaluation: Evaluation) -> int:
        return holder[0].resolve(evaluation)

    reference = Ref.deferred(
        Call(context, OperationContract(DefinitionKey("tests", "recursive"), (), None), (), recursive, lambda _: None)
    )
    holder.append(reference)
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="Cyclic"):
        reference.resolve(evaluation)
    assert Ref.ready(context, None, 3, lambda _: None).resolve(evaluation) == 3


def test_wrong_stage_and_context_results_are_not_cached(acceptor: ExistentialAcceptor[str]) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    attempts: list[int] = []

    def wrong(evaluation: Evaluation) -> Snapshot[MachineBody]:
        attempts.append(1)
        return snapshot

    reference = Ref.deferred(
        Call(
            acceptor.context,
            OperationContract(DefinitionKey("tests", "wrong"), (), ENCODED_STAGE),
            (),
            wrong,
            lambda _: None,
        )
    )
    for _ in range(2):
        with pytest.raises(ContractError, match="declared context and IR stage"):
            reference.resolve(Evaluation())
    assert len(attempts) == 2
    with pytest.raises(ContractError):
        Ref.ready(Context(), STAGE, snapshot, lambda _: None)
    with pytest.raises(ContractError):
        OptimizationContract(DefinitionKey("tests", "invalid-opt"), (STAGE,), ENCODED_STAGE)


def test_product_and_lowering_compose_without_running_kernels(acceptor: ExistentialAcceptor[str]) -> None:
    product = automata.product(acceptor, acceptor)
    assert_type(product, ExistentialAcceptor[str])
    encoded = compiler.lower(product, to=EncodedIR)
    assert_type(encoded, EncodedIR)
    # A zero-work request still fails: neither composition nor route selection executed a kernel.
    with pytest.raises(ResourceLimit, match="operations"):
        Evaluation(ResourceBudget(max_operations=0)).snapshot(encoded)
    assert len(list(product.transitions(0))) == 2
    assert Evaluation().snapshot(encoded).stage == ENCODED_STAGE
    assert Evaluation().snapshot(compiler.lower(acceptor, to=EncodedIR)).stage == ENCODED_STAGE


def test_product_rejects_incompatible_domains_before_evaluation(acceptor: ExistentialAcceptor[str]) -> None:
    for context in (acceptor.context, Context()):
        alphabet = FiniteSymbols(["0", "1"], context=context)
        with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
            state = builder.state()
            builder.set_initial(state)
            other = builder.finish()
        expected = ContractError if context is acceptor.context else ContextMismatch
        with pytest.raises(expected):
            automata.product(acceptor, other)


def test_cached_snapshots_still_obey_each_requests_budget(acceptor: ExistentialAcceptor[str]) -> None:
    assert len(list(acceptor.transitions(0))) == 2
    with pytest.raises(ResourceLimit, match="states"):
        list(acceptor.transitions(0, budget=ResourceBudget(max_states=0)))
    assert len(list(acceptor.transitions(0, budget=ResourceBudget(max_states=1, max_transitions=2)))) == 2


def test_impure_operations_do_not_reuse_results() -> None:
    calls: list[int] = []

    def run(evaluation: Evaluation) -> int:
        calls.append(1)
        return len(calls)

    reference = Ref.deferred(
        Call(
            Context(),
            OperationContract(DefinitionKey("tests", "impure"), (), None, pure=False),
            (),
            run,
            lambda _: None,
        )
    )
    assert reference.resolve(Evaluation()) == 1
    assert reference.resolve(Evaluation()) == 2

    parent = Ref.deferred(
        Call(
            reference.context,
            OperationContract(DefinitionKey("tests", "impure-dependency"), (None,), None),
            (reference,),
            lambda evaluation: reference.resolve(evaluation),
            lambda _: None,
        )
    )
    assert parent.resolve(Evaluation()) == 3
    assert parent.resolve(Evaluation()) == 4


def test_plan_rejects_operand_stage_and_context_mismatches(acceptor: ExistentialAcceptor[str]) -> None:
    contract = OperationContract(DefinitionKey("tests", "stage-check"), (ENCODED_STAGE,), None)
    with pytest.raises(ContractError, match="wrong IR stage"):
        Call[int](acceptor.context, contract, (acceptor.ir.reference,), None, lambda _: None)
    contract = OperationContract(DefinitionKey("tests", "context-check"), (STAGE,), None)
    with pytest.raises(ContextMismatch):
        Call[int](Context(), contract, (acceptor.ir.reference,), None, lambda _: None)


def test_deep_dags_are_iterative_and_shared_dependencies_execute_once(acceptor: ExistentialAcceptor[str]) -> None:
    machine = acceptor
    for _ in range(600):
        machine = automata.product(machine, acceptor)
    assert machine.accepts(("0", "1"))
    context = Context()
    current = Ref.ready(context, None, 0, lambda _: None)
    for _ in range(5000):
        child = current

        def increment(evaluation: Evaluation, child: Ref[int] = child) -> int:
            return child.resolve(evaluation) + 1

        current = Ref.deferred(
            Call(
                context,
                OperationContract(DefinitionKey("tests", "deep"), (None,), None),
                (child,),
                increment,
                lambda _: None,
            )
        )
    evaluation = Evaluation()
    assert current.resolve(evaluation) == 5000
    assert evaluation.usage.operations > 5000  # Scheduling work accompanies callback execution.
    assert evaluation.usage.bytes > 0


def test_native_failure_charges_consumption_before_same_request_retry(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.operations import accepts

    evaluation = Evaluation(ResourceBudget(max_operations=16))
    with pytest.raises(ResourceLimit, match="native operations"):
        accepts(acceptor.ir, (0,) * 10, evaluation)
    assert evaluation.usage.operations == 16
    assert evaluation.remaining.max_operations == 0
    with pytest.raises(ResourceLimit):
        accepts(acceptor.ir, (), evaluation)
    assert evaluation.usage.operations == 16
    assert accepts(acceptor.ir, (0,) * 10, Evaluation())


def test_native_state_failure_preserves_all_resource_counters(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.operations import accepts

    combined = automata.product(acceptor, acceptor)
    evaluation = Evaluation(ResourceBudget(max_states=1))
    with pytest.raises(ResourceLimit, match="native states"):
        accepts(combined.ir, (), evaluation)
    assert evaluation.usage.operations > 0
    assert evaluation.usage.states == 1


def test_native_transition_failure_reports_temporary_states_and_edges(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.machine.operations import accepts

    combined = automata.product(acceptor, acceptor)
    evaluation = Evaluation(ResourceBudget(max_transitions=3))
    with pytest.raises(ResourceLimit, match="native transitions"):
        accepts(combined.ir, (), evaluation)
    assert evaluation.usage.operations > 1
    assert evaluation.usage.states == 2  # The resident state plus one expanded view state.
    assert evaluation.usage.transitions == 3  # Two resident edges plus the first emitted edge.
    assert evaluation.remaining.max_transitions == 0


@pytest.mark.parametrize("encoded", [False, True])
def test_late_invalid_symbol_keeps_native_consumption(acceptor: ExistentialAcceptor[str], encoded: bool) -> None:
    from naughtynodes.encoded.operations import acceptance_kernels as encoded_kernels
    from naughtynodes.machine.operations import acceptance_kernels as machine_kernels

    evaluation = Evaluation()
    if encoded:
        table = compiler.lower(acceptor, to=EncodedIR)
        evaluation.snapshot(table)

        def run() -> bool:
            return encoded_kernels().run(table, (0,) * 100 + (2,), evaluation)
    else:

        def run() -> bool:
            return machine_kernels().run(acceptor.ir, (0,) * 100 + (2,), evaluation)

    before = evaluation.usage.operations
    with pytest.raises(ContractError, match="outside") as error:
        run()
    assert evaluation.usage.operations >= before + 102
    assert error.value.diagnostic.code == "input-domain"
    assert int(dict(error.value.diagnostic.details)["operations"]) >= 102
    assert any(item.code == "input-domain" for item in evaluation.diagnostics)


def test_failed_native_minimization_reports_partial_graph_work(alphabet: FiniteSymbols[str]) -> None:
    from naughtynodes._native import minimize
    from naughtynodes.foundation.native import limits, native_errors
    from naughtynodes.machine.operations import materialize

    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q = b.state()
        b.set_initial(q)
        b.transition(source=q, input=None, target=q)
        source = b.finish()
    request = Evaluation()
    storage = materialize(source.ir, request)
    before = request.usage
    with pytest.raises(ContractError, match="epsilon-free") as failure:
        with native_errors(request):
            minimize(storage, limits(request))
    # Validation may reject an epsilon edge before allocating a copied edge.
    # Every kind of work actually reported by native must still reach Python.
    after = request.usage
    assert after.operations > before.operations and after.states > before.states and after.bytes > before.bytes
    recorded = dict(failure.value.diagnostic.details)
    for name in ("operations", "states", "transitions", "bytes"):
        assert int(recorded[name]) == getattr(after, name) - getattr(before, name)


@pytest.mark.parametrize("invalid", [-1, 1 << 40, True])
def test_native_argument_conversion_failures_are_diagnostics(acceptor: ExistentialAcceptor[str], invalid: int) -> None:
    from naughtynodes.machine.operations import accepts

    request = Evaluation()
    with pytest.raises(ContractError) as error:
        accepts(acceptor.ir, (0,) * 100 + (invalid,), request)
    assert error.value.diagnostic.code == "input-domain"
    assert request.usage.operations >= 102
