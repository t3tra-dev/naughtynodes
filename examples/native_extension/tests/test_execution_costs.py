import pytest
from nn_native_demo.execution import CSR, DENSE, execution

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.models import ExistentialAcceptor


def sparse() -> EncodedIR:
    domain = FiniteSymbols(tuple(map(str, range(64))))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        states = [b.state() for _ in range(20)]
        b.set_initial(states[0])
        b.set_final(states[0])
        for state in states:
            b.transition(source=state, input=b.symbol("0"), target=state)
        return Compiler().lower(b.finish().ir, to=EncodedIR)


def selected(evaluation: Evaluation) -> str:
    return [item.message for item in evaluation.diagnostics if item.code == "selected-execution"][-1]


def test_query_frequency_selects_and_materializes_only_the_chosen_layout() -> None:
    source = sparse()
    runtime = execution()
    single = runtime.plan(source)
    repeated = runtime.plan(source, workload=Workload(queries=1000))
    assert not source.reference.cached
    one = Evaluation()
    assert single.run((0,) * 4, one)
    assert selected(one) == str(CSR)
    assert not any(item.code == "materialization" and "pack-dense" in item.message for item in one.diagnostics)
    many = Evaluation()
    assert repeated.run((0,) * 4, many)
    assert selected(many) == str(DENSE)
    assert any(item.code == "materialization" and "pack-dense" in item.message for item in many.diagnostics)
    again = Evaluation()
    assert not repeated.run((1,), again)
    assert not any(item.code == "materialization" for item in again.diagnostics)


def test_budget_filters_estimates_and_counts_failed_trials() -> None:
    source = sparse()
    baseline = Evaluation()
    baseline.snapshot(source)
    request = Evaluation(ResourceBudget(max_bytes=baseline.usage.bytes + 2048))
    assert execution().plan(source, workload=Workload(queries=1000)).run((0,) * 4, request)
    assert selected(request) == str(CSR)
    assert any(item.code == "excluded-execution" and "bytes" in str(item.details) for item in request.diagnostics)
    limited = Evaluation(ResourceBudget(max_operations=1))
    with pytest.raises(ResourceLimit):
        execution().plan(source).run((0,), limited)
    assert limited.usage.operations == 1


def test_unknown_is_not_free_and_failed_precondition_trials_share_the_request() -> None:
    from naughtynodes.encoded.acceptor import FINITE_TABLE
    from naughtynodes.encoded.operations import acceptance_kernels
    from naughtynodes.foundation import DefinitionKey

    runtime = execution()
    runtime.register(
        DefinitionKey("tests", "unknown-cost"),
        EncodedIR,
        acceptance_kernels(),
        supports=lambda ir: ir.layout == FINITE_TABLE,
        priority=100,
        estimate=lambda _s, _t, _a, _w, _e: CostEstimate(),
    )
    request = Evaluation()
    assert runtime.plan(sparse()).run((0,), request)
    assert selected(request) == str(CSR)
    assert any(dict(d.details).get("operations") == "None" for d in request.diagnostics)
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=final)
        b.transition(source=final, input=b.symbol("a"), target=final)
        ir = Compiler().lower(b.finish().ir, to=EncodedIR)
    failed_trial = Evaluation()
    assert execution().plan(ir, workload=Workload(queries=1000)).run((0,) * 10, failed_trial)
    assert selected(failed_trial) == str(CSR)
    assert any(d.code == "excluded-execution" and "not proven" in str(d.details) for d in failed_trial.diagnostics)
    assert any(d.code == "selected-checker" for d in failed_trial.diagnostics)
    assert failed_trial.usage.operations > 10


def test_config_determinization_participates_in_cost_selection() -> None:
    from naughtynodes.models import CounterMachine

    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.less(b.counter, b.integer(4)), update=b.add(b.counter, b.integer(1)))
        b.transition(source=q, target=q, guard=b.less(b.counter, b.integer(3)), update=b.add(b.counter, b.integer(2)))
        machine = b.finish(accept=b.boolean(True))
    runtime = execution()
    # Compare both direct config determinization and unfolding before choosing
    # a layout. The default bounded lookahead need not discover every route.
    runtime.lookahead = 128
    query = runtime.plan(machine.ir, workload=Workload(queries=1000))
    request = Evaluation()
    assert query.run((0,) * 4, request)
    assert selected(request) == str(DENSE)
    assert not query.run((0,) * 5, Evaluation())
    transformations = [d.message for d in request.diagnostics if d.code == "selected-preparation"]
    assert not any("unfold" in name for name in transformations)
    assert any("determinize" in name for name in transformations)
    assert any("pack-dense" in name for name in transformations)
