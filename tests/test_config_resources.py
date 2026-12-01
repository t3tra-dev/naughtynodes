import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import ResourceUsage
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import abstract_values, conserved_sum
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.models import RegisterMachine


def doubling(bits: int) -> RegisterMachine[str]:
    with RegisterMachine.builder(input_domain=FiniteSymbols[str](("a",)), fields=("x",)) as b:
        q = b.state()
        b.set_initial(q, values=(1 << bits,))
        b.set_final(q)
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.add(x, x)})
        return b.finish(accept=b.boolean(True))


def test_reference_integer_work_and_storage_scale_and_fail_partway():
    usages: list[ResourceUsage] = []
    for bits in (8, 1_000_000):
        machine = doubling(bits)
        request = Evaluation()
        assert machine.reference_accepts(("a",), evaluation=request)
        usages.append(request.usage)
        with pytest.raises(ResourceLimit):
            machine.reference_accepts(("a",), budget=ResourceBudget(max_bytes=0))
    assert usages[1].operations > usages[0].operations + 30_000
    assert usages[1].bytes > usages[0].bytes + 100_000
    machine = doubling(8)
    request = Evaluation(ResourceBudget(max_bytes=usages[0].bytes - 1))
    with pytest.raises(ResourceLimit):
        machine.reference_accepts(("a",), evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
    request = Evaluation()
    with pytest.raises(ContractError):
        machine.reference_accepts(("a",) * 100 + ("invalid",), evaluation=request)
    assert request.usage.operations >= 101


def test_abstract_integer_work_and_intermediate_storage_are_budgeted() -> None:
    relation = Evaluation().snapshot(doubling(0)).body.relation
    assert isinstance(relation, RegisterRelation)
    program = relation.program
    root = program.rules[0].updates[0].index
    usages: list[ResourceUsage] = []
    for bits in (8, 1_000_000):
        value = 1 << bits
        request = Evaluation()
        result = abstract_values(program.region, (Interval(value, value),), 0, request, roots=(root,))
        assert result[root] == Interval(value * 2, value * 2)
        usages.append(request.usage)
    assert usages[1].operations > usages[0].operations + 30_000
    assert usages[1].bytes > usages[0].bytes + 200_000
    value = 1 << 1_000_000
    request = Evaluation(ResourceBudget(max_bytes=512))
    with pytest.raises(ResourceLimit):
        abstract_values(program.region, (Interval(value, value),), 0, request, roots=(root,))
    assert request.usage.operations > 0 and 0 < request.usage.bytes <= 512
    # A failed analysis does not mutate the region or leave a partial reusable value table.
    assert abstract_values(program.region, (Interval(1, 1),), 0, Evaluation(), roots=(root,))[root] == Interval(2, 2)


def test_conservation_analysis_charges_large_temporary_constants() -> None:
    usages: list[ResourceUsage] = []
    for bits in (8, 1_000_000):
        with RegisterMachine.builder(input_domain=FiniteSymbols(("a",)), fields=("x",)) as b:
            q = b.state()
            b.set_initial(q, values=(1,))
            b.set_final(q)
            large = b.integer(1 << bits)
            update = b.subtract(b.add(b.field("x"), large), large)
            b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": update})
            machine = b.finish(accept=b.boolean(True))
        relation = Evaluation().snapshot(machine).body.relation
        assert isinstance(relation, RegisterRelation)
        request = Evaluation()
        assert conserved_sum(relation.program, request) == 1
        usages.append(request.usage)
        if bits > 8:
            limited = Evaluation(ResourceBudget(max_bytes=4096))
            with pytest.raises(ResourceLimit):
                conserved_sum(relation.program, limited)
            assert limited.usage.operations > 0 and limited.usage.bytes > 0
    assert usages[1].operations > usages[0].operations + 30_000
    assert usages[1].bytes > usages[0].bytes + 100_000
