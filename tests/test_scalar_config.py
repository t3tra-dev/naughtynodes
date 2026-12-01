from itertools import product
from typing import cast

import pytest

from naughtynodes.algebra import IntegerSymbols
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.encoded.lowering.from_registers import lower, supports
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.config import ConfigField
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.models import RegisterMachine
from naughtynodes.properties import FiniteConfigurations, FiniteControl, Proven, Refuted, Unknown, check


def repeated(domain: InputDomain[int]) -> RegisterMachine[int]:
    last = ConfigField("last", domain.type)
    seen = ConfigField.boolean("seen", domain.context)
    with RegisterMachine.builder(input_domain=domain, fields=(last, seen)) as b:
        q = b.state()
        b.set_initial(q, values=(0, False))
        b.set_final(q)
        current = b.input_value(at_end=0)
        b.transition(
            source=q,
            target=q,
            guard=b.either(b.negate(b.field(seen)), b.same_symbol(b.field(last), current)),
            updates={"last": current, "seen": b.boolean(True)},
        )
        return b.finish(accept=b.field(seen))


def test_non_enumerated_input_values_are_retained_and_compared() -> None:
    domain = IntegerSymbols()
    source = repeated(domain)
    assert domain.context.domain_size(domain.type) is None
    for length in range(4):
        for word in product((-(2**100), 0, 2**100), repeat=length):
            assert source.accepts(word) == source.reference_accepts(word) == (bool(word) and len(set(word)) == 1)
    assert isinstance(check(source, FiniteControl), Proven)
    assert isinstance(check(source, FiniteConfigurations), Refuted)
    assert isinstance(check(source, FINITE_REACHABLE), Unknown)
    assert not supports(source.ir)
    with pytest.raises(MissingImplementation, match="register"):
        lower(source.ir)
    failed = Evaluation()
    with pytest.raises(ContractError, match="integer event"):
        source.accepts((0,) * 101 + (cast(int, True),), evaluation=failed)
    assert failed.usage.operations >= 102
    with pytest.raises(ResourceLimit):
        source.accepts((2**100000,), budget=ResourceBudget(max_bytes=0))


def test_finite_scalar_values_do_not_imply_an_input_enumerator_and_updates_are_simultaneous() -> None:
    domain = IntegerSymbols(minimum=-(2**63), maximum=2**63 - 1)
    x, y = ConfigField("x", domain.type), ConfigField("y", domain.type)
    with RegisterMachine.builder(input_domain=domain, fields=(x, y)) as b:
        q = b.state()
        b.set_initial(q, values=(1, 2))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.field(y), "y": b.field(x)})
        source = b.finish(accept=b.same_symbol(b.field(x), b.symbol_value(2)))
    assert isinstance(check(source, FiniteConfigurations), Proven)
    assert isinstance(check(source, FINITE_REACHABLE), Proven)
    assert domain.context.domain_size(domain.type) is None
    assert [source.accepts((0,) * n) for n in range(5)] == [False, True, False, True, False]
    with pytest.raises(ContractError):
        source.accepts((2**63,))
    other = IntegerSymbols()
    with RegisterMachine.builder(input_domain=other, fields=("x",)) as second:
        with pytest.raises(ConstructionError):
            second.set_initial(q, values=(1,))


def test_external_symbolic_input_adapter_reuses_the_same_nominal_domain() -> None:
    from nn_demo.symbolic import IntegerInputs, Intervals, integer_domain

    from naughtynodes.foundation import Context

    domain = IntegerInputs(integer_domain(Context()))
    predicate = Intervals(domain.type, ((-10, 10),))
    source = repeated(domain)
    assert source.ir.schema.input == predicate.domain
    assert source.accepts((-9, -9))
    assert not source.accepts((-9, -8))
    assert isinstance(check(source, FiniteConfigurations), Proven)
    assert isinstance(check(source, FINITE_REACHABLE), Proven)
    assert domain.context.domain_size(domain.type) is None
