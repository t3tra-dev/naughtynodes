"""Configuration search uses the value representation's identity, not Python equality."""

from dataclasses import dataclass
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.ir import Attribute
from naughtynodes.machine.config import ConfigField, ConfigRule, ValueEncoding, expression_types
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import RegisterMachine
from naughtynodes.transition import Consumption


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("reference", (False, True))
def test_distinguishable_values_are_not_merged_by_python_cross_type_equality(reverse: bool, reference: bool) -> None:
    domain = FiniteSymbols(("a",))
    kind = domain.context.intern_type(DefinitionKey("tests.config-identity", "tagged"), object)
    flag = OpSchema(DefinitionKey("tests.config-identity", "flag"), (), kind, stage=STAGE)
    zero = OpSchema(DefinitionKey("tests.config-identity", "zero"), (), kind, stage=STAGE)
    integer = OpSchema(
        DefinitionKey("tests.config-identity", "is-int"), (kind,), expression_types(domain.context)[1], stage=STAGE
    )
    rules = (
        ConfigRule(flag, lambda _a, _b, _e: False, total=True),
        ConfigRule(zero, lambda _a, _b, _e: 0, total=True),
        ConfigRule(integer, lambda a, _b, _e: type(a[0]) is int, total=True),
    )
    encoding = ValueEncoding(kind, lambda v, _e: type(v) in (int, bool), key=lambda v, _e: cast(int | bool, v))
    field = ConfigField("value", kind)
    with RegisterMachine.builder(
        input_domain=domain, fields=(field,), values=(encoding,), expressions=rules
    ) as builder:
        q = builder.state()
        builder.set_initial(q, values=(False,))
        builder.set_final(q)
        for op in (zero, flag) if reverse else (flag, zero):
            builder.transition(
                source=q, target=q, guard=builder.boolean(True), updates={"value": builder.expression(op)}
            )
        machine = builder.finish(accept=builder.expression(integer, builder.field(field)))
    run = machine.reference_accepts if reference else machine.accepts
    assert run(("a",))


@dataclass(frozen=True, slots=True, eq=False)
class Alias:
    value: int


def test_equivalent_allocations_close_epsilon_cycles_through_the_declared_key() -> None:
    domain = FiniteSymbols(("a",))
    kind = domain.context.intern_type(DefinitionKey("tests.config-identity", "alias"), Alias)
    refresh = OpSchema(DefinitionKey("tests.config-identity", "refresh"), (kind,), kind, stage=STAGE)
    encoding = ValueEncoding(kind, lambda v, _e: type(v) is Alias, key=lambda v, _e: cast(Alias, v).value)
    field = ConfigField("value", kind)
    with RegisterMachine.builder(
        input_domain=domain,
        fields=(field,),
        values=(encoding,),
        expressions=(ConfigRule(refresh, lambda a, _b, _e: Alias(cast(Alias, a[0]).value), total=True),),
    ) as builder:
        q = builder.state()
        builder.set_initial(q, values=(Alias(7),))
        builder.transition(
            source=q,
            target=q,
            guard=builder.boolean(True),
            updates={"value": builder.expression(refresh, builder.field(field))},
            consumption=Consumption.EPSILON,
        )
        machine = builder.finish(accept=builder.boolean(False))
    assert not machine.reference_accepts((), budget=ResourceBudget(max_states=10))
    assert not machine.accepts((), budget=ResourceBudget(max_states=10))


def test_key_construction_is_budgeted_and_rejects_mutable_or_opaque_keys() -> None:
    domain = FiniteSymbols(("a",)).type
    encoding = ValueEncoding(domain, lambda v, _e: type(v) is tuple, key=lambda v, _e: cast(Attribute, v))
    short = Evaluation()
    encoding.identity((0,), short)
    value = tuple(range(1000))
    limited = Evaluation(ResourceBudget(max_bytes=short.usage.bytes))
    with pytest.raises(ResourceLimit):
        encoding.identity(value, limited)
    assert limited.usage.operations > 0 and limited.usage.bytes > 0
    complete = Evaluation()
    encoding.contains(value, complete)
    before = complete.usage.operations
    encoding.identity(value, complete)
    assert complete.usage.operations - before >= len(value)
    invalid = ValueEncoding(domain, lambda v, _e: type(v) is int, key=lambda _v, _e: cast(Attribute, []))
    with pytest.raises(ContractError):
        invalid.identity(0, Evaluation())
