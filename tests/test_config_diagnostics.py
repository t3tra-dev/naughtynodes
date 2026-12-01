"""Encoded instruction sites are mapped to original Machine expressions, without granting evidence."""

from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_register_output import lower as lower_output
from naughtynodes.encoded.lowering.from_registers import lower
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.encoded.value_output import kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ResourceLimit, Undefined
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.machine.config import INTEGER, SUBTRACT, ConfigRule, expression_schemas, expression_types
from naughtynodes.machine.config_opt import normalize
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import RegisterMachine, RegisterTransducer


def decrement() -> RegisterMachine[str]:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("count",)) as b:
        q, other = b.state(), b.state()
        b.set_initial(q, values=(3,))
        b.set_final(q)
        # Rule order differs from the CSR order: source row zero comes second.
        b.transition(source=other, target=other, guard=b.boolean(True), updates={"count": b.field("count")})
        b.transition(
            source=q, target=q, guard=b.boolean(True), updates={"count": b.subtract(b.field("count"), b.integer(1))}
        )
        return b.finish(accept=b.boolean(True))


def test_native_failure_maps_rule_order_field_and_expression_to_the_machine_source() -> None:
    source = decrement()
    expected: dict[str, str] | None = None
    for run in (source.reference_accepts, source.accepts):
        evaluation = Evaluation()
        with pytest.raises(Undefined) as failed:
            run(("a",) * 4, evaluation=evaluation)
        details = dict(failed.value.diagnostic.details)
        observed = {
            key: details[key]
            for key in ("position", "location", "rule", "field", "field_name", "stage", "region", "expression", "op")
        }
        assert observed["position"] == "3" and observed["rule"] == "1" and observed["field_name"] == "count"
        assert observed["op"] == str(SUBTRACT)
        assert evaluation.usage.operations > 0 and evaluation.usage.bytes > 0
        if expected is not None:
            assert observed == expected
        expected = observed
    target = lower(source.ir)
    snapshot = Evaluation().snapshot(target)
    assert snapshot.body.source_map is not None
    imported = loads(dumps(target))
    assert Evaluation().snapshot(imported).body.source_map is None
    with pytest.raises(Undefined) as imported_error:
        accepts(imported, (0,) * 4)
    details = dict(imported_error.value.diagnostic.details)
    assert details["position"] == "3" and "instruction" in details
    assert "region" not in details and "op" not in details  # No invented source origin after loading.


@pytest.mark.parametrize("amount", (1, 1 << 10000), ids=("one", "large"))
def test_normalization_retains_the_original_extension_op_as_the_failure_origin(amount: int) -> None:
    domain = FiniteSymbols[str](("a",))
    integer, _ = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.config", "decrement"), (integer,), integer, stage=STAGE)

    def expand(
        rw: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, request: Evaluation
    ) -> Value[object]:
        request.consume(operations=1)
        core = expression_schemas(domain.context)
        one = rw.op(core[INTEGER], attributes=(("value", amount),))
        return rw.op(core[SUBTRACT], args[0], one)

    rule = ConfigRule(schema, lambda args, _attrs, _e: cast(int, args[0]) - amount, normalize=expand, total=True)
    with RegisterMachine.builder(input_domain=domain, fields=("n",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"n": b.expression(schema, b.field("n"))})
        source = b.finish(accept=b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    original = relation.program.region.operations[relation.program.rules[0].updates[0].index].origin
    normalized = RegisterMachine(domain, ("n",), normalize(source.ir))
    for run in (source.reference_accepts, source.accepts, normalized.reference_accepts, normalized.accepts):
        with pytest.raises(Undefined) as error:
            run(("a",))
        details = dict(error.value.diagnostic.details)
        assert details["op"] == str(schema.definition)
        assert details["region"] == original.region and details["expression"] == str(original.expression)

    if amount > 1:
        from naughtynodes._native import RegisterTable
        from naughtynodes.foundation.native import limits, native_errors

        encoded = Evaluation().snapshot(lower(source.ir))
        table = encoded.body.data
        assert isinstance(table, RegisterTable)
        request = Evaluation(ResourceBudget(max_bytes=2048))
        with pytest.raises(ResourceLimit) as failure, native_errors(request, encoded.body.source_map):
            table.run((0,), limits(request))
        site = dict(failure.value.diagnostic.details)
        # The allocation fails inside the newly emitted integer literal, not at the macro's root.
        assert site["op"] == str(schema.definition) and site["region"] == original.region
        assert site["expression"] == str(original.expression)
        assert 0 < request.usage.bytes <= 2048


def test_output_config_failures_have_the_same_source_sites_in_reference_native_and_stream() -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterTransducer.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"n": b.subtract(b.field("n"), b.integer(1))})
        source = b.finish(accept=b.boolean(True))
    reference: dict[str, str] | None = None
    for run in (source.reference_transduce, source.transduce):
        with pytest.raises(Undefined) as error:
            run(("a", "a"))
        details = dict(error.value.diagnostic.details)
        compared = {name: details[name] for name in ("position", "region", "expression", "op", "field_name")}
        if reference is not None:
            assert compared == reference
        reference = compared
    stream = source.stream()
    stream.feed(("a",))
    with pytest.raises(Undefined) as error:
        stream.feed(("a",))
    assert dict(error.value.diagnostic.details)["position"] == "1"
    assert stream.closed
    target = lower_output(source.ir)
    evaluation = Evaluation(ResourceBudget(max_operations=200))
    # Use a long word to exhaust execution after construction is already cached.
    Evaluation().snapshot(target)
    with pytest.raises(ResourceLimit) as exhausted:
        kernels().run(target, (0,) * 1000, evaluation)
    assert evaluation.usage.operations > 0
    assert exhausted.value.diagnostic.code == "ResourceLimit"
