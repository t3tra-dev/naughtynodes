from collections.abc import Hashable
from dataclasses import replace
from itertools import product
from typing import cast

import pytest

from naughtynodes._native import ScalarDomain as NativeScalarDomain
from naughtynodes._native import ScalarInstruction, ScalarOpcode, ScalarProgram
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import ScalarDomain
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.encoded.value_output import STORAGE, ValueLayout, kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit, Undefined
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.foundation.native import to_integer
from naughtynodes.machine.config import ConfigField, ConfigRule
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import RegisterTransducer
from naughtynodes.transition import Selection


def delayed[S: Hashable](domain: ScalarDomain[S], initial: S) -> RegisterTransducer[S, S]:
    last = ConfigField("last", domain.type)
    with RegisterTransducer.builder(input_domain=domain, fields=(last,)) as b:
        start, active = b.state(), b.state()
        b.set_initial(start, values=(initial,))
        b.set_final(start)
        b.set_final(active, output=b.emit(b.field(last)))
        event = b.input_value(at_end=initial)
        for source in (start, active):
            b.transition(
                source=source,
                target=active,
                guard=b.boolean(True),
                updates={"last": event},
                output=b.emit() if source == start else b.emit(b.field(last)),
            )
        return b.finish(accept=b.at_end())


def test_input_values_and_terminal_flush_use_the_same_surface_api_for_finite_and_integer_domains() -> None:
    integers = IntegerSymbols()
    source = delayed(integers, 0)
    assert integers.context.domain_size(integers.type) is None
    for size in range(4):
        for word in product((-(2**150), 0, 2**200), repeat=size):
            assert source.transduce(word) == source.reference_transduce(word) == word
    finite = delayed(FiniteSymbols[str](("a", "b")), "a")
    for size in range(4):
        for word in product(("a", "b"), repeat=size):
            assert finite.transduce(word) == finite.reference_transduce(word) == word
    target = Compiler().lower(source, to=EncodedIR)
    snapshot = Evaluation().snapshot(target)
    assert isinstance(snapshot.body.data, ValueLayout)
    assert target.schema == source.ir.schema


def test_simultaneous_updates_and_emissions_read_old_fields_and_terminal_reads_new_fields() -> None:
    domain = IntegerSymbols()
    left, right = ConfigField("left", domain.type), ConfigField("right", domain.type)
    seen = ConfigField.boolean("seen", domain.context)
    with RegisterTransducer.builder(input_domain=domain, fields=(left, right, seen)) as b:
        q = b.state()
        b.set_initial(q, values=(11, -22, False))
        b.set_final(q, output=b.emit(b.field(left), b.field(right)))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"left": b.field(right), "right": b.field(left), "seen": b.boolean(True)},
            output=b.emit(b.field(left), b.field(right), b.input_value(at_end=0)),
        )
        source = b.finish(accept=b.field(seen))
    assert source.transduce(()) is source.reference_transduce(()) is None
    assert source.transduce((99,)) == source.reference_transduce((99,)) == (11, -22, 99, -22, 11)
    assert source.transduce((99, 88)) == (11, -22, 99, -22, 11, 88, 11, -22)


def test_empty_output_and_rejection_stay_distinct_and_eof_is_not_an_input_symbol() -> None:
    with RegisterTransducer.builder(input_domain=FiniteSymbols[str](()), fields=("n",)) as empty_builder:
        q = empty_builder.state()
        empty_builder.set_initial(q, values=(0,))
        empty_builder.set_final(q)
        empty = empty_builder.finish(accept=empty_builder.at_end())
    assert empty.transduce(()) == empty.reference_transduce(()) == ()
    domain = IntegerSymbols()
    last = ConfigField("last", domain.type)
    with RegisterTransducer.builder(input_domain=domain, fields=(last,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        value = b.input_value(at_end=-9)
        b.transition(source=q, target=q, guard=b.symbol(-9), updates={"last": value})
        source = b.finish(accept=b.both(b.negate(b.symbol(-9)), b.same_symbol(value, b.symbol_value(-9))))
    for word, expected in (((), ()), ((-9,), ()), ((0,), None), ((-9, 0), None)):
        assert source.transduce(word) == source.reference_transduce(word) == expected


def test_priority_and_unique_selection_have_distinct_overlap_behavior() -> None:
    domain = IntegerSymbols()
    last = ConfigField("last", domain.type)
    for selection in (Selection.UNIQUE, Selection.PRIORITY):
        with RegisterTransducer.builder(input_domain=domain, fields=(last,), selection=selection) as b:
            q = b.state()
            b.set_initial(q, values=(0,))
            b.set_final(q)
            for value in (7, 9):
                b.transition(
                    source=q,
                    target=q,
                    guard=b.boolean(True),
                    updates={"last": b.field(last)},
                    output=b.emit(b.symbol_value(value)),
                )
            source = b.finish(accept=b.boolean(True))
        if selection is Selection.UNIQUE:
            for run in (source.transduce, source.reference_transduce):
                with pytest.raises(ContractError, match="overlap"):
                    run((0,))
        else:
            assert source.transduce((0,)) == source.reference_transduce((0,)) == (7,)


def test_native_and_reference_failures_keep_spent_work_and_failed_lowering_is_not_published() -> None:
    domain = IntegerSymbols()
    with RegisterTransducer.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(100,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"n": b.subtract(b.field("n"), b.integer(1))})
        source = b.finish(accept=b.boolean(True))
    for run in (source.transduce, source.reference_transduce):
        spent: list[int] = []
        for length in (101, 10_001):
            request = Evaluation()
            with pytest.raises(Undefined, match="negative natural field|field domain"):
                run((0,) * length, evaluation=request)
            assert request.usage.transitions >= 101 and request.usage.bytes > 0
            spent.append(request.usage.operations)
        assert spent[1] > spent[0]
    plan = lower(source.ir)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(plan)
    assert not plan.reference.cached
    assert isinstance(Evaluation().snapshot(plan).body.data, ValueLayout)
    copy = delayed(domain, 0)
    small, large = Evaluation(), Evaluation()
    assert copy.transduce((1,), evaluation=small) == (1,)
    huge = 1 << 100_000
    assert copy.transduce((huge,), evaluation=large) == (huge,)
    assert large.usage.operations > small.usage.operations and large.usage.bytes > small.usage.bytes
    with pytest.raises(ResourceLimit):
        copy.transduce((huge,), budget=ResourceBudget(max_bytes=0))


def test_value_emission_checks_nominal_types_and_scope_and_layout_checks_schema() -> None:
    domain = IntegerSymbols(minimum=-10, maximum=10)
    last = ConfigField("last", domain.type)
    with RegisterTransducer.builder(input_domain=domain, fields=(last,)) as b:
        with pytest.raises(ContractError):
            b.emit(b.integer(1))  # Same Python type does not erase the semantic domain.
        with RegisterTransducer.builder(input_domain=domain, fields=(last,)) as other:
            foreign = other.emit(other.field(last))
            with pytest.raises(ConstructionError):
                b.emit(other.field(last))
            with pytest.raises(ConstructionError):
                b.set_final(b.state(), output=foreign)
    source = delayed(domain, 0)
    with pytest.raises(ContractError):
        source.transduce((11,))
    target = lower(source.ir)
    snapshot = Evaluation().snapshot(target)
    payload = snapshot.body.data
    assert isinstance(payload, ValueLayout)
    with pytest.raises(ContractError):
        STORAGE.publish(
            (replace(source.ir.schema, terminal=DefinitionKey("test", "wrong")), domain.type),
            payload,
            trusted_native=True,
        )
    request = Evaluation()
    with pytest.raises(ContractError):
        kernels().run(target, (cast(int, True),), request)


def test_emission_only_extension_roots_are_normalized_before_native_encoding() -> None:
    domain = IntegerSymbols()
    schema = OpSchema(DefinitionKey("test.config", "identity-value"), (domain.type,), domain.type, stage=STAGE)

    def evaluate(args: tuple[object, ...], _attributes: Attributes, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1)
        return cast(int, args[0])

    def normalize(
        _rewriter: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, evaluation: Evaluation
    ) -> Value[object]:
        evaluation.consume(operations=1)
        return args[0]

    rule = ConfigRule(schema, evaluate, normalize=normalize)
    last = ConfigField("last", domain.type)
    with RegisterTransducer.builder(input_domain=domain, fields=(last,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.expression(schema, b.field(last))))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"last": b.input_value(at_end=0)},
            output=b.emit(b.expression(schema, b.input_value(at_end=0))),
        )
        source = b.finish(accept=b.boolean(True))
    assert source.transduce((-123,)) == source.reference_transduce((-123,)) == (-123, -123)


def test_native_value_table_rejects_forward_operands_before_publication() -> None:
    zero = to_integer(0, Evaluation())
    with pytest.raises(ValueError, match="Scalar equality"):
        ScalarProgram((2,), (ScalarInstruction(ScalarOpcode.EQUAL, 0, 0, zero),), (NativeScalarDomain(None, None),))
