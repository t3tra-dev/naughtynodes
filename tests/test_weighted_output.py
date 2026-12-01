from dataclasses import replace
from itertools import product

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid, Word
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.opt import determinize
from naughtynodes.machine.weighted_output import WeightedComposition, WeightedOutputRelation, coalesce, materialize
from naughtynodes.models import WeightedTransducer


def word_weights(domain: FiniteSymbols[str], entries: dict[tuple[str, ...], int]) -> dict[Word[str], int]:
    return {FreeMonoid(domain).word(word): weight for word, weight in entries.items()}


def test_semantic_word_keys_keep_equal_python_values_in_distinct_symbols() -> None:
    inputs = FiniteSymbols[str](("a",))
    outputs = FiniteSymbols[bool | int]((True, 1), context=inputs.context)
    monoid = FreeMonoid(outputs)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for symbol, weight in ((True, 2), (True, 7), (1, 3)):
            b.transition(source=q, target=q, input=b.symbol("a"), output=b.word((symbol,)), weight=weight)
        source = b.finish()
    expected = {monoid.word((True,)): 9, monoid.word((1,)): 3}
    assert len(expected) == 2
    assert source.transduce(("a",)) == source.reference_transduce(("a",)) == expected
    assert source.transduce(()) == {monoid.empty(): 1}
    assert type(monoid.word((True,)).symbols[0]) is bool
    assert type(monoid.word((1,)).symbols[0]) is int
    other = FiniteSymbols[bool | int]((True, 1), context=inputs.context)
    assert monoid.word((1,)) != FreeMonoid(other).word((1,))
    encoded = Compiler().lower(source, to=EncodedIR)
    result = kernels().run(encoded, (0,), Evaluation())
    assert result.entries == (((0,), 9), ((1,), 3))
    values = encoded.context.domain_values(result.domain)
    assert values is not None and tuple(type(v) for v in values) == (bool, int)


def machine() -> WeightedTransducer[str, str]:
    inputs = FiniteSymbols[str](("a", "b", "c"))
    outputs = FiniteSymbols[str](("X", "Y", "!"), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        start, final, empty = (b.state() for _ in range(3))
        b.set_initial(start)
        b.set_final(start, weight=2)
        b.set_final(final, output=b.word(("!",)), weight=3)
        b.set_final(empty, weight=5)
        for weight in (2, 7):
            b.transition(source=start, input=b.symbol("a"), target=final, output=b.word(("X",)), weight=weight)
        b.transition(source=start, input=b.symbol("a"), target=final, output=b.word(("Y",)), weight=11)
        b.transition(source=start, input=b.symbol("a"), target=empty, output=b.word(("X", "!")), weight=13)
        b.transition(source=start, input=b.symbol("b"), target=empty, output=b.word(()), weight=4)
        b.transition(source=final, input=b.symbol("a"), target=final, output=b.word(("Y",)), weight=2)
        b.transition(source=start, input=b.symbol("c"), target=final, output=b.word(("X",)), weight=0)
        return b.finish()


def test_distribution_keeps_multiplicity_outputs_terminals_and_empty_word() -> None:
    source = machine()
    assert source.transduce(()) == word_weights(source.output_domain, {(): 2})
    assert source.transduce(("b",)) == word_weights(source.output_domain, {(): 20})
    assert source.transduce(("c",)) == {}
    assert source.transduce(("a",)) == word_weights(source.output_domain, {("X", "!"): 92, ("Y", "!"): 33})
    optimized = WeightedTransducer(source.input_domain, source.output_domain, coalesce(source.ir))
    for size in range(4):
        for word in product(source.input_domain.symbols, repeat=size):
            assert source.reference_transduce(word) == source.transduce(word) == optimized.transduce(word)
    relation = Evaluation().snapshot(optimized.ir).body.relation
    assert isinstance(relation, WeightedOutputRelation)
    assert len(relation.rows[0]) == 4  # Equal outputs sum weights; zero contributions vanish.
    with pytest.raises(ContractError, match="Boolean acceptance"):
        determinize(source.ir)
    original = Evaluation().snapshot(source.ir).body.relation
    assert isinstance(original, WeightedOutputRelation)
    with pytest.raises(ContractError, match="natural"):
        replace(original, finals=((replace(original.finals[0][0], weight=-1),), *original.finals[1:]))


def test_native_weighted_output_arbitrary_precision_and_failure_accounting() -> None:
    domain = FiniteSymbols[str](("a",))
    output = FiniteSymbols[str](("X",), context=domain.context)
    with WeightedTransducer.builder(input_domain=domain, output_domain=output) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(()), weight=2)
        source = b.finish()
    assert source.transduce(("a",) * 1000) == word_weights(output, {(): 2**1000})
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    request = Evaluation()
    with pytest.raises(ContractError, match="outside"):
        kernels().run(encoded, (0,) * 100 + (9,), request)
    assert request.usage.operations > 100
    limited = Evaluation(ResourceBudget(max_operations=200))
    with pytest.raises(ResourceLimit):
        kernels().run(encoded, (0,) * 1000, limited)
    assert limited.usage.operations > 0


def test_lazy_weighted_composition_preserves_distribution_and_terminal_outputs() -> None:
    from naughtynodes.automata import compose

    inputs = FiniteSymbols[str](("a", "b", "c"))
    middle = FiniteSymbols[str](("M", "N"), context=inputs.context)
    outputs = FiniteSymbols[str](("X", "Y", "!"), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=middle) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, weight=5)
        for weight in (2, 3, 2**200):
            b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(("M",)), weight=weight)
        b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(("N",)), weight=7)
        b.transition(source=q, input=b.symbol("b"), target=q, output=b.word(("N",)), weight=2)
        left = b.finish()
    with WeightedTransducer.builder(input_domain=middle, output_domain=outputs) as b:
        start, final, empty = (b.state() for _ in range(3))
        b.set_initial(start)
        b.set_final(start, output=b.word(("!",)), weight=11)
        b.set_final(final, output=b.word(("!",)), weight=3)
        b.set_final(empty, weight=2)
        for weight in (13, 17):
            b.transition(source=start, input=b.symbol("M"), target=final, output=b.word(("X",)), weight=weight)
        b.transition(source=start, input=b.symbol("M"), target=final, output=b.word(("Y",)), weight=19)
        b.transition(source=start, input=b.symbol("N"), target=empty, output=b.word(()), weight=23)
        right = b.finish()
    combined = compose(left, right)
    assert not combined.ir.reference.cached
    request = Evaluation(ResourceBudget(max_bytes=0))
    with pytest.raises(ResourceLimit):
        request.snapshot(combined.ir)
    assert not combined.ir.reference.cached and request.usage.bytes == 0  # Rejected before allocating scheduler work.
    for size in range(4):
        for word in product(inputs.symbols, repeat=size):
            expected: dict[Word[str], int] = {}
            for intermediate, first_weight in left.reference_transduce(word).items():
                for output, second_weight in right.reference_transduce(intermediate).items():
                    expected[output] = expected.get(output, 0) + first_weight * second_weight
            assert combined.reference_transduce(word) == combined.transduce(word) == expected
    assert combined.transduce(()) == word_weights(outputs, {("!",): 55})
    assert combined.transduce(("b",)) == word_weights(outputs, {(): 460})
    assert combined.transduce(("c",)) == {}
    relation = Evaluation().snapshot(combined).body.relation
    assert isinstance(relation, WeightedComposition)
    table = materialize(Evaluation().snapshot(combined), Evaluation())
    assert len(table.rows) == 3 and len(table.rows[0]) == 4


@pytest.mark.parametrize("output, terminal", [((), ()), (("a", "a"), ()), (("a",), ("a",))])
def test_weighted_composition_handles_empty_multi_symbol_and_terminal_outputs(
    output: tuple[str, ...], terminal: tuple[str, ...]
) -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(terminal))
        b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(output))
        left = b.finish()
    combined = left.compose(left)
    assert not combined.ir.reference.cached
    encoded = Compiler().lower(combined, to=EncodedIR)
    for size in range(4):
        word = ("a",) * size
        expected: dict[Word[str], int] = {}
        for intermediate, first in left.reference_transduce(word).items():
            for result, second in left.reference_transduce(intermediate).items():
                expected[result] = expected.get(result, 0) + first * second
        assert combined.transduce(word) == combined.reference_transduce(word) == expected
        native = kernels().run(encoded, (0,) * size, Evaluation())
        assert {Word(domain.type, result): weight for result, weight in native.entries} == expected
