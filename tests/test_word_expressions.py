"""Word values join config updates, terminal emissions, composition and scalar lowering."""

from collections.abc import Hashable
from dataclasses import replace
from itertools import product
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word, WordValue, word_type
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.operations import transduce
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.foundation.semantics import Pending
from naughtynodes.machine.config import WORD_CONCAT, ConfigField, ConfigRule, expression_schemas, symbol_key
from naughtynodes.machine.config_opt import normalize, simplify
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.properties import FiniteConfigurations, FiniteControl, Proven, Scope, Unknown, check


def reverse_word(*, macro: bool = False, accept: bool = True) -> RegisterTransducer[str, str]:
    domain = FiniteSymbols[str](("a", "b"))
    kind = word_type(domain.type)
    field = ConfigField("buffer", kind)
    wrap = OpSchema(DefinitionKey("tests.word-expressions", "join"), (kind, kind), kind, stage=STAGE)
    core = expression_schemas(domain.context, domain.type)

    def expand(
        rewriter: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, evaluation: Evaluation
    ) -> Value[object]:
        evaluation.consume(operations=1)
        return rewriter.op(core[symbol_key(WORD_CONCAT, kind)], *args)

    with RegisterTransducer.builder(
        input_domain=domain, fields=(field,), expressions=(ConfigRule(wrap, normalize=expand),) if macro else ()
    ) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()),))
        old = b.field(field)
        b.set_final(q, output=b.emit(old))
        current = b.singleton(b.input_value(at_end="a"))
        updated = b.expression(wrap, current, old) if macro else b.concat(current, old)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"buffer": updated})
        return b.finish(accept=b.boolean(accept))


@pytest.mark.parametrize("macro", (False, True))
def test_terminal_word_roots_share_normalization_and_batch_stream_semantics(macro: bool) -> None:
    original = reverse_word(macro=macro)
    normalized = replace(original, ir=normalize(original.ir))
    for machine in (original, normalized, replace(normalized, ir=simplify(normalized.ir))):
        for size in range(4):
            for word in product(("a", "b"), repeat=size):
                expected = tuple(reversed(word))
                assert machine.transduce(word) == expected
                assert normalized.reference_transduce(word) == expected
                for split in range(len(word) + 1):
                    stream = machine.stream()
                    assert isinstance(stream.feed(word[:split]), Pending)
                    assert isinstance(stream.feed(()), Pending)
                    assert isinstance(stream.feed(word[split:]), Pending)
                    assert stream.finish() == expected and stream.closed
    assert isinstance(check(original, FiniteControl), Proven)
    assert isinstance(check(original, FiniteConfigurations.within(Scope.REACHABLE)), Unknown)
    target = lower(normalized.ir)
    with pytest.raises(MissingImplementation, match="scalar"):
        Evaluation().snapshot(target)
    assert not target.reference.cached


def test_terminal_word_is_consumed_by_the_following_factor_before_its_terminal() -> None:
    source = reverse_word()
    output = FiniteSymbols[str](("A", "B", "!"), context=source.context)
    with FunctionalWordTransducer.builder(
        input_domain=cast(FiniteSymbols[str], source.input_domain), output_domain=output
    ) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("!",)))
        for before, after in (("a", "A"), ("b", "B")):
            b.transition(source=q, target=q, input=b.symbol(before), output=b.word((after,)))
        following = b.finish()
    composed = source.compose(following)
    for word in ((), ("a",), ("a", "b", "b")):
        expected = tuple(c.upper() for c in reversed(word)) + ("!",)
        assert composed.transduce(word) == expected
        stream = composed.stream()
        for c in word:
            assert isinstance(stream.feed((c,)), Pending)
        assert stream.finish() == expected
    rejected = reverse_word(accept=False)
    assert rejected.transduce(()) is rejected.reference_transduce(()) is None
    stream = rejected.stream()
    assert isinstance(stream.feed(("a",)), Pending)
    assert stream.finish() is None


def test_word_emissions_and_simultaneous_updates_read_the_same_old_word() -> None:
    domain = FiniteSymbols(("a", "b"))
    field = ConfigField("buffer", word_type(domain.type))
    with RegisterTransducer.builder(input_domain=domain, fields=(field,)) as b:
        q = b.state()
        b.set_initial(q, values=(Word(domain.type, ()),))
        old = b.field(field)
        b.set_final(q, output=b.emit(old))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"buffer": b.concat(old, b.singleton(b.input_value(at_end="a")))},
            output=b.emit(old),
        )
        source = b.finish(accept=b.boolean(True))
    # Step outputs are (), ('a',); the terminal observes the updated ('a', 'b').
    assert source.reference_transduce(("a", "b")) == source.transduce(("a", "b")) == ("a", "a", "b")


def test_static_word_construction_lowers_to_scalar_output_roots() -> None:
    domain = FiniteSymbols(("a", "b"))
    with RegisterTransducer.builder(input_domain=domain, fields=()) as b:
        q = b.state()
        b.set_initial(q, values=())
        empty = b.empty_word(domain.type)
        value = b.concat(empty, b.concat(b.singleton(b.symbol_value("a")), b.singleton(b.symbol_value("b"))))
        b.set_final(q, output=b.emit(value, empty, b.symbol_value("a")))
        source = b.finish(accept=b.boolean(True))
    assert source.reference_transduce(()) == ("a", "b", "a")
    for ir in (source.ir, simplify(source.ir)):
        assert transduce(lower(ir), ()) == (0, 1, 0)
        assert isinstance(check(replace(source, ir=ir), FiniteConfigurations.within(Scope.REACHABLE)), Proven)


def test_word_types_scopes_and_representation_bindings_are_checked() -> None:
    domain = FiniteSymbols(("a",))
    other = FiniteSymbols(("a",), context=domain.context)
    with RegisterTransducer.builder(input_domain=domain, fields=(), domains=(cast(InputDomain[Hashable], other),)) as b:
        q = b.state()
        b.set_initial(q, values=())
        left, right = b.empty_word(domain.type), b.empty_word(other.type)
        with pytest.raises(ContractError):
            b.concat(left, right)
        with pytest.raises(ContractError):
            b.emit(right)
        with RegisterTransducer.builder(input_domain=domain, fields=()) as foreign:
            with pytest.raises(ContractError):
                b.emit(foreign.empty_word(domain.type))
    field = ConfigField("buffer", word_type(domain.type))
    with RegisterTransducer.builder(input_domain=domain, fields=(field,)) as b:
        with pytest.raises(ContractError):
            b.set_initial(b.state(), values=(Word(other.type, ()),))


def test_word_values_cannot_reinterpret_config_fields_or_finite_table_outputs() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    other = replace(domain.encoding, interpretation=DefinitionKey("tests.word-expressions", "reversed-symbols"))
    word = Word(domain.type, (0,), encoding=other)
    with pytest.raises(ContractError, match="decoder"):
        tuple(word)
    with pytest.raises(ContractError, match="representations"):
        _ = Word(domain.type, ()) + word
    field = ConfigField("buffer", word_type(domain.type))
    with RegisterTransducer.builder(input_domain=domain, fields=(field,)) as b:
        with pytest.raises(ContractError):
            b.set_initial(b.state(), values=(word,))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        with pytest.raises(ContractError, match="monoid"):
            b.set_final(q, output=word)
        with pytest.raises(ContractError, match="interpretation"):
            b.transition(source=q, target=q, input=b.symbol("a"), output=word)


@pytest.mark.parametrize("native", (False, True))
def test_expanding_a_shared_word_dag_is_budgeted_without_publishing_partial_output(native: bool) -> None:
    domain = FiniteSymbols(("a",))
    with RegisterTransducer.builder(input_domain=domain, fields=()) as b:
        q = b.state()
        b.set_initial(q, values=())
        word: Value[WordValue] = b.singleton(b.symbol_value("a"))
        for _ in range(18):
            word = b.concat(word, word)
        b.set_final(q, output=b.emit(word))
        source = b.finish(accept=b.boolean(True))
    request = Evaluation(ResourceBudget(max_bytes=100_000))
    if native:
        target = lower(source.ir)
        with pytest.raises(ResourceLimit):
            Evaluation(request.budget).snapshot(target)
        assert not target.reference.cached
    else:
        with pytest.raises(ResourceLimit):
            source.reference_transduce((), evaluation=request)
        assert request.usage.bytes > 0 and request.usage.operations > 0
