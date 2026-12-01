"""Nominal domains publish immutable semantic values as well as immutable index tables."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.serialization import SymbolCodec, array_values, default_codecs, dumps, loads
from naughtynodes.foundation import Context, DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.semantics.words import SYMBOL_WORD_INPUT, SYMBOL_WORD_RESULT


@dataclass
class MutableSymbol:
    name: str

    def __hash__(self) -> int:
        return 0


@dataclass(frozen=True)
class NestedSymbol:
    value: MutableSymbol


@dataclass(frozen=True)
class Symbol:
    name: str


def test_symbol_membership_is_shared_by_inputs_guards_results_and_domain_imports() -> None:
    integer = FiniteSymbols[int]((1,))
    with ExistentialAcceptor.builder(input_domain=integer) as b:
        q, end = b.state(), b.state()
        b.set_initial(q)
        b.set_final(end)
        with pytest.raises(ContractError, match="outside this domain"):
            b.symbol(True)
        b.transition(source=q, target=end, input=b.symbol(1))
        source = b.finish()
    assert source.accepts((1,))
    request = Evaluation()
    with pytest.raises(ContractError) as failure:
        source.accepts((True,), evaluation=request)
    assert failure.value.diagnostic.code == "input-domain"
    assert dict(failure.value.diagnostic.details)["position"] == "0"
    assert request.usage.operations > 0
    with pytest.raises(ContractError, match="semantic domain"):
        SYMBOL_WORD_RESULT.check(word_type(integer.type), (True,), Evaluation())

    # Cross-type equality neither prohibits declaring both symbols nor merges them on import.
    domain = FiniteSymbols[int | bool]((1, True))
    assert domain.index(1) == 0 and domain.index(True) == 1
    SYMBOL_WORD_RESULT.check(word_type(domain.type), (True, 1), Evaluation())
    with pytest.raises(ContractError, match="duplicates"):
        Context().domain_type(2, int, values=(1, 1))
    codecs = default_codecs()

    def encode(value: object, evaluation: Evaluation) -> object:
        evaluation.consume(operations=1)
        return [type(value).__name__, value]

    def decode(value: object, evaluation: Evaluation) -> int | bool:
        evaluation.consume(operations=1)
        result = array_values(value)[1]
        assert isinstance(result, (int, bool))
        return result

    codecs.register_symbols(
        SymbolCodec(DefinitionKey("tests", "typed-symbols"), lambda v: type(v) in (bool, int), encode, decode)
    )
    record = codecs.encode_domain(domain.type, Evaluation())
    assert codecs.decode_domain(record, domain.context, Evaluation(), domain.type) == domain.type
    swapped = FiniteSymbols[bool | int]((True, 1), context=domain.context)
    with pytest.raises(ContractError):
        codecs.decode_domain(record, domain.context, Evaluation(), swapped.type)
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, target=final, input=b.symbol(True))
        distinct = b.finish()
    assert distinct.accepts((True,)) and not distinct.accepts((1,))
    encoded = Compiler().lower(distinct, to=EncodedIR)
    restored = loads(dumps(encoded, codecs=codecs), codecs=codecs, domains={0: domain.type})
    assert restored.schema.input is domain.type
    assert accepts(restored, (1,)) and not accepts(restored, (0,))


def test_custom_symbol_equality_only_applies_within_its_exact_type() -> None:
    @dataclass(frozen=True)
    class OtherSymbol:
        name: str

        def __eq__(self, other: object) -> bool:
            return getattr(other, "name", None) == self.name

        def __hash__(self) -> int:
            return hash(self.name)

    domain = FiniteSymbols((Symbol("a"), OtherSymbol("a")))
    assert domain.index(Symbol("a")) == 0
    assert domain.index(OtherSymbol("a")) == 1
    single = FiniteSymbols((OtherSymbol("a"),))
    assert single.context.domain_index(single.type, Symbol("a")) is None


def test_reindexed_execution_preserves_distinct_types_in_one_alphabet() -> None:
    from naughtynodes.encoded.lowering import reindex_transducer
    from naughtynodes.encoded.operations import transduction_kernels
    from naughtynodes.execution import Execution
    from naughtynodes.planning import Planner
    from naughtynodes.semantics.words import WORD_FUNCTION

    inputs = FiniteSymbols[bool | int]((True, 1))
    outputs = FiniteSymbols[str](("boolean", "integer"), context=inputs.context)
    with FunctionalWordTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end)
        b.transition(source=start, target=end, input=b.symbol(True), output=b.word(("boolean",)))
        b.transition(source=start, target=end, input=b.symbol(1), output=b.word(("integer",)))
        source = b.finish()
    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    runtime = Execution[tuple[bool | int, ...], tuple[str, ...] | None](
        WORD_FUNCTION, planner, inputs=SYMBOL_WORD_INPUT, result=SYMBOL_WORD_RESULT.definition
    )
    runtime.register(DefinitionKey("tests", "typed-reindex"), EncodedIR, transduction_kernels())
    for word in ((True,), (1,)):
        assert replace(source, runtime=runtime).transduce(word) == source.transduce(word)
    with pytest.raises(ContractError, match="outside"):
        replace(source, runtime=runtime).transduce((False,))


def test_semantic_word_comparison_uses_domain_equality_including_aliases() -> None:
    from naughtynodes.foundation.semantics import SemanticMapping
    from naughtynodes.semantics.words import subsequential_schema
    from naughtynodes.validation import compare_execution

    @dataclass(frozen=True, eq=False)
    class CaseSymbol:
        name: str

        def __eq__(self, other: object) -> bool:
            return isinstance(other, CaseSymbol) and self.name.casefold() == other.name.casefold()

        def __hash__(self) -> int:
            return hash(self.name.casefold())

    first, alias, other = CaseSymbol("A"), CaseSymbol("a"), CaseSymbol("B")
    domain = FiniteSymbols((first, other))
    assert domain.index(first) == domain.index(alias)
    result_type = word_type(domain.type)
    assert SYMBOL_WORD_RESULT.compare(result_type, (first,), (alias,), Evaluation())
    assert not SYMBOL_WORD_RESULT.compare(result_type, (first,), (other,), Evaluation())
    assert not SYMBOL_WORD_RESULT.compare(result_type, None, (), Evaluation())
    observation = subsequential_schema(domain.type, domain.type).observation
    assert observation is not None
    binding = SemanticMapping.preserve(observation.meaning).bind(observation, observation)
    assert (
        compare_execution(
            binding, ((),), lambda _v, _e: (first,), lambda _v, _e: (alias,), source_result=SYMBOL_WORD_RESULT
        ).mismatch
        is None
    )

    mixed = FiniteSymbols[bool | int]((True, 1))
    assert not SYMBOL_WORD_RESULT.compare(word_type(mixed.type), (True,), (1,), Evaluation())
    nan = float("nan")
    floats = FiniteSymbols((nan,))
    assert SYMBOL_WORD_RESULT.compare(word_type(floats.type), (nan,), (nan,), Evaluation())


def test_reindexed_result_mapping_uses_the_output_domain_index() -> None:
    from naughtynodes.encoded.lowering import reindex_transducer

    symbols = FiniteSymbols[bool | int]((True, 1))
    with FunctionalWordTransducer.builder(input_domain=symbols, output_domain=symbols) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()
    target = reindex_transducer.lower(source.ir)
    call = target.reference.plan
    assert call is not None and call.semantics is not None and call.semantics.results is not None
    mapping = call.semantics.results
    assert mapping.apply((True,), None, Evaluation()) == (1,)
    assert mapping.apply((1,), None, Evaluation()) == (0,)
    with pytest.raises(ContractError, match="outside"):
        mapping.apply((False,), None, Evaluation())


@pytest.mark.parametrize("nested", (False, True))
def test_mutable_semantic_values_are_rejected_at_both_publication_entries(nested: bool) -> None:
    value = MutableSymbol("a")
    symbol = NestedSymbol(value) if nested else value
    with pytest.raises(ContractError, match="frozen"):
        FiniteSymbols((symbol,))
    with pytest.raises(ContractError, match="frozen"):
        Context().domain_type(1, type(symbol), values=(symbol,))


def test_custom_immutable_symbols_remain_usable_and_input_collections_are_detached() -> None:
    values = [Symbol("a"), Symbol("b")]
    domain = FiniteSymbols(values)
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end)
        b.transition(source=start, target=end, input=b.symbol(Symbol("a")))
        source = b.finish()
    snapshot = Evaluation().snapshot(source)
    values.reverse()
    assert source.accepts((Symbol("a"),)) and not source.accepts((Symbol("b"),))
    assert Evaluation().snapshot(source) is snapshot
    assert domain.decode(0, Evaluation()) == Symbol("a")


def test_symbol_codecs_cannot_publish_mutable_domain_values_on_load() -> None:
    domain = FiniteSymbols((Symbol("a"),))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()

    def encode(value: object, evaluation: Evaluation) -> object:
        assert isinstance(value, Symbol)
        evaluation.consume(operations=1, bytes=len(value.name))
        return value.name

    def decode(value: object, evaluation: Evaluation) -> Symbol:
        assert isinstance(value, str)
        evaluation.consume(operations=1, bytes=len(value))
        return Symbol(value)

    codec = SymbolCodec(DefinitionKey("tests", "immutable-symbol"), lambda v: isinstance(v, Symbol), encode, decode)
    codecs = default_codecs()
    codecs.register_symbols(codec)
    data = dumps(Compiler().lower(source, to=EncodedIR), codecs=codecs)
    restored = loads(data, codecs=codecs)
    assert restored.context.domain_values(restored.schema.input) == (Symbol("a"),)
    invalid = default_codecs()

    def mutable_support(value: object) -> bool:
        return isinstance(value, (Symbol, MutableSymbol))

    def mutable_decode(value: object, evaluation: Evaluation) -> MutableSymbol:
        return MutableSymbol(decode(value, evaluation).name)

    invalid.register_symbols(replace(codec, supports=mutable_support, decode=mutable_decode))
    with pytest.raises(ContractError, match="frozen"):
        loads(data, codecs=invalid)
