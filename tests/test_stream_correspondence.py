from dataclasses import replace
from itertools import product

import pytest
from nn_demo.lexical import Expansion

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Transaction
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import IDENTITY, SemanticMapping, compose_bindings
from naughtynodes.lexical import STAGE as LEXICAL
from naughtynodes.lexical import LexicalIR
from naughtynodes.models import Lexer
from naughtynodes.planning import Planner
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import SYMBOL_WORD_INPUT


def expanded(
    *, missing: bool = False, composite: bool = False, identity_results: bool = False
) -> tuple[Lexer[str], Execution[tuple[str, ...], Tokenization]]:
    inputs = FiniteSymbols[str](("p", "q", "r", "s"))
    outputs = FiniteSymbols[str](("a", "b", " "), context=inputs.context)
    expansion = Expansion(inputs, outputs, (("a", "b"), ("a",), ("b",), (" ",)))
    with Lexer.builder(input_domain=inputs) as b:
        b.rule("unit", (("p",), ("q", "r")))
        b.rule("space", (("s",),), skip=True)
        source = b.finish()
    with Lexer.builder(input_domain=outputs) as b:
        b.rule("unit", (("a", "b"),))
        b.rule("space", ((" ",),), skip=True)
        target = b.finish()
    encoded = lower(target.ir)
    body = Evaluation().snapshot(encoded).body
    if identity_results:
        # Input-only correspondence explicitly shares the public token domain.
        from naughtynodes._native import LexerTable
        from naughtynodes.encoded.lexer import STORAGE
        from naughtynodes.semantics.lexical import lexer_schema

        assert isinstance(body.data, LexerTable)
        body = EncodedBody(
            STORAGE.publish(
                (lexer_schema(outputs.type, source.ir.kinds), body.output_symbols), body.data, trusted_native=True
            )
        )
        encoded = EncodedIR.from_body(body)
    origin, destination = source.ir.observation, encoded.observation
    assert origin is not None and destination is not None
    binding = expansion.bind(origin, destination)
    if identity_results:
        binding = replace(
            binding,
            mapping=replace(binding.mapping, result_map=IDENTITY, result_observer=None),
            results=None,
            observer=None,
        )
    if missing:
        assert binding.inputs is not None
        binding = replace(binding, inputs=replace(binding.inputs, stream=None))
    if composite:
        identity = SemanticMapping.preserve(TOKENIZATION).bind(destination, destination)
        binding = compose_bindings(binding.mapping, origin, destination, (binding, identity), Evaluation())
    contract = LoweringContract(DefinitionKey("tests.stream", "expand"), (LEXICAL,), ENCODED, binding.mapping)

    def adapt(ir: LexicalIR) -> EncodedIR:
        def execute(_evaluation: Evaluation) -> Snapshot[EncodedBody]:
            return Transaction[EncodedBody](ir.context, ENCODED, lambda _: None).commit(body)

        return EncodedIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda _: None,
                    observation=destination,
                    binding=binding,
                )
            ),
            body.schema,
            body.layout,
        )

    planner = Planner()
    planner.register(contract, adapt)
    runtime = Execution[tuple[str, ...], Tokenization](
        TOKENIZATION, planner, inputs=SYMBOL_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.stream", "tokens"), EncodedIR, kernels())
    return source, runtime


@pytest.mark.parametrize("composite", (False, True))
def test_all_chunk_boundaries_keep_original_ranges_and_failure_positions(composite: bool) -> None:
    source, runtime = expanded(composite=composite)
    bound = replace(source, runtime=runtime)
    for size in range(5):
        for word in product(source.input_domain.symbols, repeat=size):
            expected = bound.tokenize(word)
            for boundary in range(len(word) + 1):
                stream = bound.stream()
                parts: list[Tokenization] = []
                for chunk in (word[:boundary], (), word[boundary:]):
                    if not stream.closed:
                        parts.append(stream.feed(chunk))
                if not stream.closed:
                    parts.append(stream.finish())
                assert tuple(token for part in parts for token in part.tokens) == expected.tokens
                assert next((part.failure for part in parts if part.failure is not None), None) == expected.failure
                assert stream.closed and stream.pending_size == 0
    # q is pending until r arrives. p has two target symbols but one source position.
    stream = bound.stream()
    assert stream.feed(("q",)) == Tokenization(())
    assert stream.pending_size == 1 and stream.position == 0
    assert stream.feed(("r", "p")).tokens == (Token("unit", 0, 2), Token("unit", 2, 3))
    assert stream.pending_size == 0 and stream.position == 3
    for _ in range(200):
        assert stream.feed(("s",)) == Tokenization(())
        assert stream.pending_size == 0  # Skipped input also releases correspondence history.
    assert stream.position == 203
    assert stream.finish() == Tokenization(())
    with pytest.raises(ContractError, match="closed"):
        stream.feed(("p",))


def test_streams_have_independent_provenance_and_close_on_partial_failures() -> None:
    source, runtime = expanded()
    first, second = replace(source, runtime=runtime).stream(), replace(source, runtime=runtime).stream()
    first.feed(("q",))
    assert second.feed(("p",)).tokens == (Token("unit", 0, 1),)
    assert first.feed(("r",)).tokens == (Token("unit", 0, 2),)
    first.finish()
    second.finish()
    request = Evaluation(ResourceBudget(max_operations=200))
    failed = replace(source, runtime=runtime).stream(evaluation=request)
    with pytest.raises(ResourceLimit):
        failed.feed(("p",) * 100)
    assert failed.closed and request.usage.operations > 0 and request.usage.bytes > 0
    invalid = replace(source, runtime=runtime).stream()
    invalid.feed(("q",))
    with pytest.raises(ContractError):
        invalid.feed(("missing",))
    assert invalid.closed and invalid.pending_size == 0
    source, incomplete = expanded(missing=True)
    with pytest.raises(MissingImplementation):
        replace(source, runtime=incomplete).stream().feed(("p",))


def test_expansion_stream_preserves_unfinished_maximal_matches_until_real_end() -> None:
    source, runtime = expanded()
    # Replace both recognizers with repetition of their respective unit words,
    # while reusing the same explicit expansion contract and native stream kernel.
    from naughtynodes.algebraic import LanguageBuilder
    from naughtynodes.foundation.semantics import SemanticBinding

    def repeated(domain: FiniteSymbols[str], words: tuple[tuple[str, ...], ...]) -> Lexer[str]:
        with LanguageBuilder(input_domain=domain) as b:
            expression = b.empty()
            for word in words:
                term = b.epsilon()
                for symbol in word:
                    term = b.concat(term, b.symbol(symbol))
                expression = b.union(expression, term)
            language = b.finish(b.concat(expression, b.star(expression)))
        with Lexer.builder(input_domain=domain) as b:
            b.rule("units", language)
            return b.finish()

    source = repeated(source.input_domain, (("p",), ("q", "r")))
    domain = FiniteSymbols[str](("a", "b"), context=source.input_domain.context)
    target = repeated(domain, (("a", "b"),))
    # s is a failing input here, but still has a well-defined expansion.
    expansion = Expansion(source.input_domain, domain, (("a", "b"), ("a",), ("b",), ("b",)))
    encoded = lower(target.ir)
    body = Evaluation().snapshot(encoded).body
    assert source.ir.observation is not None and encoded.observation is not None
    binding: SemanticBinding = expansion.bind(source.ir.observation, encoded.observation)
    contract = LoweringContract(DefinitionKey("tests.stream", "longest"), (LEXICAL,), ENCODED, binding.mapping)

    def adapt(ir: LexicalIR) -> EncodedIR:
        return EncodedIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    lambda _e: Transaction[EncodedBody](ir.context, ENCODED, lambda _: None).commit(body),
                    lambda _: None,
                    observation=encoded.observation,
                    binding=binding,
                )
            ),
            body.schema,
            body.layout,
        )

    planner = Planner()
    planner.register(contract, adapt)
    runtime = Execution[tuple[str, ...], Tokenization](
        TOKENIZATION, planner, inputs=SYMBOL_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.stream", "longest-query"), EncodedIR, kernels())
    for word in (("p", "q", "r"), ("p", "q", "r", "q")):
        stream = replace(source, runtime=runtime).stream()
        for index, symbol in enumerate(word):
            assert stream.feed((symbol,)) == Tokenization(())
            assert stream.pending_size == index + 1 and stream.position == 0
        assert stream.finish() == replace(source, runtime=runtime).tokenize(word) == source.reference_tokenize(word)
        assert stream.closed and stream.pending_size == 0
