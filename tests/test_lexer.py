from dataclasses import dataclass
from itertools import product

import pytest

from naughtynodes._native import LexerTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.lexical import LexicalBody, LexicalPattern, LexicalRule
from naughtynodes.models import Lexer
from naughtynodes.semantics.lexical import TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT


@pytest.mark.parametrize("derived", ("pattern", "rule"))
def test_lexical_construction_rejects_inherited_record_semantics(derived: str) -> None:
    @dataclass(frozen=True, slots=True)
    class RejectPattern(LexicalPattern):
        def longest(self, word: tuple[int, ...], begin: int, evaluation: Evaluation) -> int:
            return begin

    @dataclass(frozen=True, slots=True)
    class DerivedRule(LexicalRule):
        description: str = "extension"

    domain = FiniteSymbols[str](("a",))
    kinds = FiniteSymbols[str](("A",), context=domain.context)
    pattern_type = RejectPattern if derived == "pattern" else LexicalPattern
    pattern = pattern_type((((0, 1),), ()), frozenset({1}))
    rule_type = DerivedRule if derived == "rule" else LexicalRule
    rule = rule_type("A", pattern)
    # Both records are immutable. Their subclass behavior must not be silently
    # reinterpreted as the standard rows/finals grammar by the native adapter.
    with pytest.raises(ContractError, match="exact.*Lexical"):
        LexicalBody(domain.type, (rule,), kinds.type)


def test_longest_ties_skip_failure_and_end() -> None:
    domain = FiniteSymbols(tuple("ab x"))
    with Lexer.builder(input_domain=domain) as builder:
        builder.rule("first", ("a", "ab"))
        builder.rule("later", ("ab",))
        builder.rule("long", ("aba",))
        builder.rule("space", (" ", "  "), skip=True)
        lexer = builder.finish()
    assert lexer.tokenize("ab aba a") == Tokenization((Token("first", 0, 2), Token("long", 3, 6), Token("first", 7, 8)))
    assert lexer.tokenize("abx") == Tokenization((Token("first", 0, 2),), 2)
    assert lexer.tokenize("") == Tokenization(())
    assert lexer.tokenize("  ") == Tokenization(())
    for length in range(5):
        for word in product(domain.symbols, repeat=length):
            assert lexer.tokenize(word) == lexer.reference_tokenize(word)
    encoded = Compiler().lower(lexer.ir, to=EncodedIR)
    assert not encoded.reference.cached
    snapshot = Evaluation().snapshot(encoded)
    assert isinstance(snapshot.body.data, LexerTable)


def test_reference_token_allocations_are_budgeted_including_partial_failure() -> None:
    domain = FiniteSymbols[str](("a", "x"))
    with Lexer.builder(input_domain=domain) as b:
        b.rule("unit", ("a",))
        lexer = b.finish()
    body = Evaluation().snapshot(lexer.ir).body
    empty = Evaluation(ResourceBudget(max_bytes=0))
    with pytest.raises(ResourceLimit):
        body.tokenize((0,) * 10000, empty)
    partial = Evaluation(ResourceBudget(max_bytes=200))
    with pytest.raises(ResourceLimit):
        body.tokenize((0,) * 100, partial)
    assert partial.usage.bytes > 0 and partial.usage.operations > 100
    request = Evaluation()
    result = body.tokenize((0,) * 100 + (1,), request)
    assert len(result.tokens) == 100 and result.failure == 100
    assert request.usage.bytes >= 100 * 48


def test_lexical_rule_construction_uses_host_language_preparations() -> None:
    from tests.test_transform_preparation import ExternalIR, Wrapped, external

    from naughtynodes.execution import Execution
    from naughtynodes.foundation import DefinitionKey
    from naughtynodes.machine.repr import MachineIR
    from naughtynodes.models import ExistentialAcceptor
    from naughtynodes.semantics.lexical import TOKENIZATION
    from naughtynodes.standard import install_routes

    seed, _, calls = external()
    assert isinstance(seed.input_domain, FiniteSymbols)
    host = seed.runtime
    assert host is not None
    with ExistentialAcceptor.builder(input_domain=seed.input_domain) as b:
        q, f = b.state(), b.state()
        b.set_initial(q)
        b.set_final(f)
        b.transition(source=q, target=f, input=b.symbol("a"))
        source = b.finish()
    wrapped = MachineIR.from_relation(Wrapped(source.ir))
    external_ir = ExternalIR(wrapped.reference, wrapped.schema)
    install_routes(host.planner, host.checkers, meaning=TOKENIZATION)
    runtime = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION,
        host.planner,
        checkers=host.checkers,
        inputs=INDEX_WORD_INPUT,
        result=TOKENIZATION_RESULT.definition,
    )
    runtime.register(DefinitionKey("tests", "lexer-host"), EncodedIR, kernels())
    with Lexer.builder(input_domain=seed.input_domain, runtime=runtime) as b:
        b.rule("a", external_ir)
        lexer = b.finish()
    assert not calls
    request = Evaluation(ResourceBudget(max_operations=0))
    with pytest.raises(ResourceLimit):
        lexer.tokenize("a", evaluation=request)
    assert not calls
    assert lexer.tokenize("a") == Tokenization((Token("a", 0, 1),))
    assert calls == ["unwrap"]


def test_lexical_rule_construction_uses_host_algebraic_operation_rules() -> None:
    from nn_demo import language_rules, twice

    from naughtynodes.execution import Execution
    from naughtynodes.foundation import DefinitionKey
    from naughtynodes.planning import Planner
    from naughtynodes.properties import Checkers
    from naughtynodes.semantics.lexical import TOKENIZATION
    from naughtynodes.standard import install_checkers, install_routes

    domain = FiniteSymbols[str](("a",))
    planner, checks = Planner(), Checkers()
    install_checkers(checks)
    install_routes(planner, checks, language_rules=language_rules(domain))
    runtime = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(DefinitionKey("tests", "extended-language-lexer"), EncodedIR, kernels())
    with Lexer.builder(input_domain=domain, runtime=runtime) as b:
        b.rule("double", twice(domain, "a"))
        source = b.finish()
    assert not source.ir.reference.cached
    assert source.tokenize("aaaa") == Tokenization((Token("double", 0, 2), Token("double", 2, 4)))


def test_lexer_rejects_empty_rules_and_reports_budgeted_native_failures() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with Lexer.builder(input_domain=domain) as builder:
        with pytest.raises(ContractError, match="nonempty"):
            builder.rule("empty", ("",))
        builder.rule("a", ("a", "aaa"))
        with pytest.raises(ContractError, match="unique"):
            builder.rule("a", ("b",))
        lexer = builder.finish()
    encoded = Compiler().lower(lexer.ir, to=EncodedIR)
    Evaluation().snapshot(encoded)
    evaluation = Evaluation()
    with pytest.raises(ContractError, match="outside"):
        kernels().run(encoded, (*([0] * 100), 2), evaluation)
    assert evaluation.usage.operations > 100
    with pytest.raises(ResourceLimit):
        lexer.tokenize("aaa", budget=ResourceBudget(max_operations=1))
    assert lexer.tokenize("aa") == Tokenization((Token("a", 0, 1), Token("a", 1, 2)))
    with pytest.raises(ValueError, match="empty-word"):
        LexerTable(domain.context.native, domain.type.identity, [0, 0], [], [], [0], [0])


def regular_lexer() -> Lexer[str]:
    from naughtynodes.algebraic import AlgebraicIR, LanguageBuilder

    domain = FiniteSymbols(tuple("ab01 x"))

    def plus(symbols: str) -> AlgebraicIR:
        with LanguageBuilder(input_domain=domain) as b:
            expression = b.symbol(symbols[0])
            for symbol in symbols[1:]:
                expression = b.union(expression, b.symbol(symbol))
            return b.finish(b.concat(expression, b.star(expression)))

    with Lexer.builder(input_domain=domain) as b:
        b.rule("keyword", ("ab",))
        b.rule("identifier", plus("ab"))
        b.rule("integer", plus("01"))
        b.rule("space", plus(" "), skip=True)
        return b.finish()


def test_regular_rules_keep_longest_match_priority_and_independent_reference() -> None:
    lexer = regular_lexer()
    assert lexer.tokenize("ab aba 010") == Tokenization(
        (Token("keyword", 0, 2), Token("identifier", 3, 6), Token("integer", 7, 10))
    )
    for n in range(5):
        for word in product("ab0 x", repeat=n):
            assert lexer.tokenize(word) == lexer.reference_tokenize(word)


def test_chunk_boundaries_are_not_eof_and_all_partitions_agree() -> None:
    lexer = regular_lexer()
    session = lexer.stream()
    assert session.feed("ab") == Tokenization(())
    assert session.pending_size == 2 and not session.closed
    assert session.feed("a ") == Tokenization((Token("identifier", 0, 3),))
    assert session.finish() == Tokenization(()) and session.closed
    with pytest.raises(ContractError, match="closed"):
        session.feed("a")
    for word in ("", "ab", "ab aba 010b", "aa x", "a0b01 "):
        expected = lexer.reference_tokenize(word)
        for split in range(len(word) + 1):
            session = lexer.stream()
            tokens: list[Token] = []
            failure: int | None = None
            for chunk in (word[:split], "", word[split:]):
                if session.closed:
                    break
                result = session.feed(chunk)
                tokens.extend(result.tokens)
                failure = result.failure
            if not session.closed:
                result = session.finish()
                tokens.extend(result.tokens)
                failure = result.failure
            assert Tokenization(tuple(tokens), failure) == expected


def test_nullable_language_is_rejected_and_failed_stream_cannot_resume() -> None:
    from naughtynodes.algebraic import LanguageBuilder

    domain = FiniteSymbols[str](("a",))
    with LanguageBuilder(input_domain=domain) as b:
        nullable = b.finish(b.star(b.symbol("a")))
    with Lexer.builder(input_domain=domain) as b:
        b.rule("nullable", nullable)
        invalid = b.finish()
    with pytest.raises(ContractError, match="nonempty"):
        invalid.tokenize("a")
    lexer = regular_lexer()
    request = Evaluation(ResourceBudget(max_operations=100))
    session = lexer.stream(evaluation=request)
    with pytest.raises(ResourceLimit):
        session.feed("a" * 1000)
    assert request.usage.operations == 100 and session.closed
    with pytest.raises(ContractError, match="closed"):
        session.finish()


def test_hopeless_prefix_memoization_avoids_quadratic_rescanning() -> None:
    from naughtynodes.algebraic import LanguageBuilder

    domain = FiniteSymbols(tuple("ab"))
    with LanguageBuilder(input_domain=domain) as b:
        a = b.symbol("a")
        long = b.finish(b.concat(b.concat(a, b.star(a)), b.symbol("b")))
    with Lexer.builder(input_domain=domain) as b:
        b.rule("short", ("a",))
        b.rule("long", long)
        lexer = b.finish()
    lexer.tokenize(())
    counts: list[int] = []
    for n in (100, 200, 400):
        request = Evaluation()
        result = lexer.tokenize("a" * n, evaluation=request)
        assert len(result.tokens) == n
        counts.append(request.usage.operations)
    assert counts[1] < 3 * counts[0] and counts[2] < 3 * counts[1]
    session = lexer.stream()
    for _ in range(400):
        assert not session.feed("a").tokens
    assert len(session.finish().tokens) == 400


def test_rule_adapter_removes_nonproductive_extensions_before_streaming() -> None:
    from naughtynodes.models import ExistentialAcceptor

    domain = FiniteSymbols(tuple("ab"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, yes, dead = b.state(), b.state(), b.state()
        b.set_initial(q)
        b.set_final(yes)
        b.transition(source=q, input=b.symbol("a"), target=yes)
        b.transition(source=yes, input=b.symbol("b"), target=dead)
        b.transition(source=dead, input=b.symbol("b"), target=dead)
        language = b.finish()
    with Lexer.builder(input_domain=domain) as b:
        b.rule("a", language.ir)
        lexer = b.finish()
    session = lexer.stream()
    assert session.feed("a") == Tokenization((Token("a", 0, 1),))
    assert session.pending_size == 0
    assert session.finish() == Tokenization(())


def test_regular_streams_match_reference_for_small_cyclic_rule_sets() -> None:
    from random import Random

    from naughtynodes.models import ExistentialAcceptor

    random = Random(56)
    domain = FiniteSymbols(tuple("ab"))
    for _ in range(8):
        with Lexer.builder(input_domain=domain) as lexer_builder:
            for index in range(3):
                with ExistentialAcceptor.builder(input_domain=domain) as b:
                    states = [b.state() for _ in range(3)]
                    b.set_initial(states[0])
                    b.set_final(states[1])
                    for state in states:
                        for event in domain.symbols:
                            if random.randrange(3):
                                b.transition(source=state, input=b.symbol(event), target=random.choice(states))
                    source = b.finish()
                lexer_builder.rule(str(index), source.ir, skip=index == 2)
            lexer = lexer_builder.finish()
        for n in range(5):
            for word in product(domain.symbols, repeat=n):
                expected = lexer.reference_tokenize(word)
                assert lexer.tokenize(word) == expected
                stream = lexer.stream()
                tokens: list[Token] = []
                failure: int | None = None
                for event in word:
                    if stream.closed:
                        break
                    result = stream.feed((event,))
                    tokens.extend(result.tokens)
                    failure = result.failure
                if not stream.closed:
                    result = stream.finish()
                    tokens.extend(result.tokens)
                    failure = result.failure
                assert Tokenization(tuple(tokens), failure) == expected
