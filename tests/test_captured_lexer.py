"""Token choice precedes capture evaluation; selected ranges remain in original input coordinates."""

from dataclasses import replace
from itertools import product

import pytest
from tests.test_captures import matcher
from tests.test_stream_correspondence import expanded

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.models import CaptureMatcher, Lexer
from naughtynodes.semantics.captures import Span
from naughtynodes.semantics.lexical import CAPTURED_TOKENIZATION_RESULT, CapturedToken, Token


def test_maximal_munch_ties_skips_failure_and_unused_capture() -> None:
    capture = matcher()
    domain = capture.input_domain
    with CaptureMatcher.builder(input_domain=domain, groups=("bad",)) as b:
        q, f = b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, target=f, input="a", marks=(b.begin("bad"),))
        b.set_final(f)  # Invalid, deliberately never selected/evaluated.
        shadow = b.finish()
    with Lexer.builder(input_domain=domain) as b:
        b.rule("word", ("ab", "aab"))
        b.rule("shadow", ("ab",))
        b.rule("skip", ("x",), skip=True)
        lexer = b.finish().with_captures({"word": capture, "shadow": shadow})
    result = lexer.tokenize("abxaabxb")
    assert result == lexer.reference_tokenize("abxaabxb")
    assert tuple(t.token for t in result.tokens) == (Token("word", 0, 2), Token("word", 3, 6))
    assert result.failure == 7
    later = result.tokens[1].capture
    assert later is not None and later.span == Span(3, 6)
    assert dict(later.groups) == {"left": Span(3, 5), "right": Span(5, 6), "empty": Span(3, 3), "absent": None}
    assert not shadow.ir.reference.cached
    for size in range(4):
        for word in product(domain.symbols, repeat=size):
            assert lexer.tokenize(word) == lexer.reference_tokenize(word)
    with pytest.raises(ContractError, match="exactly"):
        changed = replace(result, tokens=(CapturedToken(result.tokens[0].token, later),))
        CAPTURED_TOKENIZATION_RESULT.check(lexer.observation.result, changed, Evaluation())


def test_capture_annotation_rejection_is_not_lexer_failure_or_fallback() -> None:
    domain = FiniteSymbols[str](("a", "b", " "))
    with CaptureMatcher.builder(input_domain=domain, groups=()) as b:
        q, f = b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, target=f, input="a")
        b.set_final(f)
        capture = b.finish()
    with Lexer.builder(input_domain=domain) as b:
        b.rule("word", ("a", "b"))
        b.rule("skip", (" ",), skip=True)
        base = b.finish()
    lexer = base.with_captures({"word": capture})
    for reference in (False, True):
        request = Evaluation()
        with pytest.raises(ContractError) as error:
            (lexer.reference_tokenize if reference else lexer.tokenize)("a b", evaluation=request)
        assert error.value.diagnostic.code == "token-capture-rejected"
        assert dict(error.value.diagnostic.details)["position"] == "2"
        assert request.usage.operations > 0 and request.usage.bytes > 0
    assert base.with_captures({}).tokenize("a").tokens[0].capture is None
    with pytest.raises(ContractError, match="unknown lexer rule"):
        base.with_captures({"missing": capture}).tokenize("a")
    with pytest.raises(ResourceLimit):
        lexer.tokenize("a", budget=ResourceBudget(max_bytes=0))


def test_captures_follow_length_changing_lexer_input_correspondence() -> None:
    source, execution = expanded()
    domain = source.input_domain
    with CaptureMatcher.builder(input_domain=domain, groups=("unit",)) as b:
        q, mid, f = b.state(), b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, target=f, input="p", marks=(b.begin("unit"),))
        b.transition(source=q, target=mid, input="q", marks=(b.begin("unit"),))
        b.transition(source=mid, target=f, input="r")
        b.set_final(f, marks=(b.end("unit"),))
        capture = b.finish()
    lexer = replace(source, runtime=execution).with_captures({"unit": capture})
    result = lexer.tokenize("psqr")
    assert result == lexer.reference_tokenize("psqr")
    first, second = (token.capture for token in result.tokens)
    assert first is not None and first.span == Span(0, 1)
    assert second is not None and second.span == Span(2, 4)
    assert lexer.tokenize("psqrr").failure == 4
