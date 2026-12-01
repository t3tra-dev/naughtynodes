"""Observation conformance checks actual input coordinates and budgeted value comparisons."""

from dataclasses import dataclass, replace

import pytest
from tests.test_stream_correspondence import expanded

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, StreamKernel
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.semantics import SemanticMapping, equal_values
from naughtynodes.models import Lexer
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, acceptor_schema
from naughtynodes.semantics.lexical import TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_RESULT, subsequential_schema
from naughtynodes.validation import compare_execution


@dataclass
class RepeatedToken:
    position: int = 0
    pending_size: int = 0
    closed: bool = False

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> Tokenization:
        self.position += len(value)
        self.closed = final
        return Tokenization((Token("A", 0, 1),))

    def close(self) -> None:
        self.closed = True


def test_kernel_cannot_publish_out_of_input_ranges_or_repeat_committed_tokens() -> None:
    with Lexer.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        b.rule("A", ("a",))
        source = b.finish()
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    for invalid in (Tokenization((Token("A", 0, 100),)), Tokenization((), failure=100)):
        registry = kernels()
        registry.register(
            Kernel(
                DefinitionKey("tests.range", "outside"),
                lambda _: True,
                lambda _s, _a, _e: invalid,
                priority=100,
            )
        )
        with pytest.raises(ContractError, match="input (window|position)"):
            registry.run(encoded, (0,), Evaluation())
    inner = RepeatedToken()
    registry = kernels()
    registry.register(
        Kernel(
            DefinitionKey("tests.range", "repeat"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization(()),
            priority=100,
            stream=StreamKernel(lambda _s, _e: inner),
        )
    )
    stream = registry.select_stream(encoded, Evaluation())()
    assert stream.feed((0,)) == Tokenization((Token("A", 0, 1),))
    with pytest.raises(ContractError, match="input window"):
        stream.feed((0,), final=True)
    assert stream.closed and inner.closed and stream.position == 1


def test_restored_positions_are_checked_in_source_coordinates() -> None:
    # The existing expansion has p -> ab and qr -> ab. Both paths must keep
    # their distinct source extents, including continuation boundaries.
    source, runtime = expanded()
    assert replace(source, runtime=runtime).tokenize(("p",)).tokens == (Token("unit", 0, 1),)
    assert replace(source, runtime=runtime).tokenize(("q", "r")).tokens == (Token("unit", 0, 2),)
    from typing import cast

    from nn_demo.lexical import Expansion

    from naughtynodes.execution import Session
    from naughtynodes.foundation.semantics import Continuation
    from naughtynodes.semantics.lexical import lexer_schema

    domain = source.input_domain
    target = FiniteSymbols(("a", "b", " "), context=domain.context)
    mapping = Expansion(domain, target, (("a", "b"), ("a",), ("b",), (" ",)))
    kinds = source.ir.kinds
    origin, destination = lexer_schema(domain.type, kinds).observation, lexer_schema(target.type, kinds).observation
    assert origin is not None and destination is not None
    binding = mapping.bind(origin, destination)
    assert binding.observer is not None

    def invalid(_value: object, _trace: object, _request: Evaluation) -> Tokenization:
        return Tokenization((Token("unit", 0, 2),))

    binding = replace(binding, observer=replace(binding.observer, convert=invalid))
    inner = RepeatedToken()
    stream = Session((binding,), cast(Continuation[object, object], inner), Evaluation(), result=TOKENIZATION_RESULT)
    with pytest.raises(ContractError, match="input window"):
        stream.feed(("p",), final=True)
    assert stream.closed and inner.closed


def test_identity_results_inherit_input_bounds_even_without_an_observer() -> None:
    # Claiming unchanged results does not make target offsets valid in the
    # original input: p expands to ab, whose token ends at two instead of one.
    source, runtime = expanded(identity_results=True)
    with pytest.raises(ContractError, match="input window"):
        replace(source, runtime=runtime).tokenize(("p",))
    stream = replace(source, runtime=runtime).stream()
    with pytest.raises(ContractError, match="input window"):
        stream.feed(("p",))
        stream.finish()
    assert stream.closed and stream.position == 0


def test_comparison_validates_results_and_accounts_for_element_work() -> None:
    domain = FiniteSymbols(("a",))
    observation = acceptor_schema(domain.type).observation
    assert observation is not None
    binding = SemanticMapping.preserve(observation.meaning).bind(observation, observation)
    with pytest.raises(ContractError, match="Boolean"):
        compare_execution(binding, ((),), lambda _v, _e: True, lambda _v, _e: 1, source_result=BOOLEAN_RESULT)
    observation = subsequential_schema(domain.type, domain.type).observation
    assert observation is not None
    binding = SemanticMapping.preserve(observation.meaning).bind(observation, observation)
    left, right = tuple(0 for _ in range(100_000)), tuple(0 for _ in range(100_000))
    request = Evaluation(ResourceBudget(max_operations=100))
    with pytest.raises(ResourceLimit):
        compare_execution(
            binding,
            ((),),
            lambda _v, _e: left,
            lambda _v, _e: right,
            source_result=INDEX_WORD_RESULT,
            evaluation=request,
        )
    assert request.usage.operations == 100
    request = Evaluation()
    comparison = compare_execution(
        binding,
        ((),),
        lambda _v, _e: left[:20],
        lambda _v, _e: right[:20],
        source_result=INDEX_WORD_RESULT,
        evaluation=request,
    )
    assert comparison.mismatch is None and request.usage.operations >= 20
    assert not equal_values((True,), (1,), Evaluation())
    with pytest.raises(ResourceLimit):
        equal_values(left, right, Evaluation(ResourceBudget(max_bytes=0)))
    enormous = 1 << 1_000_000
    with pytest.raises(ResourceLimit):
        equal_values(enormous, enormous, Evaluation(ResourceBudget(max_operations=100)))
