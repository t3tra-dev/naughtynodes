"""Composition keeps intermediate query validation and independently owned continuations."""

from dataclasses import replace
from typing import cast

import pytest
from tests.test_observation_validation import RepeatedToken

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution, Session
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    Continuation,
    Correspondence,
    InputCorrespondence,
    Observation,
    SemanticBinding,
    SemanticMapping,
    binding_steps,
    compose_bindings,
)
from naughtynodes.lexical import STAGE as LEXICAL
from naughtynodes.lexical import LexicalIR
from naughtynodes.models import Lexer
from naughtynodes.planning import Planner
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.validation import compare_execution


@pytest.mark.parametrize("depth", (32, 1200))
def test_suitability_does_not_expand_shared_declarations(depth: int) -> None:
    reads = 0

    class CountedMapping(SemanticMapping):
        def __getattribute__(self, name: str) -> object:
            nonlocal reads
            if name == "reference_query":
                reads += 1
                # Bound visits instead of relying on a machine-specific timeout.
                assert reads <= 16 * (depth + 1), "Shared binding declarations were expanded as a tree."
            return super().__getattribute__(name)

    observation = acceptor_schema(FiniteSymbols(("a",)).type).observation
    assert observation is not None
    binding = CountedMapping.preserve(LANGUAGE).bind(observation, observation)
    for _ in range(depth):
        binding = replace(binding, parts=(binding, binding))
    assert binding.executable and binding.streamable
    request = Evaluation(ResourceBudget(max_operations=2, max_bytes=0))
    assert binding.prepare_input((), request) == AdaptedInput(())
    assert binding.observe_result(True, None, request) is True
    assert request.usage.operations == 2 and request.usage.bytes == 0

    # Expanding actual execution occurrences remains a budgeted operation.
    with pytest.raises(ResourceLimit):
        binding_steps((binding,), Evaluation(ResourceBudget(max_operations=32)))


def test_suitability_includes_intermediate_boundaries_and_recomputes_on_replacement() -> None:
    observation = acceptor_schema(FiniteSymbols(("a",)).type).observation
    assert observation is not None
    identity = SemanticMapping.preserve(LANGUAGE).bind(observation, observation)
    changed = replace(observation, parameters=(("mode", "different"),))
    mapping = SemanticMapping(frozenset({LANGUAGE}), target=LANGUAGE)
    outward, inward = mapping.bind(observation, changed), mapping.bind(changed, observation)
    roundtrip = replace(identity, parts=(outward, inward))
    assert not roundtrip.executable and not roundtrip.streamable
    with pytest.raises(ContractError, match="cannot execute"):
        roundtrip.prepare_input((), Evaluation())
    with pytest.raises(ContractError, match="cannot restore"):
        roundtrip.observe_result(True, None, Evaluation())
    restored = replace(roundtrip, parts=())
    assert restored.executable and restored.streamable

    key = DefinitionKey("tests.composition", "observer")
    observer = Correspondence(
        key,
        observation.result,
        observation.result,
        lambda value, _p, _e: value,
        accepts=BOOLEAN_RESULT.definition,
        result=BOOLEAN_RESULT,
    )
    observed = SemanticMapping(frozenset({LANGUAGE}), result_observer=key).bind(
        observation, observation, observer=observer
    )
    composite = compose_bindings(observed.mapping, observation, observation, (identity, observed), Evaluation())
    assert composite.executable and not composite.streamable
    prefix_safe = replace(observed, observer=replace(observer, prefix_safe=True))
    revised = replace(composite, parts=(identity, prefix_safe))
    assert prefix_safe.streamable and revised.streamable
    assert not observed.streamable and not composite.streamable


def test_shared_input_conversion_still_executes_for_each_occurrence() -> None:
    observation = acceptor_schema(FiniteSymbols(("a",)).type).observation
    assert observation is not None
    key = DefinitionKey("tests.composition", "input")
    arguments: list[object] = []

    def prepare(value: object, request: Evaluation) -> AdaptedInput:
        request.consume(operations=1, bytes=8)
        arguments.append(value)
        return AdaptedInput(value)

    binding = SemanticMapping(frozenset({LANGUAGE}), input_map=key).bind(
        observation,
        observation,
        inputs=InputCorrespondence(
            key,
            observation.input,
            observation.input,
            prepare,
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
    )
    composite = compose_bindings(
        replace(binding.mapping, input_map=(key, key)), observation, observation, (binding, binding), Evaluation()
    )
    assert composite.executable and not composite.streamable
    request = Evaluation()
    assert composite.prepare_input((0,), request).value == (0,)
    assert arguments == [(0,), (0,)]
    assert request.usage.operations >= 2 and request.usage.bytes >= 16
    with pytest.raises(ResourceLimit):
        composite.prepare_input((0,), Evaluation(ResourceBudget(max_bytes=8)))
    assert arguments == [(0,), (0,)]


def boundary(observation: Observation, name: str, end: int) -> SemanticBinding:
    forward, reverse = (DefinitionKey("tests.composition", name + suffix) for suffix in (".forward", ".reverse"))
    return SemanticMapping(frozenset({TOKENIZATION}), result_map=forward, result_observer=reverse).bind(
        observation,
        observation,
        results=Correspondence(
            forward,
            observation.result,
            observation.result,
            lambda v, _p, _e: v,
            result=TOKENIZATION_RESULT,
            accepts=TOKENIZATION_RESULT.definition,
        ),
        observer=Correspondence(
            reverse,
            observation.result,
            observation.result,
            lambda _v, _p, _e: Tokenization((Token("A", 0, end),)),
            prefix_safe=True,
            result=TOKENIZATION_RESULT,
            accepts=TOKENIZATION_RESULT.definition,
        ),
    )


def test_invalid_intermediate_ranges_cannot_be_repaired_by_a_later_observer() -> None:
    with Lexer.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        b.rule("A", (("a",),))
        source = b.finish()
    observation = source.ir.observation
    assert observation is not None
    outer, inner = boundary(observation, "outer", 1), boundary(observation, "inner", 2)
    mapping = SemanticMapping(
        frozenset({TOKENIZATION}),
        result_map=tuple(DefinitionKey("tests.composition", n + ".forward") for n in ("outer", "inner")),
        result_observer=tuple(DefinitionKey("tests.composition", n + ".reverse") for n in ("inner", "outer")),
    )
    composite = compose_bindings(mapping, observation, observation, (outer, inner), Evaluation())
    identity = SemanticMapping.preserve(TOKENIZATION).bind(observation, observation)
    nested = compose_bindings(mapping, observation, observation, (composite, identity), Evaluation())
    for bindings in ((outer, inner), (composite,), (nested,)):
        kernel = RepeatedToken()
        stream = Session(bindings, cast(Continuation[object, object], kernel), Evaluation(), result=TOKENIZATION_RESULT)
        with pytest.raises(ContractError, match="input window"):
            stream.feed((0,), final=True)
        assert stream.closed and kernel.closed and stream.position == 0
    with pytest.raises(ContractError, match="input window"):
        compare_execution(
            composite,
            ((0,),),
            lambda _v, _e: Tokenization((Token("A", 0, 1),)),
            lambda _v, _e: Tokenization((Token("A", 0, 1),)),
            source_result=TOKENIZATION_RESULT,
        )

    encoded = lower(source.ir)
    contract = LoweringContract(DefinitionKey("tests.composition", "lower"), (LEXICAL,), ENCODED, mapping)

    def adapt(ir: LexicalIR) -> EncodedIR:
        return EncodedIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    lambda e: e.snapshot(encoded),
                    lambda _: None,
                    binding=composite,
                )
            ),
            encoded.schema,
            encoded.layout,
        )

    planner = Planner()
    planner.register(contract, adapt)
    runtime = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, planner, inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.composition", "execute"), EncodedIR, kernels())
    with pytest.raises(ContractError, match="input window"):
        runtime.plan(source.ir).run((0,), Evaluation())
    with pytest.raises(ContractError, match="definitions"):
        replace(composite, parts=(inner, outer))
    call = adapt(source.ir).reference.plan
    assert call is not None
    with pytest.raises(ContractError, match="endpoints"):
        replace(call, binding=outer)

    # A partially observed forward mapping remains usable for conformance
    # comparison, but cannot claim execution or streaming of the source query.
    forward_only = replace(inner, mapping=replace(inner.mapping, result_observer=None), observer=None)
    irreversible = compose_bindings(
        replace(mapping, result_observer=None), observation, observation, (outer, forward_only), Evaluation()
    )
    assert not irreversible.executable and not irreversible.streamable
    assert (
        compare_execution(
            irreversible,
            ((0,),),
            lambda _v, _e: Tokenization((Token("A", 0, 1),)),
            lambda _v, _e: Tokenization((Token("A", 0, 1),)),
            source_result=TOKENIZATION_RESULT,
        ).mismatch
        is None
    )
