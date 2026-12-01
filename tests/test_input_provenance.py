from dataclasses import replace
from itertools import product
from typing import cast

import pytest
from nn_demo.lexical import EXPAND, MAPPING, RESTORE, SPANS, Expansion

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lexer import kernels
from naughtynodes.encoded.lowering.from_lexical import lower
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.ir import Attribute, Transaction, validate_attribute
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    InputCorrespondence,
    SemanticMapping,
    compose_bindings,
    validate_adapted_input,
)
from naughtynodes.lexical import STAGE as LEXICAL
from naughtynodes.lexical import LexicalIR
from naughtynodes.models import Lexer
from naughtynodes.planning import Planner
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization
from naughtynodes.semantics.words import INDEX_WORD_INPUT, SYMBOL_WORD_INPUT
from naughtynodes.validation import compare_execution


@pytest.mark.parametrize("depth", (32, 1200))
def test_provenance_validation_preserves_shared_attribute_dags_and_accounts_for_failures(depth: int) -> None:
    trace: Attribute = 0
    for _ in range(depth):
        trace = (trace, trace)
    converted = AdaptedInput((), trace)
    request = Evaluation(ResourceBudget(max_operations=3 * (depth + 1), max_bytes=64 * (depth + 1)))
    assert validate_adapted_input(converted, request) is converted
    assert converted.provenance is trace
    assert request.usage.operations > depth and request.usage.bytes > depth
    for budget in (ResourceBudget(max_operations=8), ResourceBudget(max_bytes=0)):
        limited = Evaluation(budget)
        with pytest.raises(ResourceLimit):
            validate_adapted_input(converted, limited)
        assert limited.usage.operations > 0
    assert validate_adapted_input(converted, Evaluation()) is converted


def test_provenance_uses_the_same_exact_attribute_grammar_as_ir() -> None:
    class Trace(tuple[int, ...]):
        mutable: list[object]

    trace = Trace((0, 1))
    trace.mutable = []
    for invalid in (trace, (trace,), [0, 1], {"position": 0}):
        with pytest.raises(ConstructionError, match="immutable scalar"):
            validate_attribute(invalid)
        request = Evaluation()
        with pytest.raises(ConstructionError, match="immutable scalar"):
            validate_adapted_input(AdaptedInput((), cast(Attribute, invalid)), request)
        assert request.usage.operations > 0


def test_lexer_restores_input_dependent_spans_failures_and_composed_observations() -> None:
    inputs = FiniteSymbols[str](("p", "q", "r"))
    outputs = FiniteSymbols[str](("a", "b"), context=inputs.context)
    expansion = Expansion(inputs, outputs, (("a", "b"), ("a",), ("b",)))
    with Lexer.builder(input_domain=inputs) as b:
        b.rule("unit", (("p",), ("q", "r")))
        source = b.finish()
    with Lexer.builder(input_domain=outputs) as b:
        b.rule("unit", (("a", "b"),))
        target = b.finish()
    encoded = lower(target.ir)
    body = Evaluation().snapshot(encoded).body
    origin, destination = source.ir.observation, encoded.observation
    assert origin is not None and destination is not None
    binding = expansion.bind(origin, destination)
    contract = LoweringContract(DefinitionKey("tests", "expanded-lexer"), (LEXICAL,), ENCODED, MAPPING)

    def adapt(ir: LexicalIR) -> EncodedIR:
        def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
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
    execution = Execution[tuple[str, ...], Tokenization](
        TOKENIZATION, planner, inputs=SYMBOL_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    execution.register(DefinitionKey("tests", "expanded-lexer-query"), EncodedIR, kernels())
    query = execution.plan(source.ir)
    assert replace(source, runtime=execution).tokenize(("p",)) == source.reference_tokenize(("p",))
    assert query.run(("p",), Evaluation()) == Tokenization((Token("unit", 0, 1),))
    assert query.run(("q", "r"), Evaluation()) == Tokenization((Token("unit", 0, 2),))
    assert query.run(("p", "r"), Evaluation()).failure == 1
    assert query.run(("q", "r", "r"), Evaluation()).failure == 2
    for size in range(5):
        for word in product(inputs.symbols, repeat=size):
            assert query.run(word, Evaluation()) == source.reference_tokenize(word)
    # Prepared conversions are reusable independently, without mutable state on the binding.
    first = binding.prepare_input(("p",), Evaluation())
    second = binding.prepare_input(("q", "r"), Evaluation())
    observed = Tokenization((Token("unit", 0, 2),))
    assert cast(Tokenization, binding.observe_result(observed, second.provenance, Evaluation())).tokens[0].end == 2
    assert cast(Tokenization, binding.observe_result(observed, first.provenance, Evaluation())).tokens[0].end == 1
    extra = DefinitionKey("tests", "index-placement")
    placement = SemanticMapping(frozenset({TOKENIZATION}), input_map=extra).bind(
        destination,
        destination,
        inputs=InputCorrespondence(
            extra,
            destination.input,
            destination.input,
            lambda word, _e: AdaptedInput(word),
            accepts=INDEX_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
    )
    composite = compose_bindings(
        replace(MAPPING, input_map=(EXPAND, extra), result_map=SPANS, result_observer=RESTORE),
        origin,
        destination,
        (binding, placement),
        Evaluation(),
    )
    report = compare_execution(
        composite,
        ((), ("p",), ("q", "r"), ("p", "r")),
        lambda word, e: query.run(cast(tuple[str, ...], word), e),
        lambda word, e: kernels().run(encoded, cast(tuple[int, ...], word), e),
        source_result=TOKENIZATION_RESULT,
    )
    assert report.checked == 4 and report.mismatch is None
    with pytest.raises(ContractError, match="exact source boundary"):
        binding.observe_result(Tokenization((Token("unit", 0, 1),)), first.provenance, Evaluation())
    limited = Evaluation(ResourceBudget(max_operations=25))
    with pytest.raises(ResourceLimit):
        binding.prepare_input(("p",) * 100, limited)
    assert limited.usage.operations > 0 and limited.usage.bytes > 0
    partial = Evaluation(ResourceBudget(max_operations=4))
    with pytest.raises(ResourceLimit):
        binding.observe_result(observed, second.provenance, partial)
    assert partial.usage.operations > 0
