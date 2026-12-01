"""Diagnostic coordinates follow the same request provenance as successful observations."""

from dataclasses import replace
from typing import cast

import pytest
from nn_demo.lexical import Expansion, ExpansionStream

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.encoded.value_output import kernels
from naughtynodes.execution import Execution, Session
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Transaction
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, ResourceLimit, Undefined
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import (
    Continuation,
    InputCorrespondence,
    SemanticBinding,
    SemanticMapping,
    compose_bindings,
    observe_failure,
)
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.machine.words import RegisterWords
from naughtynodes.models import ExistentialAcceptor, Lexer, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, SYMBOL_WORD_INPUT, WORD_FUNCTION
from naughtynodes.validation import compare_failures
from naughtynodes.word_execution import WordSession


def expanded(
    initial: int = 2, *, composite: bool = False
) -> tuple[
    RegisterTransducer[str, str], RegisterTransducer[str, str], SemanticBinding, Execution[tuple[str, ...], object]
]:
    inputs = FiniteSymbols[str](("p",))
    internal = FiniteSymbols[str](("a", "b"), context=inputs.context)
    outputs = FiniteSymbols[str](("ok",), context=inputs.context)

    def make(domain: FiniteSymbols[str], amount: int) -> RegisterTransducer[str, str]:
        with RegisterTransducer.builder(input_domain=domain, output_domain=outputs, fields=("n",)) as b:
            q = b.state()
            b.set_initial(q, values=(initial,))
            b.set_final(q)
            b.transition(
                source=q, target=q, guard=b.boolean(True), updates={"n": b.subtract(b.field("n"), b.integer(amount))}
            )
            return b.finish(accept=b.boolean(True))

    source, target = make(inputs, 2), make(internal, 1)
    encoded = lower(target.ir)
    body = Evaluation().snapshot(encoded).body
    key = DefinitionKey("tests.diagnostic", "expand")
    mapping = SemanticMapping(frozenset({WORD_FUNCTION}), input_map=key)
    expansion = Expansion(inputs, internal, (("a", "b"),))
    origin, destination = source.ir.observation, target.ir.observation
    assert origin is not None and destination is not None
    binding = mapping.bind(
        origin,
        destination,
        inputs=InputCorrespondence(
            key,
            inputs.type,
            internal.type,
            expansion.prepare,
            stream=lambda e: ExpansionStream(expansion, e),
            restore_position=expansion.restore_position,
            accepts=SYMBOL_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
    )
    if composite:
        identity = SemanticMapping.preserve(WORD_FUNCTION).bind(destination, destination)
        binding = compose_bindings(mapping, origin, destination, (binding, identity), Evaluation())
    contract = LoweringContract(DefinitionKey("tests.diagnostic", "lower"), (STAGE,), ENCODED, mapping)

    def adapt(ir: MachineIR) -> EncodedIR:
        def execute(_request: Evaluation) -> Snapshot[EncodedBody]:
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
    execution = Execution[tuple[str, ...], object](
        WORD_FUNCTION, planner, inputs=SYMBOL_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    execution.register(DefinitionKey("tests.diagnostic", "native-query"), EncodedIR, kernels())
    return source, target, binding, execution


@pytest.mark.parametrize("composite", (False, True))
def test_batch_and_continuation_restore_exact_positions_before_releasing_traces(composite: bool) -> None:
    source, target, binding, execution = expanded(composite=composite)
    assert execution.plan(source.ir).run(("p",), Evaluation()) == ()
    with pytest.raises(Undefined) as failed:
        execution.plan(source.ir).run(("p", "p"), Evaluation())
    details = dict(failed.value.diagnostic.details)
    assert details["position"] == "1" and details["internal_position"] == "2"
    assert details["position_mapping"] == "exact" and details["field_name"] == "n"
    assert "region" in details and "expression" in details
    request = Evaluation()
    relation = request.snapshot(target).body.relation
    assert isinstance(relation, RegisterOutputRelation)
    stream = Session(
        (binding,),
        cast(Continuation[object, object], WordSession(RegisterWords(relation), request)),
        request,
        result=INDEX_WORD_RESULT,
    )
    stream.feed(("p",))
    with pytest.raises(Undefined) as failed:
        stream.feed(("p",))
    details = dict(failed.value.diagnostic.details)
    assert details["position"] == "1" and details["internal_position"] == "2"
    assert stream.closed and stream.pending_size == 0
    request = Evaluation()
    encoded = lower(target.ir)
    report = compare_failures(
        binding,
        (("p", "p"), ("p", "p", "p")),
        lambda word, e: source.reference_transduce(cast(tuple[str, ...], word), evaluation=e),
        lambda word, e: kernels().run(encoded, cast(tuple[int, ...], word), e),
        evaluation=request,
    )
    assert report.checked == 2 and report.mismatch is None
    assert request.usage.operations > 0 and request.usage.bytes > 0


def test_interior_positions_and_missing_correspondences_remain_explicitly_unknown() -> None:
    source, _target, binding, execution = expanded(initial=1)
    with pytest.raises(Undefined) as failed:
        execution.plan(source.ir).run(("p",), Evaluation())
    details = dict(failed.value.diagnostic.details)
    assert "position" not in details and details["internal_position"] == "1"
    assert details["position_mapping"] == "unavailable"
    assert binding.inputs is not None
    missing = replace(binding, inputs=replace(binding.inputs, restore_position=None))
    error = ContractError("original", diagnostic=Diagnostic("contract", "original", (("position", "2"),)))
    observe_failure(error, (missing,), (None,), Evaluation())
    assert "position" not in dict(error.diagnostic.details)
    assert dict(error.diagnostic.details)["internal_position"] == "2"


def test_exhausted_position_restoration_preserves_the_original_failure_and_usage() -> None:
    _source, _target, binding, _execution = expanded()
    prepared = binding.prepare_input(("p", "p"), Evaluation())
    request = Evaluation(ResourceBudget(max_operations=0))
    error = ResourceLimit(
        "original exhaustion", diagnostic=Diagnostic("ResourceLimit", "original", (("position", "2"),))
    )
    observe_failure(error, (binding,), (prepared.provenance,), request)
    assert str(error) == "original exhaustion" and error.diagnostic.code == "ResourceLimit"
    details = dict(error.diagnostic.details)
    assert details["internal_position"] == "2" and "position" not in details
    assert details["position_mapping_failure"] == "ResourceLimit"
    assert request.usage.operations == 0


def test_unmapped_failure_sites_are_not_reported_as_a_successful_comparison() -> None:
    source, target, binding, _ = expanded()
    assert binding.inputs is not None
    binding = replace(binding, inputs=replace(binding.inputs, restore_position=None))
    encoded = lower(target.ir)
    comparison = compare_failures(
        binding,
        (("p", "p"),),
        lambda word, e: source.reference_transduce(cast(tuple[str, ...], word), evaluation=e),
        lambda word, e: kernels().run(encoded, cast(tuple[int, ...], word), e),
    )
    assert comparison.checked == 1 and comparison.mismatch is not None


@pytest.mark.parametrize("split", (0, 1, 2, 3))
def test_lexer_input_failures_use_absolute_positions_across_pending_chunks(split: int) -> None:
    from naughtynodes.encoded.lexer import kernels as lexer_kernels
    from naughtynodes.encoded.lowering.from_lexical import lower as lower_lexer

    with Lexer.builder(input_domain=FiniteSymbols[str](("a", "b"))) as b:
        b.rule("LONG", (("a", "a", "a", "b"),))
        source = b.finish()
    word = ("a", "a", "a", "outside")
    with pytest.raises(ContractError) as batch:
        source.tokenize(word)
    request = Evaluation()
    stream = source.stream(evaluation=request)
    stream.feed(word[:split])
    assert stream.position == 0 and stream.pending_size == split
    before = request.usage.operations
    with pytest.raises(ContractError) as failed:
        stream.feed(word[split:])
    assert failed.value.diagnostic.code == batch.value.diagnostic.code == "input-domain"
    assert dict(failed.value.diagnostic.details)["position"] == dict(batch.value.diagnostic.details)["position"] == "3"
    assert request.usage.operations > before and stream.closed and stream.pending_size == 0
    # Native input range failures and the uint32 adapter have the same coordinates.
    encoded = lower_lexer(source.ir)
    dispatch = lexer_kernels()
    for invalid in (-1, 99):
        stream = dispatch.select_stream(encoded, Evaluation())()
        stream.feed((0,) * split)
        with pytest.raises(ContractError) as failed:
            stream.feed((0,) * (3 - split) + (invalid,))
        assert failed.value.diagnostic.code == "input-domain"
        assert dict(failed.value.diagnostic.details)["position"] == "3"
        assert stream.closed


@pytest.mark.parametrize("actual", ("input-domain", "field-domain", "ContractError", "native-contract"))
def test_failure_comparison_distinguishes_violated_conditions_at_the_same_position(
    acceptor: ExistentialAcceptor[str], actual: str
) -> None:
    from naughtynodes.semantics.acceptance import LANGUAGE

    observation = acceptor.ir.observation
    assert observation is not None
    binding = SemanticMapping.preserve(LANGUAGE).bind(observation, observation)

    def fail(code: str) -> None:
        raise ContractError("same site", diagnostic=Diagnostic(code, "same site", (("position", "3"),)))

    report = compare_failures(
        binding, ((0, 0, 0, 2),), lambda _w, _e: fail("input-domain"), lambda _w, _e: fail(actual)
    )
    assert report.checked == 1
    assert (report.mismatch is None) == (actual == "input-domain")


@pytest.mark.parametrize("actual", (Undefined, ContractError))
def test_same_diagnostic_does_not_equate_semantic_partiality_and_broken_contracts(
    acceptor: ExistentialAcceptor[str], actual: type[Undefined] | type[ContractError]
) -> None:
    from naughtynodes.semantics.acceptance import LANGUAGE

    observation = acceptor.ir.observation
    assert observation is not None
    binding = SemanticMapping.preserve(LANGUAGE).bind(observation, observation)

    def fail(kind: type[Undefined] | type[ContractError]) -> None:
        raise kind("same site", diagnostic=Diagnostic("custom-domain", "same site", (("position", "3"),)))

    report = compare_failures(binding, ((0,),), lambda _w, _e: fail(Undefined), lambda _w, _e: fail(actual))
    assert report.checked == 1
    assert (report.mismatch is None) == (actual is Undefined)


@pytest.mark.parametrize("candidate_fails", (False, True))
def test_cleanup_failure_is_not_a_semantic_sample(acceptor: ExistentialAcceptor[str], candidate_fails: bool) -> None:
    from naughtynodes.semantics.acceptance import LANGUAGE

    observation = acceptor.ir.observation
    assert observation is not None
    binding = SemanticMapping.preserve(LANGUAGE).bind(observation, observation)

    class Owner:
        def close(self) -> None:
            raise Undefined("close failed", diagnostic=Diagnostic("extension-close", "close failed"))

    def fail(_word: object, evaluation: Evaluation) -> None:
        close_all((Owner(),), evaluation)

    with pytest.raises(Undefined) as failed:
        compare_failures(
            binding,
            ((0,),),
            (lambda _w, _e: False) if candidate_fails else fail,
            fail if candidate_fails else (lambda _w, _e: False),
        )
    assert failed.value.diagnostic.cleanup_failed


def test_structured_chunk_failure_retains_source_location_and_wrapper_context() -> None:
    from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
    from naughtynodes.encoded.repr import STAGE
    from naughtynodes.execution import Session

    _source, target, binding, _execution = expanded()
    from naughtynodes.encoded.lowering.from_register_output import lower as lower_output

    source = lower_output(target.ir)

    def fail(*_args: object) -> None:
        raise ContractError(
            "bad symbol",
            diagnostic=Diagnostic("invalid-event", "bad symbol", (("position", "2"), ("op", "input")), ("rule", "3")),
        )

    from naughtynodes.encoded.operations import transduction_kernels as output_kernels

    registry = Kernels[EncodedBody, tuple[int, ...], object](WORD_FUNCTION, STAGE)
    registry.register(
        Kernel(
            DefinitionKey("tests", "diagnostic"),
            lambda _: True,
            lambda _s, _a, _e: None,
            stream=StreamKernel(lambda _s, e: output_kernels().select_stream(source, e)(), check_chunk=fail),
        )
    )
    request = Evaluation()
    stream = Session(
        (binding,),
        cast(Continuation[object, object], registry.select_stream(source, request)()),
        request,
        result=INDEX_WORD_RESULT,
    )
    with pytest.raises(ContractError) as caught:
        stream.feed(("p", "p"))
    diagnostic = caught.value.diagnostic
    assert diagnostic.code == "invalid-event" and diagnostic.path == ("rule", "3")
    details = dict(diagnostic.details)
    assert details["position"] == "1" and details["internal_position"] == "2"
    assert details["op"] == "input" and details["phase"] == "chunk"
    assert details["kernel"] == "tests.diagnostic" and stream.closed
