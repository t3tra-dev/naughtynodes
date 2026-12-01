from dataclasses import replace
from itertools import product
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.lowering.from_capture import lower
from naughtynodes.machine.operations import transduction_kernels as machine_kernels
from naughtynodes.models import CaptureMatcher
from naughtynodes.semantics.captures import CAPTURE_MATCH, CAPTURE_RESULT, CaptureMatch, Span
from naughtynodes.semantics.words import INDEX_WORD_INPUT, SYMBOL_WORD_INPUT
from naughtynodes.standard import capturing
from naughtynodes.validation import compare_execution


def matcher() -> CaptureMatcher[str]:
    domain = FiniteSymbols(tuple("abx"))
    with CaptureMatcher.builder(input_domain=domain, groups=("left", "right", "empty", "absent")) as b:
        q, a, z = b.state(), b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, target=a, input="a", marks=(b.begin("left"), b.begin("empty"), b.end("empty")))
        b.transition(source=a, target=a, input="a")
        b.transition(source=a, target=z, input="b", marks=(b.end("left"), b.begin("right")))
        b.transition(source=z, target=z, input="b")
        b.set_final(z, marks=(b.end("right"),))
        return b.finish()


def test_captures_lower_to_native_words_and_observe_full_match_empty_and_absent() -> None:
    source = matcher()
    assert not source.ir.reference.cached
    request = Evaluation()
    assert source.match("aabbb", evaluation=request) == CaptureMatch(
        Span(0, 5), (("left", Span(0, 2)), ("right", Span(2, 5)), ("empty", Span(0, 0)), ("absent", None))
    )
    assert any(d.code == "selected-kernel" and "native" in d.message for d in request.diagnostics)
    for n in range(5):
        for word in product("abx", repeat=n):
            assert source.match(word) == source.reference_match(word)
    assert source.match("aabx") is None
    target = lower(source.ir)
    binding = target.reference.plan.semantics if target.reference.plan is not None else None
    assert binding is not None
    report = compare_execution(
        binding,
        ((), (0, 1), (0, 0, 1, 1), (2,)),
        lambda word, e: e.snapshot(source.ir).body.match(cast(tuple[int, ...], word), e),
        lambda word, e: machine_kernels().run(target, cast(tuple[int, ...], word), e),
        source_result=CAPTURE_RESULT,
    )
    assert report.checked == 4 and report.mismatch is None
    # An additional identity layout lowering retains the capture observer.
    host = capturing()
    encoded = Execution[tuple[int, ...], CaptureMatch | None](
        CAPTURE_MATCH, host.planner, checkers=host.checkers, inputs=INDEX_WORD_INPUT, result=CAPTURE_RESULT.definition
    )
    encoded.register(DefinitionKey("tests", "encoded-capture"), EncodedIR, transduction_kernels())
    assert encoded.plan(source.ir).run((0, 1), Evaluation()) == source.match("ab")
    artifact = Compiler().lower(source.ir, to=EncodedIR)
    assert Evaluation().snapshot(artifact).body.schema == artifact.schema


def test_empty_full_match_is_distinct_from_rejection_and_unmatched_capture() -> None:
    domain = FiniteSymbols[str](("a",))
    with CaptureMatcher.builder(input_domain=domain, groups=("empty", "absent")) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, marks=(b.begin("empty"), b.end("empty")))
        source = b.finish()
    assert source.match(()) == CaptureMatch(Span(0, 0), (("empty", Span(0, 0)), ("absent", None)))
    assert source.match("a") is None


@pytest.mark.parametrize("kind", ("overlap", "unclosed", "repeated", "close-first", "foreign"))
def test_invalid_capture_programs_never_publish(kind: str) -> None:
    domain = FiniteSymbols[str](("a",))
    with CaptureMatcher.builder(input_domain=domain, groups=("g",)) as other:
        foreign = other.begin("g")
    with CaptureMatcher.builder(input_domain=domain, groups=("g",)) as b:
        q, f = b.state(), b.state()
        b.set_initial(q)
        b.set_final(f)
        marks = (foreign,) if kind == "foreign" else (b.end("g"),) if kind == "close-first" else (b.begin("g"),)
        if kind == "repeated":
            marks = (b.begin("g"), b.end("g"), b.begin("g"))
        b.transition(source=q, target=f, input="a", marks=marks)
        if kind == "overlap":
            b.transition(source=q, target=f, input="a")
        source = b.finish()
    with pytest.raises(ContractError):
        source.match("a")
    assert not source.ir.reference.cached


def test_capture_preparation_and_observation_failures_remain_budgeted() -> None:
    source = matcher()
    with pytest.raises(ResourceLimit):
        source.match("ab", budget=ResourceBudget(max_bytes=0))
    assert not source.ir.reference.cached
    source.match("ab")
    request = Evaluation(ResourceBudget(max_operations=100))
    with pytest.raises(ResourceLimit):
        source.match("a" * 1000 + "b", evaluation=request)
    assert request.usage.operations > 0
    assert source.match("ab") == source.reference_match("ab")
    target = lower(source.ir)
    plan = target.reference.plan
    assert plan is not None and plan.semantics is not None
    small = Evaluation(ResourceBudget(max_bytes=100))
    with pytest.raises(ResourceLimit):
        plan.semantics.observe_result((1, 0, 2, 3, 0, 4), None, small)
    assert small.usage.operations > 0


def test_capture_ranges_follow_query_local_input_provenance_across_lowerings() -> None:
    from nn_demo.lexical import EXPAND, RESTORE, SPANS, Expansion

    from naughtynodes.capture import STAGE as CAPTURE
    from naughtynodes.capture import CaptureIR
    from naughtynodes.capture_trace import RANGES, TRACE
    from naughtynodes.foundation import Snapshot
    from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
    from naughtynodes.foundation.ir import Attribute
    from naughtynodes.foundation.semantics import Correspondence, InputCorrespondence, SemanticMapping, compose_bindings
    from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
    from naughtynodes.planning import Planner
    from naughtynodes.semantics.words import WORD_FUNCTION

    inputs = FiniteSymbols[str](("p", "q", "r"))
    outputs = FiniteSymbols[str](("a", "b"), context=inputs.context)
    expansion = Expansion(inputs, outputs, (("a", "b"), ("a",), ("b",)))

    def whole(domain: FiniteSymbols[str], words: tuple[str, ...]) -> CaptureMatcher[str]:
        with CaptureMatcher.builder(input_domain=domain, groups=("whole",)) as b:
            q, f = b.state(), b.state()
            b.set_initial(q)
            for word in words:
                current = q
                for i, symbol in enumerate(word):
                    following = f if i == len(word) - 1 else b.state()
                    b.transition(
                        source=current, target=following, input=symbol, marks=(b.begin("whole"),) if i == 0 else ()
                    )
                    current = following
            b.set_final(f, marks=(b.end("whole"),))
            return b.finish()

    source, target = whole(inputs, ("p", "qr")), whole(outputs, ("ab",))
    lowered = lower(target.ir)
    plan = lowered.reference.plan
    assert plan is not None and plan.semantics is not None
    trace_binding = plan.semantics
    origin, destination = source.ir.observation, target.ir.observation
    assert origin is not None and destination is not None

    def spans(value: object, trace: Attribute, e: Evaluation, *, reverse: bool) -> CaptureMatch | None:
        if value is None:
            return None
        assert isinstance(value, CaptureMatch) and isinstance(trace, tuple)
        base, offsets = trace
        assert type(base) is int and isinstance(offsets, tuple)

        def boundary(index: int, request: Evaluation) -> int:
            request.consume(operations=1)
            if reverse:
                result = expansion.restore_position(index, trace, request)
            else:
                result = offsets[index - base] if 0 <= index - base < len(offsets) else None
            if type(result) is not int:
                raise ContractError("No exact source boundary for capture.")
            return result

        return value.remap(boundary, e)

    mapping = SemanticMapping(frozenset({CAPTURE_MATCH}), input_map=EXPAND, result_map=SPANS, result_observer=RESTORE)
    binding = mapping.bind(
        origin,
        destination,
        inputs=InputCorrespondence(
            EXPAND, inputs.type, outputs.type, expansion.prepare, accepts=SYMBOL_WORD_INPUT, produces=INDEX_WORD_INPUT
        ),
        results=Correspondence(
            SPANS,
            origin.result,
            destination.result,
            lambda v, p, e: spans(v, p, e, reverse=False),
            result=CAPTURE_RESULT,
            accepts=CAPTURE_RESULT.definition,
        ),
        observer=Correspondence(
            RESTORE,
            destination.result,
            origin.result,
            lambda v, p, e: spans(v, p, e, reverse=True),
            result=CAPTURE_RESULT,
            accepts=CAPTURE_RESULT.definition,
        ),
    )
    combined = SemanticMapping(
        frozenset({CAPTURE_MATCH}),
        target=WORD_FUNCTION,
        input_map=EXPAND,
        result_map=(SPANS, TRACE),
        result_observer=(RANGES, RESTORE),
    )
    contract = LoweringContract(DefinitionKey("tests", "expanded-captures"), (CAPTURE,), STAGE, combined)

    def adapt(ir: CaptureIR) -> MachineIR:
        assert lowered.observation is not None
        connected = compose_bindings(combined, origin, lowered.observation, (binding, trace_binding), Evaluation())

        def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
            return evaluation.snapshot(lowered)

        return MachineIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda _: None,
                    observation=lowered.observation,
                    binding=connected,
                    preparations=(lowered.reference,),
                )
            ),
            lowered.schema,
        )

    planner = Planner()
    planner.register(contract, adapt)
    runtime = Execution[tuple[str, ...], CaptureMatch | None](
        CAPTURE_MATCH, planner, inputs=SYMBOL_WORD_INPUT, result=CAPTURE_RESULT.definition
    )
    runtime.register(DefinitionKey("tests", "expanded-capture"), MachineIR, machine_kernels())
    for word in ("p", "qr", "q", "rr"):
        assert replace(source, runtime=runtime).match(word) == source.reference_match(word)
    assert replace(source, runtime=runtime).match("p") == CaptureMatch(Span(0, 1), (("whole", Span(0, 1)),))
    assert replace(source, runtime=runtime).match("qr") == CaptureMatch(Span(0, 2), (("whole", Span(0, 2)),))
    provenance = binding.prepare_input(("p",), Evaluation()).provenance
    with pytest.raises(ContractError, match="exact source boundary"):
        binding.observe_result(CaptureMatch(Span(0, 2), (("whole", Span(0, 1)),)), provenance, Evaluation())
