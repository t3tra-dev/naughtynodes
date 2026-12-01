"""A separately compiled package adds layout, kernel, checks, preparation and backend."""

from dataclasses import replace

import pytest
from nn_native_demo.backend import DenseBackend
from nn_native_demo.layout import DENSE_LOOKUP, LAYOUT, install_kernel
from nn_native_demo.packing import PACK, install

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import acceptance_kernels, accepts
from naughtynodes.encoded.repr import validate_snapshot
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, Ref
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT


def machine() -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols[str](("a", "b"))) as b:
        first, last = b.state(), b.state()
        b.set_initial(first)
        b.set_final(last)
        b.transition(source=first, input=None, target=last)
        b.transition(source=last, input=b.symbol("a"), target=last)
        return b.finish()


def test_external_native_backend_selects_upstream_determinization_and_same_stage_layout() -> None:
    source = machine()
    pipeline = Compiler()
    install(pipeline)
    evaluation = Evaluation()
    executable = pipeline.compile(source, target=DenseBackend(), evaluation=evaluation)
    for word in ("", "a", "aa", "ab", "b"):
        assert executable.accepts(word) == source.accepts(tuple(word))
    selected = [item.message for item in evaluation.diagnostics if item.code == "selected-preparation"]
    assert selected == ["naughtynodes.machine.determinize", str(PACK.definition)]
    assert executable.table.__class__.__module__ == "nn_native_demo._dense"


def test_same_encoded_type_capability_selects_layout_and_external_kernel() -> None:
    source = machine()
    pipeline = Compiler()
    install(pipeline)
    # Begin from a deterministic source, so only the same-stage layout change is needed.
    from naughtynodes.machine.opt import determinize

    encoded = pipeline.lower(determinize(source.ir), to=EncodedIR)
    evaluation = Evaluation()
    packed = pipeline.planner.prepare(
        encoded, (Deterministic,), pipeline.checkers, evaluation, capabilities=(DENSE_LOOKUP,)
    )
    assert packed.layout == LAYOUT and packed is not encoded
    assert isinstance(pipeline.checkers.evaluate(packed, Deterministic, evaluation), Proven)
    with pytest.raises(MissingImplementation):
        accepts(packed, (0,))
    kernels = acceptance_kernels()
    install_kernel(kernels)
    assert kernels.run(packed, (0, 0), Evaluation())
    assert not kernels.run(packed, (1,), Evaluation())
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, pipeline.planner, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(DefinitionKey("tests", "custom-native"), EncodedIR, kernels)
    assert runtime.plan(packed).run((0,), Evaluation())
    # Owner retains the native payload after the source IR is released.
    del source, encoded
    assert kernels.run(packed, (), Evaluation())
    with pytest.raises(ResourceLimit):
        kernels.run(packed, (), Evaluation(ResourceBudget(max_bytes=0)))
    request = Evaluation()
    with pytest.raises(ContractError):
        kernels.run(packed, (0,) * 100 + (2,), request)
    assert request.usage.operations > 200
    request = Evaluation(ResourceBudget(max_operations=120))
    with pytest.raises(ResourceLimit):
        kernels.run(packed, (0,) * 100, request)
    assert request.usage.operations == 120


def test_a_false_capability_promise_cannot_reach_backend_emission() -> None:
    def unchanged(source: EncodedIR) -> EncodedIR:
        return source

    pipeline = Compiler()
    pipeline.planner.register_preparation(
        replace(PACK, definition=DefinitionKey("tests", "fake-dense")),
        unchanged,
        provides=(DENSE_LOOKUP,),
    )
    with pytest.raises(MissingImplementation, match="capability"):
        pipeline.compile(machine(), target=DenseBackend())


def test_backend_capabilities_disambiguate_alternative_lowering_routes() -> None:
    from nn_native_demo.packing import pack

    from naughtynodes.encoded.lowering.from_machine import CONTRACT, lower
    from naughtynodes.machine.repr import MachineIR

    pipeline = Compiler()
    install(pipeline)
    contract = replace(CONTRACT, definition=DefinitionKey("tests", "direct-dense"))

    def direct(source: MachineIR) -> EncodedIR:
        prepared = pack(lower(source, checkers=pipeline.checkers), checkers=pipeline.checkers)
        return EncodedIR(
            Ref.deferred(
                Call(
                    source.context,
                    contract,
                    (source.reference,),
                    lambda e: e.snapshot(prepared),
                    lambda s: validate_snapshot(s, source.context, source.schema, LAYOUT),
                    preparations=(prepared.reference,),
                )
            ),
            source.schema,
            LAYOUT,
        )

    pipeline.planner.register(
        contract,
        direct,
        preserves=(Deterministic,),
        provides=(DENSE_LOOKUP,),
    )
    source = machine()
    with pytest.raises(ContractError, match="different declarations"):
        pipeline.lower(source, to=EncodedIR)
    program = pipeline.compile(source, target=DenseBackend())
    assert program.accepts("aa") and not program.accepts("b")
