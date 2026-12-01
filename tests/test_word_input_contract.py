"""A received word is checked before semantic rejection can skip its suffix."""

from dataclasses import dataclass
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.foundation.semantics import PENDING
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.semantics.words import subsequential_schema
from naughtynodes.standard import transduction
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSession, WordStepper


@pytest.mark.parametrize("encoded", (False, True))
@pytest.mark.parametrize("streaming", (False, True))
def test_execution_rejects_invalid_suffix_even_after_a_refusing_prefix(encoded: bool, streaming: bool) -> None:
    domain = FiniteSymbols[str](("a",))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as builder:
        state = builder.state()
        builder.set_initial(state)
        source = builder.finish()
    ir = lower(source.ir) if encoded else source.ir
    runtime, request = transduction(), Evaluation()
    session = runtime.stream(ir, request) if streaming else None
    with pytest.raises(ContractError) as failed:
        if session is None:
            runtime.plan(ir).run((0, 9), request)
        else:
            session.feed((0, 9), final=True)
    assert failed.value.diagnostic.code == "input-domain"
    assert dict(failed.value.diagnostic.details)["position"] == "1"
    assert session is None or session.closed


class Steps:
    def __init__(self) -> None:
        self.calls = 0
        self.closes = 0

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...] | None:
        self.calls += 1
        return None if event == 0 else (event,)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...]:
        return ()

    def close(self) -> None:
        self.closes += 1


@dataclass(frozen=True)
class Provider:
    domain: FiniteSymbols[str] | IntegerSymbols
    factory: PureFunction[[Evaluation], WordStepper]

    @property
    def schema(self) -> MachineSchema:
        return subsequential_schema(self.domain.type, self.domain.type)

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        return self.factory(evaluation)


def session(domain: FiniteSymbols[str] | IntegerSymbols, request: Evaluation) -> tuple[WordSession, Steps]:
    steps = Steps()
    return WordSession(Provider(domain, PureFunction(lambda _: steps)), request), steps


@pytest.mark.parametrize("scalar", (False, True))
@pytest.mark.parametrize("final", (False, True))
def test_input_validation_precedes_steps_and_preserves_absolute_positions(scalar: bool, final: bool) -> None:
    domain = IntegerSymbols(minimum=0, maximum=1) if scalar else FiniteSymbols[str](("a", "b"))
    stream, steps = session(domain, Evaluation())
    assert stream.feed((1,)) is PENDING
    with pytest.raises(ContractError) as failed:
        stream.feed((0, 9), final=final)
    assert failed.value.diagnostic.code == "input-domain"
    assert dict(failed.value.diagnostic.details)["position"] == "2"
    assert steps.calls == 1 and steps.closes == 1 and stream.closed and stream.pending_size == 0
    stream.close()
    assert steps.closes == 1


def test_input_scan_charges_partial_work_before_rejection_and_closes_on_exhaustion() -> None:
    request = Evaluation()
    stream, steps = session(FiniteSymbols[str](("a",)), request)
    before = request.usage.operations
    with request.allowance(ResourceBudget(max_operations=5)), pytest.raises(ResourceLimit):
        stream.feed((0,) * 100, final=True)
    assert request.usage.operations - before == 5
    assert stream.closed and steps.calls == 0 and steps.closes == 1


def test_empty_input_and_valid_rejection_keep_their_semantic_results() -> None:
    domain = FiniteSymbols[str](("a",))
    stream, steps = session(domain, Evaluation())
    assert stream.feed(()) is PENDING
    assert stream.feed((), final=True) == ()
    assert steps.calls == 0 and steps.closes == 1
    stream, steps = session(domain, Evaluation())
    assert stream.feed((0, 0), final=True) is None
    assert steps.calls == 1 and steps.closes == 1
    stream, steps = session(domain, Evaluation())
    with pytest.raises(ContractError, match="immutable"):
        stream.feed(cast(tuple[int, ...], [0, 0]))
    assert steps.calls == 0 and steps.closes == 1
