"""Input applicability is request work, including exclusion and interrupted preparation."""

from dataclasses import dataclass

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, acceptor_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True)
class AllZero:
    schema: MachineSchema


def test_argument_scan_and_allocation_share_the_request_before_kernel_execution() -> None:
    source = MachineIR.from_relation(AllZero(acceptor_schema(FiniteSymbols((0, 1)).type)))
    registry = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("tests", "zero-query"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    executed: list[bool] = []

    def supports(_s: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        seen: set[int] = set()
        for event in word:
            evaluation.consume(operations=1)
            if event not in seen:
                evaluation.consume(bytes=16)
                seen.add(event)
            if event != 0:
                return False
        return True

    def run(_s: Snapshot[MachineBody], _word: tuple[int, ...], _evaluation: Evaluation) -> bool:
        executed.append(True)
        return True

    registry.register(Kernel(DefinitionKey("tests", "zero"), lambda _: True, run, supports_argument=supports))
    for size in (10, 1000):
        request = Evaluation()
        request.snapshot(source)
        before = request.usage
        assert registry.run(source, (0,) * size, request)
        assert request.usage.operations - before.operations == size + 2  # Dispatch and result publication.
        assert request.usage.bytes - before.bytes == 16
    executed.clear()
    for budget in (ResourceBudget(max_operations=20), ResourceBudget(max_bytes=0)):
        request = Evaluation()
        request.snapshot(source)
        before = request.usage
        with request.allowance(budget), pytest.raises(ResourceLimit):
            registry.run(source, (0,) * 1000, request)
        assert request.usage.operations > before.operations and not executed
    request = Evaluation()
    request.snapshot(source)
    before = request.usage
    with pytest.raises(MissingImplementation):
        registry.run(source, (0,) * 100 + (1,), request)
    assert request.usage.operations - before.operations == 102
    assert request.usage.bytes - before.bytes == 32 and not executed
