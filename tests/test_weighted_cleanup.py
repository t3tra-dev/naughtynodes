"""Explicit-close external resources survive exactly one weighted request."""

from __future__ import annotations

import os
from collections.abc import Generator
from dataclasses import dataclass
from typing import Literal

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.encoded.lowering.from_weighted_output import config_kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.weighted_output import (
    TerminalOutput,
    WeightedComposition,
    WeightedConfigSource,
    WeightedEdge,
    WeightedTraversal,
    execution_kernels,
    materialize,
    open_configs,
)
from naughtynodes.semantics.weights import weighted_output_schema
from naughtynodes.semantics.words import Emission
from naughtynodes.transition import MachineSchema

type Failure = Literal["none", "open", "initial", "successors", "terminal"]
opened: list[Cursor] = []


@dataclass(frozen=True, slots=True)
class Provider:
    domain: Type[object]
    failure: Failure = "none"
    close_error: bool = False

    @property
    def output_domain(self) -> Type[object]:
        return self.domain

    @property
    def schema(self) -> MachineSchema:
        return weighted_output_schema(self.domain, self.domain)

    def open(self, evaluation: Evaluation) -> WeightedTraversal:
        if self.failure == "open":
            raise ResourceLimit("Provider open failed.")
        evaluation.consume(bytes=32)
        cursor = Cursor(self)
        opened.append(cursor)
        return cursor


class Cursor:
    def __init__(self, owner: Provider) -> None:
        self.owner = owner
        self.fd = os.open(os.devnull, os.O_RDONLY)
        self.close_count = 0
        self.initial = -1 if owner.failure == "initial" else 0

    def close(self) -> None:
        self.close_count += 1
        os.close(self.fd)
        if self.owner.close_error:
            raise ContractError("Provider cleanup failed.")

    def successors(self, config: int, label: int, evaluation: Evaluation) -> tuple[WeightedEdge, ...]:
        evaluation.consume(operations=1)
        return (
            WeightedEdge(
                label, -1 if self.owner.failure == "successors" else config, Emission(Word(self.owner.domain, ())), 1
            ),
        )

    def terminal(self, config: int, evaluation: Evaluation) -> tuple[TerminalOutput, ...]:
        evaluation.consume(states=1)
        return (TerminalOutput(Emission(Word(self.owner.domain, ())), -1 if self.owner.failure == "terminal" else 1),)


def resolve(snapshot: Snapshot[object]) -> WeightedConfigSource | None:
    if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, (Provider, WeightedComposition)):
        return snapshot.body.relation
    return None


CONFIGS = Capability(DefinitionKey("tests.weighted", "resources"), resolve)


@pytest.fixture(autouse=True)
def resources() -> Generator[None]:
    opened.clear()
    yield
    # Keep a failed lifecycle assertion from leaking test-process descriptors.
    for cursor in opened:
        if cursor.close_count == 0:
            os.close(cursor.fd)


def assert_closed(count: int) -> None:
    assert len(opened) == count
    assert all(cursor.close_count == 1 for cursor in opened)
    for cursor in opened:
        with pytest.raises(OSError):
            os.fstat(cursor.fd)


@pytest.mark.parametrize("consumer", ("python", "native", "materialize"))
@pytest.mark.parametrize("failure", ("none", "initial", "successors", "terminal", "budget"))
def test_all_consumers_close_on_success_validation_failure_and_budget(consumer: str, failure: str) -> None:
    domain = FiniteSymbols[str](("a",))
    mode: Failure = (
        "initial"
        if failure == "initial"
        else "successors"
        if failure == "successors"
        else ("terminal" if failure == "terminal" else "none")
    )
    source = MachineIR.from_relation(Provider(domain.type, mode))
    snapshot = Evaluation().snapshot(source)
    request = Evaluation(ResourceBudget(max_states=0) if failure == "budget" else None)

    def run() -> object:
        if consumer == "materialize":
            return materialize(snapshot, request, capability=CONFIGS)
        kernels = config_kernels(CONFIGS) if consumer == "native" else execution_kernels(CONFIGS)
        return kernels.run(source, (0,), request)

    if failure == "none":
        run()
    else:
        with pytest.raises(ResourceLimit if failure == "budget" else ContractError):
            run()
    assert_closed(1)


@pytest.mark.parametrize("failure", ("open", "initial", "budget"))
def test_composition_rolls_back_partially_opened_occurrences(failure: str) -> None:
    domain = FiniteSymbols[str](("a",))
    first = Provider(domain.type)
    second = Provider(domain.type, "open" if failure == "open" else "initial" if failure == "initial" else "none")
    source = WeightedComposition((first, first, second))
    request = Evaluation(ResourceBudget(max_states=0) if failure == "budget" else None)
    with pytest.raises(ContractError if failure == "initial" else ResourceLimit):
        open_configs(source, request)
    assert_closed(2 if failure == "open" else 3)


def test_close_is_idempotent_and_closed_handles_are_unusable() -> None:
    domain = FiniteSymbols[str](("a",))
    provider = Provider(domain.type)
    request = Evaluation()
    traversal = open_configs(WeightedComposition((provider, provider)), request)
    traversal.close()
    traversal.close()
    with pytest.raises(ContractError, match="closed"):
        traversal.terminal(traversal.initial, request)
    assert_closed(2)


def test_cleanup_failure_keeps_primary_error_and_closes_all_factors() -> None:
    domain = FiniteSymbols[str](("a",))
    source = WeightedComposition((Provider(domain.type, close_error=True), Provider(domain.type, "open")))
    request = Evaluation()
    with pytest.raises(ResourceLimit, match="Provider open failed") as failure:
        open_configs(source, request)
    assert failure.value.diagnostic.cleanup_failed
    assert any(d.code == "cleanup-failure" for d in request.diagnostics)
    assert_closed(1)


def test_successful_computation_cannot_hide_cleanup_failure() -> None:
    domain = FiniteSymbols[str](("a",))
    provider = Provider(domain.type, close_error=True)
    source = MachineIR.from_relation(WeightedComposition((provider, provider)))
    with pytest.raises(ContractError, match="Provider cleanup failed") as failure:
        execution_kernels(CONFIGS).run(source, (), Evaluation())
    assert failure.value.diagnostic.cleanup_failed
    assert_closed(2)
