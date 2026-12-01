"""Suspended request owners all close; cleanup cannot hide the execution failure."""

from collections.abc import Generator

import pytest

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.foundation.evaluation import Request


def test_request_unwinding_preserves_failure_closes_parents_and_discards_transient_results() -> None:
    closed: list[str] = []
    held: list[Generator[Request[object], object, object]] = []
    attempts: list[str] = []
    failing = True
    primary = ResourceLimit("primary budget failure")

    def leaf(evaluation: Evaluation) -> Generator[Request[object], object, object]:
        evaluation.consume(operations=7)
        if failing:
            raise primary
        return 42
        yield  # The request uses the same scheduler protocol even without dependencies.

    def transient(_evaluation: Evaluation) -> Generator[Request[object], object, object]:
        attempts.append("transient")
        return None
        yield

    temporary = Request("transient", transient, reusable=lambda _: False)

    def child(_evaluation: Evaluation) -> Generator[Request[object], object, object]:
        try:
            yield temporary
            return (yield Request("leaf", leaf))
        finally:
            closed.append("child")
            if failing:
                raise RuntimeError("child cleanup failure")

    def own_child(evaluation: Evaluation) -> Generator[Request[object], object, object]:
        routine = child(evaluation)
        held.append(routine)  # Prevent garbage collection from masking a skipped close.
        return routine

    def parent(_evaluation: Evaluation) -> Generator[Request[object], object, object]:
        try:
            return (yield Request("child", own_child))
        finally:
            closed.append("parent")

    def own_parent(evaluation: Evaluation) -> Generator[Request[object], object, object]:
        routine = parent(evaluation)
        held.append(routine)
        return routine

    request = Evaluation()
    root = Request("parent", own_parent)
    with pytest.raises(ResourceLimit) as error:
        request.resolve(root)
    assert error.value is primary
    assert closed == ["child", "parent"]
    assert request.usage.operations >= 7
    assert "child cleanup failure" in dict(primary.diagnostic.details)["cleanup_failures"]
    assert any(item.code == "cleanup-failure" for item in request.diagnostics)
    failing = False
    assert request.resolve(root) == 42
    assert attempts == ["transient", "transient"]
    assert closed == ["child", "parent", "child", "parent"]
