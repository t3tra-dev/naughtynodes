"""Analysis dependencies share the request scheduler and immutable result resources."""

from collections.abc import Generator
from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Request
from naughtynodes.foundation.ir import Attributes
from naughtynodes.foundation.storage import observe_immutable
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Analysis, Assessment, Checker, Checkers, Property, Refuted, Unknown, Verdict


@pytest.mark.parametrize("cache_size", (0, 256))
@pytest.mark.parametrize("explicit_registration", (False, True))
def test_analysis_implementation_identity_is_fixed_before_request_and_cache_lookup(
    acceptor: ExistentialAcceptor[str], cache_size: int, explicit_registration: bool
) -> None:
    calls: list[int] = []

    @dataclass(frozen=True)
    class Compute:
        value: int = field(compare=False)

        def __call__(self, _snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> int:
            evaluation.consume(operations=1)
            calls.append(self.value)
            return self.value

    key = DefinitionKey("tests.analysis", "pinned-implementation")
    first = Analysis(key, STAGE, Compute(1))
    other = Analysis(key, STAGE, Compute(2))
    assert first == other and first.compute is not other.compute
    alias = replace(first)
    checks = Checkers(cache_size=cache_size)
    if explicit_registration:
        checks.register_analysis(first)
    snapshot = Evaluation().snapshot(acceptor)
    request = Evaluation()
    pending = checks.analysis_request(first, snapshot, request)
    assert calls == []
    # Merely creating a pending request pins its implementation, even with no cached result.
    with pytest.raises(ContractError, match="cannot change implementation"):
        checks.register_analysis(other)
    with pytest.raises(ContractError, match="cannot change implementation"):
        checks.analysis_request(other, snapshot, request)
    assert calls == []
    checks.register_analysis(alias)
    assert request.resolve(pending) == checks.analyze(alias, snapshot, request) == 1
    assert calls == [1]
    # A matching cache key must never bypass implementation validation.
    for evaluation in (request, Evaluation()):
        with pytest.raises(ContractError, match="cannot change implementation"):
            checks.analyze(other, snapshot, evaluation)
    assert calls == [1]
    assert checks.analyze(alias, snapshot, Evaluation()) == 1
    assert calls == ([1, 1] if cache_size == 0 else [1])
    # Declaration lookup deliberately returns the host-bound implementation.
    assert checks.registered_analysis(other) is first
    independent = Checkers(cache_size=cache_size)
    independent.register_analysis(other)
    assert independent.analyze(other, snapshot, Evaluation()) == 2
    assert calls[-1] == 2


def test_analysis_registration_checks_stage_as_well_as_callable(acceptor: ExistentialAcceptor[str]) -> None:
    from naughtynodes.foundation.ir import Stage
    from naughtynodes.machine.repr import MachineBody

    analysis = Analysis(DefinitionKey("tests.analysis", "stage-bound"), STAGE, lambda _s, _o, _e: 1)
    checks = Checkers()
    checks.register_analysis(analysis)
    other_stage = Stage(DefinitionKey("tests.analysis", "other-stage"), MachineBody)
    with pytest.raises(ContractError, match="cannot change implementation"):
        checks.register_analysis(replace(analysis, stage=other_stage))
    assert checks.analyze(analysis, Evaluation().snapshot(acceptor), Evaluation()) == 1


def test_deep_analysis_dependencies_and_diamonds_ignore_long_term_cache_size(
    acceptor: ExistentialAcceptor[str],
) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    checks = Checkers(cache_size=0)
    calls: list[int] = []

    def base(_s: Snapshot[object], _o: Attributes, _e: Evaluation) -> int:
        calls.append(1)
        return 1

    leaf = Analysis(DefinitionKey("tests.analysis", "leaf"), STAGE, base)

    def twice(s: Snapshot[object], options: Attributes, e: Evaluation) -> Generator[Request[object], object, int]:
        left = yield checks.analysis_request(leaf, s, e, options=options)
        right = yield checks.analysis_request(leaf, s, e, options=options)
        return cast(int, left) + cast(int, right)

    root = Analysis(DefinitionKey("tests.analysis", "diamond"), STAGE, twice)
    for i in range(1200):

        def next_level(
            s: Snapshot[object], o: Attributes, e: Evaluation, previous: Analysis[int] = root
        ) -> Generator[Request[object], object, int]:
            value = yield checks.analysis_request(previous, s, e, options=o)
            return cast(int, value) + 1

        root = Analysis(DefinitionKey("tests.analysis", f"level-{i}"), STAGE, next_level)
    evaluation = Evaluation()
    assert checks.analyze(root, snapshot, evaluation) == 1202
    assert checks.analyze(root, snapshot, evaluation) == 1202
    assert calls == [1]
    assert checks.analyze(root, snapshot, evaluation, options=(("mode", 1),)) == 1202
    assert calls == [1, 1]
    assert checks.analyze(root, snapshot, Evaluation()) == 1202
    assert calls == [1, 1, 1]


def test_cycles_and_failed_generators_close_without_publishing_partial_results(
    acceptor: ExistentialAcceptor[str],
) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    checks = Checkers()
    closed: list[str] = []

    def recurse(s: Snapshot[object], o: Attributes, e: Evaluation) -> Generator[Request[object], object, int]:
        try:
            yield checks.analysis_request(cycle, s, e, options=o)
        finally:
            closed.append("cycle")
        return 0

    cycle = Analysis(DefinitionKey("tests.analysis", "cycle"), STAGE, recurse)
    request = Evaluation()
    with pytest.raises(ContractError, match="Cyclic"):
        checks.analyze(cycle, snapshot, request)
    assert closed == ["cycle"]
    leaf = Analysis(DefinitionKey("tests.analysis", "leaf"), STAGE, lambda _s, _o, _e: 1)

    def fail(s: Snapshot[object], _o: Attributes, e: Evaluation) -> Generator[Request[object], object, int]:
        try:
            yield checks.analysis_request(leaf, s, e)
            e.consume(bytes=100_000)
            return 2
        finally:
            closed.append("fail")

    failed = Analysis(DefinitionKey("tests.analysis", "fail"), STAGE, fail)
    with request.allowance(ResourceBudget(max_bytes=4096)):
        with pytest.raises(ResourceLimit):
            checks.analyze(failed, snapshot, request)
    assert closed == ["cycle", "fail"]
    assert checks.analyze(failed, snapshot, request) == 2
    assert closed == ["cycle", "fail", "fail"]
    assert request.usage.bytes >= 100_000


def test_result_validation_and_cached_residents_use_each_requests_budget(acceptor: ExistentialAcceptor[str]) -> None:
    snapshot = Evaluation().snapshot(acceptor)
    checks = Checkers()
    payload = tuple(range(100_000))
    calls: list[int] = []

    def compute(_s: Snapshot[object], _o: Attributes, _e: Evaluation) -> tuple[int, ...]:
        calls.append(1)
        return payload  # The common result inspection still has real work to perform.

    analysis = Analysis(DefinitionKey("tests.analysis", "large"), STAGE, compute)
    limited = Evaluation(ResourceBudget(max_operations=1000, max_bytes=4096))
    with pytest.raises(ResourceLimit):
        checks.analyze(analysis, snapshot, limited)
    assert calls == [1] and limited.usage.operations > 0 and limited.usage.bytes > 0
    request = Evaluation()
    assert checks.analyze(analysis, snapshot, request) is payload
    before = request.usage
    assert checks.analyze(analysis, snapshot, request) is payload
    assert request.usage.bytes - before.bytes < 1000
    assert request.usage.operations - before.operations < 100
    assert calls == [1, 1]
    with pytest.raises(ResourceLimit):
        checks.analyze(analysis, snapshot, Evaluation(ResourceBudget(max_bytes=4096)))
    assert calls == [1, 1]  # Reading a cached result does not bypass resident observation.
    for value in (1 << 1_000_000, "x" * 100_000):
        with pytest.raises(ResourceLimit):
            observe_immutable(value, Evaluation(ResourceBudget(max_bytes=4096)))
    shared = (payload,) * 10
    reused = Evaluation()
    observe_immutable(shared, reused)
    assert reused.usage.bytes < 2 * before.bytes
    bad = Analysis(DefinitionKey("tests.analysis", "mutable"), STAGE, lambda _s, _o, _e: [1])
    with pytest.raises(ContractError, match="Mutable"):
        checks.analyze(bad, snapshot, Evaluation())


@pytest.mark.parametrize("payload", (b"x" * 1_000_000, "x" * 100_000, 1 << 1_000_000), ids=("bytes", "text", "integer"))
def test_refutations_observe_results_before_publication_and_on_cache_reuse(
    acceptor: ExistentialAcceptor[str], payload: object
) -> None:
    calls: list[int] = []
    claim = Property(DefinitionKey("tests.analysis", "large-refutation"), bool)

    def inspect(_source: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.REFUTED, "Large counterexample", payload)

    checks = Checkers()
    checks.register(Checker(DefinitionKey("tests.analysis", "refuter"), claim, STAGE, inspect), trusted=True)
    request = Evaluation()
    with request.allowance(ResourceBudget(max_bytes=4096)):
        failed = checks.evaluate(acceptor, claim, request)
    assert isinstance(failed, Unknown) and failed.diagnostic is not None
    assert failed.diagnostic.code == "ResourceLimit" and calls == [1]
    assert request.usage.operations > 0 and request.usage.bytes > 0
    result = checks.evaluate(acceptor, claim, request)
    assert isinstance(result, Refuted) and result.counterexample is payload
    result.verify(request.snapshot(acceptor), claim)
    assert calls == [1, 1]  # The incomplete first result never entered either cache.
    before = request.usage
    assert checks.evaluate(acceptor, claim, request) is result
    assert request.usage.bytes - before.bytes < 1000

    cached = checks.evaluate(acceptor, claim, Evaluation(ResourceBudget(max_bytes=4096)))
    assert isinstance(cached, Unknown) and calls == [1, 1]
    fresh = Evaluation()
    assert checks.evaluate(acceptor, claim, fresh) is result
    assert fresh.usage.bytes > 100_000 and calls == [1, 1]


def test_refutations_share_resident_payloads_and_reject_mutable_values(acceptor: ExistentialAcceptor[str]) -> None:
    claim = Property(DefinitionKey("tests.analysis", "shared-refutation"), bool)
    payload = b"x" * 100_000
    shared = (payload,) * 16
    checks = Checkers()
    checks.register(
        Checker(
            DefinitionKey("tests.analysis", "shared-refuter"),
            claim,
            STAGE,
            lambda _s, _e: Assessment(Verdict.REFUTED, counterexample=shared),
        ),
        trusted=True,
    )
    request = Evaluation(ResourceBudget(max_bytes=110_000))
    assert isinstance(checks.evaluate(acceptor, claim, request), Refuted)
    assert 100_000 < request.usage.bytes < 110_000
    mutable = Checkers()
    mutable.register(
        Checker(
            DefinitionKey("tests.analysis", "mutable-refuter"),
            claim,
            STAGE,
            lambda _s, _e: Assessment(Verdict.REFUTED, counterexample=[1]),
        ),
        trusted=True,
    )
    with pytest.raises(ContractError, match="Mutable"):
        mutable.evaluate(acceptor, claim, Evaluation())
