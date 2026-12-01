"""Query interpretation and final emission share the caller's work and allocation budgets."""

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.targets.regexp import ECMAScriptRegex
from naughtynodes.targets.regexp.operations import RegexBuilder
from naughtynodes.validation import compare_execution


def test_expanded_target_text_is_bounded_by_bytes_and_retryable() -> None:
    builder = RegexBuilder(Context(), "fullmatch", Evaluation())
    root = builder.literal("a")
    for _ in range(16):
        root = builder.sequence(root, root)
    target = builder.finish(root)
    request = Evaluation(ResourceBudget(max_bytes=4096))
    with pytest.raises(ResourceLimit, match="bytes"):
        ECMAScriptRegex().emit(target, request)
    assert 0 < request.usage.bytes <= 4096 and request.usage.operations > 0
    request = Evaluation()
    pattern = ECMAScriptRegex().emit(target, request)
    assert len(pattern) == 917_515
    assert request.usage.bytes >= len(pattern) and request.usage.operations >= len(pattern)
    second = Evaluation()
    assert ECMAScriptRegex().emit(target, second) == pattern
    assert second.usage == request.usage  # Emitted strings are newly allocated, even for a cached IR.


@pytest.mark.parametrize("field", ("operations", "bytes"))
def test_reference_query_interpretation_is_interruptible_before_all_substrings(field: str) -> None:
    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        builder.set_initial(builder.state())
        source = builder.finish()
    target = ECMAScriptRegex(mode="search").lower(source.ir, Evaluation())
    assert target.reference.plan is not None and target.reference.plan.semantics is not None
    binding = target.reference.plan.semantics
    calls: list[Evaluation] = []

    def reference(_word: object, evaluation: Evaluation) -> bool:
        calls.append(evaluation)
        return False

    budget = ResourceBudget(max_operations=3000) if field == "operations" else ResourceBudget(max_bytes=5000)
    request = Evaluation(budget)
    with pytest.raises(ResourceLimit, match=field):
        compare_execution(
            binding, (("a",) * 1000,), reference, lambda _v, _e: False, source_result=BOOLEAN_RESULT, evaluation=request
        )
    assert 0 < len(calls) < 501_501 and all(call is request for call in calls)
    assert 0 < request.usage.operations <= 3000 if field == "operations" else 0 < request.usage.bytes <= 5000
    calls.clear()
    request = Evaluation()
    result = compare_execution(
        binding, (("a",) * 4,), reference, lambda _v, _e: False, source_result=BOOLEAN_RESULT, evaluation=request
    )
    assert result.mismatch is None and len(calls) == 15
    assert request.usage.operations >= len(calls) and request.usage.bytes > 4 * 4


def test_reference_query_failure_keeps_completed_interpretation_costs() -> None:
    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        builder.set_initial(builder.state())
        source = builder.finish()
    target = ECMAScriptRegex(mode="search").lower(source.ir, Evaluation())
    assert target.reference.plan is not None and target.reference.plan.semantics is not None
    request = Evaluation()
    calls = 0

    def reference(_word: object, evaluation: Evaluation) -> bool:
        nonlocal calls
        assert evaluation is request
        calls += 1
        if calls == 5:
            raise ContractError("reference failed")
        return False

    with pytest.raises(ContractError, match="reference failed"):
        compare_execution(
            target.reference.plan.semantics,
            (("a",) * 4,),
            reference,
            lambda _v, _e: False,
            source_result=BOOLEAN_RESULT,
            evaluation=request,
        )
    assert calls == 5 and request.usage.bytes >= 16 + 8 * (1 + 2 + 3 + 4)
