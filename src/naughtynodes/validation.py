"""Reusable extension conformance exercises. Samples validate implementations, never issue evidence."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from naughtynodes.foundation.diagnostics import ContractError, DiagnosticError, Undefined
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget, ResourceUsage
from naughtynodes.foundation.ir import Attribute
from naughtynodes.foundation.semantics import (
    ObservationMismatch,
    ResultContract,
    SampleComparison,
    SemanticBinding,
    compare_observations,
    observe_failure,
)
from naughtynodes.foundation.storage import OwnedStorage, StorageContract


def compare_execution(
    binding: SemanticBinding,
    inputs: Iterable[Attribute],
    reference: Callable[[object, Evaluation], object],
    candidate: Callable[[object, Evaluation], object],
    *,
    source_result: ResultContract,
    target_result: ResultContract | None = None,
    limit: int = 256,
    evaluation: Evaluation | None = None,
) -> SampleComparison:
    """All sample work shares one request, including both sides and a failing comparison."""
    request = Evaluation() if evaluation is None else evaluation
    return compare_observations(
        binding,
        inputs,
        lambda word: reference(word, request),
        lambda word: candidate(word, request),
        source_result=source_result,
        target_result=target_result,
        limit=limit,
        evaluation=request,
    )


@dataclass(frozen=True, slots=True)
class FailureObservation:
    usage: ResourceUsage
    code: str


def check_failure(
    operation: Callable[[Evaluation], object],
    *,
    expected: type[DiagnosticError],
    budget: ResourceBudget | None = None,
    minimum: ResourceUsage = ResourceUsage(),
) -> FailureObservation:
    """Exercise one specified failure boundary with explicit lower bounds on completed work."""
    evaluation = Evaluation(budget)
    try:
        operation(evaluation)
    except DiagnosticError as error:
        if not isinstance(error, expected):
            raise ContractError(f"Unexpected failure kind: {type(error).__name__}.") from error
        usage = evaluation.usage
        for field in ("operations", "states", "transitions", "bytes"):
            consumed = getattr(usage, field)
            if consumed < getattr(minimum, field):
                raise ContractError(f"Failure lost completed {field} accounting.") from error
            maximum: int | None = getattr(evaluation.budget, f"max_{field}")
            if maximum is not None and consumed > maximum:
                raise ContractError(f"Failure exceeded its reported {field} budget.") from error
        return FailureObservation(usage, error.diagnostic.code)
    raise ContractError("The conformance case expected a diagnostic failure.")


def compare_failures(
    binding: SemanticBinding,
    inputs: Iterable[Attribute],
    reference: Callable[[object, Evaluation], object],
    candidate: Callable[[object, Evaluation], object],
    *,
    limit: int = 256,
    evaluation: Evaluation | None = None,
) -> SampleComparison:
    """Compare semantic/contract failures under an input mapping. Resource exhaustion interrupts the exercise."""
    request = Evaluation() if evaluation is None else evaluation
    if limit < 0:
        raise ContractError("A sample limit must be nonnegative.")

    def outcome(
        run: Callable[[object, Evaluation], object], word: object, trace: Attribute, *, mapped: bool
    ) -> tuple[tuple[str, str] | None, object, object]:
        try:
            result = run(word, request)
        except (ContractError, Undefined) as error:
            if error.diagnostic.cleanup_failed:
                raise
            if mapped:
                observe_failure(error, (binding,), (trace,), request)
            details = dict(error.diagnostic.details)
            code = error.diagnostic.code
            kind = "undefined" if isinstance(error, Undefined) else "contract"
            # A classification alone does not establish the same semantic cause.
            condition = (
                None if code in ("ContractError", "Undefined", "native-contract", "config-contract") else (kind, code)
            )
            return (condition, details.get("position"), details.get("field_name"))
        return (None, result, None)

    checked = 0
    for word in inputs:
        if checked == limit:
            break
        request.consume(operations=1)
        prepared = binding.prepare_input(word, request)
        expected = outcome(reference, word, None, mapped=False)
        actual = outcome(candidate, prepared.value, prepared.provenance, mapped=True)
        checked += 1
        if expected != actual or expected[0] is None or expected[1] is None or actual[1] is None:
            return SampleComparison(checked, ObservationMismatch(word, expected, actual))
    return SampleComparison(checked, None)


def check_storage[B, P](
    contract: StorageContract[B, P],
    binding: B,
    payload: P,
    *,
    invalid_bindings: Iterable[B] = (),
    trusted_native: bool = False,
) -> OwnedStorage[B, P]:
    """Check publication, rejected bindings and request-local deduplication of resident resources."""
    owner = contract.publish(binding, payload, trusted_native=trusted_native)
    for invalid in invalid_bindings:
        try:
            contract.publish(invalid, payload, trusted_native=trusted_native)
        except ContractError:
            continue
        raise ContractError("Storage accepted an invalid construction binding.")
    evaluation = Evaluation()
    owner.observe(evaluation)
    before = evaluation.usage
    owner.observe(evaluation)
    if evaluation.usage != before:
        raise ContractError("Repeated storage observation charged resources twice.")
    return owner
