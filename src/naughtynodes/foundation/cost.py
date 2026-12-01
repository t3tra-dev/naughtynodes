"""Advisory cost estimates, separate from semantic applicability and resource enforcement."""

from dataclasses import dataclass, field

from naughtynodes.foundation.diagnostics import ContractError


@dataclass(frozen=True, slots=True)
class Workload:
    """Expected number of queries over the same immutable representation."""

    queries: int = 1

    def __post_init__(self) -> None:
        if type(self.queries) is not int or self.queries < 1:
            raise ContractError("Expected query count must be a positive integer.")


@dataclass(frozen=True, slots=True)
class CostEstimate:
    """Advisory estimates and upper bounds; only declared minima can rule a candidate out."""

    setup_operations: int | None = None
    query_operations: int | None = None
    additional_bytes: int | None = None
    minimum_bytes: int = field(default=0, kw_only=True)
    minimum_states: int = field(default=0, kw_only=True)
    state_upper_bound: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in (
                self.setup_operations,
                self.query_operations,
                self.additional_bytes,
                self.state_upper_bound,
                self.minimum_bytes,
                self.minimum_states,
            )
        ):
            raise ContractError("Cost estimates must be nonnegative integers or unknown.")

        if type(self.minimum_bytes) is not int or type(self.minimum_states) is not int:
            raise ContractError("Required cost minima must be explicit nonnegative integers.")

    def total(self, workload: Workload) -> int | None:
        if self.setup_operations is None or self.query_operations is None:
            return None
        return self.setup_operations + workload.queries * self.query_operations

    def rank(self, workload: Workload) -> tuple[bool, int, bool, int]:
        work = self.total(workload)
        return work is None, work or 0, self.additional_bytes is None, self.additional_bytes or 0
