"""Complete request-local cleanup without replacing an in-flight failure."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from naughtynodes.foundation.diagnostics import Diagnostic, DiagnosticError

if TYPE_CHECKING:
    from naughtynodes.foundation.evaluation import Evaluation


class Closable(Protocol):
    def close(self) -> None: ...


@contextmanager
def closing[T: Closable](owner: T, evaluation: Evaluation) -> Generator[T]:
    """Own a request-local resource until success or failure, preserving the primary error."""
    try:
        yield owner
    except BaseException as error:
        close_all((owner,), evaluation, failure=error)
        raise
    else:
        close_all((owner,), evaluation)


def _describe(error: BaseException) -> str:
    notes: list[str] = getattr(error, "__notes__", [])
    return "; ".join((f"{type(error).__name__}: {error}", *notes))


def close_all(
    owners: Iterable[Closable | None], evaluation: Evaluation, *, failure: BaseException | None = None
) -> None:
    """Closing is unconditional, even with an exhausted budget. Each owner must close at most once.

    All owners are attempted. During failure unwinding, cleanup errors supplement the original
    exception; explicit close raises its first error only after finishing the remaining owners.
    """
    errors: list[BaseException] = []
    seen: set[int] = set()
    for owner in owners:
        if owner is None or id(owner) in seen:
            continue
        seen.add(id(owner))
        try:
            owner.close()
        except BaseException as error:
            errors.append(error)
            evaluation.record(
                Diagnostic(
                    "cleanup-failure",
                    str(error),
                    (("owner", type(owner).__name__), ("exception", type(error).__name__)),
                )
            )
    if not errors:
        return
    primary = errors[0] if failure is None else failure
    supplementary = errors[1:] if failure is None else errors
    for error in supplementary:
        primary.add_note(f"Cleanup failed: {_describe(error)}")
    if isinstance(primary, DiagnosticError):
        details = dict(primary.diagnostic.details)
        messages = "; ".join(_describe(error) for error in errors)
        details["cleanup_failures"] = "; ".join(filter(None, (details.get("cleanup_failures"), messages)))
        primary.diagnostic = replace(primary.diagnostic, details=tuple(details.items()), cleanup_failed=True)
        evaluation.record(primary.diagnostic)
    if failure is None:
        raise primary
