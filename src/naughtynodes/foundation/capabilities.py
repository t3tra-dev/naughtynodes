"""An optional executable interface, distinct from a fact proved about a snapshot."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.foundation.registry import DefinitionKey

if TYPE_CHECKING:
    from naughtynodes.foundation.evaluation import Evaluation


def validate_capabilities(values: object) -> None:
    """Validate a fixed registration list without resolving any providers."""
    if type(values) is not tuple or any(
        not isinstance(value, Capability) for value in cast(tuple[object, ...], values)
    ):
        raise ContractError("Capabilities require an immutable tuple of capability declarations.")


# Resolvers consume a snapshot and produce an implementation. Explicit variance
# also keeps this contract stable through the mutually referring resolver bundle.
_B = TypeVar("_B", contravariant=True)
_T = TypeVar("_T", covariant=True)


@dataclass(frozen=True, slots=True)
class Capability(Generic[_B, _T]):  # noqa: UP046 -- PEP 695 cannot declare variance explicitly.
    definition: DefinitionKey
    resolve: Callable[[Snapshot[_B]], _T | None]

    @property
    def registrations(self) -> tuple[Capability[_B, _T], ...]:
        """Ordered leaf registrations; interface names do not identify implementations."""
        resolver = self.resolve
        return cast(_Resolvers[_B, _T], resolver).entries if isinstance(resolver, _Resolvers) else (self,)

    def combine[A, R](self: Capability[A, R], *others: Capability[A, R]) -> Capability[A, R]:
        """Ordered alternatives, with shared registrations retained once and no nested dispatch.

        The first capability names the resulting interface. Registration identity,
        rather than definition names or callback equality, determines sharing.
        """
        entries: list[Capability[A, R]] = []
        seen: set[int] = set()
        for capability in (self, *others):
            for entry in capability.registrations:
                if id(entry) not in seen:
                    entries.append(entry)
                    seen.add(id(entry))
        if len(entries) == 1:
            return entries[0]
        return Capability(self.definition, _Resolvers(tuple(entries)))

    def require(self, snapshot: Snapshot[_B]) -> _T:
        result = self.resolve(snapshot)
        if result is None:
            message = f"Unavailable capability: {self.definition}."
            raise MissingImplementation(
                message,
                diagnostic=Diagnostic("missing-capability", message, (("capability", str(self.definition)),)),
            )
        return result

    def prepare[R](
        self,
        snapshot: Snapshot[_B],
        evaluation: Evaluation,
        check: Callable[[_T, Evaluation], R],
    ) -> R:
        """Select an ordered registration whose prepared capabilities satisfy the consumer.

        The callback checks applicability and retains any prepared state; it does
        not run the requested algorithm. Only missing implementations and unmet
        prerequisites permit another registration. Every trial shares the request.
        """
        reasons: list[str] = []
        unproven = False
        for index, registration in enumerate(self.registrations):
            evaluation.consume(operations=1)
            context = {"capability": str(registration.definition), "registration": str(index)}
            try:
                provider = registration.resolve(snapshot)
                if provider is None:
                    continue
                result = check(provider, evaluation)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                evaluation.consume(bytes=8)
                reasons.append(str(error))
                unproven |= isinstance(error, PreconditionError)
                evaluation.record(Diagnostic("excluded-capability", str(error), tuple(context.items())))
                continue
            evaluation.record(Diagnostic("selected-capability", str(registration.definition), tuple(context.items())))
            return result
        message = "; ".join(reasons) or f"Unavailable capability: {self.definition}."
        failure = PreconditionError if unproven else MissingImplementation
        raise failure(
            message, diagnostic=Diagnostic("unavailable-capability", message, (("capability", str(self.definition)),))
        )


@dataclass(frozen=True, slots=True)
class _Resolvers[B, T]:
    entries: tuple[Capability[B, T], ...]

    def __call__(self, snapshot: Snapshot[B]) -> T | None:
        failure: MissingImplementation | PreconditionError | None = None
        for capability in self.entries:
            try:
                result = capability.resolve(snapshot)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                # Keep the original diagnostic if no registration succeeds. An
                # unmet prerequisite is more specific than implementation absence.
                if failure is None or isinstance(error, PreconditionError):
                    failure = error
                continue
            if result is not None:
                return result
        if failure is not None:
            raise failure
        return None


class Providers:
    """Host bindings for a declared interface at one IR stage; each lookup freezes its alternatives."""

    def __init__(self) -> None:
        self._entries: dict[
            tuple[Stage, DefinitionKey], tuple[Capability[object, object], Capability[object, object]]
        ] = {}

    def register[B, T](self, stage: Stage, interface: Capability[B, T], provider: Capability[B, T]) -> None:
        key = stage, interface.definition
        previous = self._entries.get(key)
        if previous is not None:
            if previous[0] is not interface:
                raise ContractError("A provider binding must use the same capability declaration.")
            provider = cast(Capability[B, T], previous[1]).combine(provider)
        self._entries[key] = cast(Capability[object, object], interface), cast(Capability[object, object], provider)

    def extend[B, T](self, stage: Stage, interface: Capability[B, T]) -> Capability[B, T]:
        entry = self._entries.get((stage, interface.definition))
        if entry is None:
            return interface
        if entry[0] is not interface:
            raise ContractError("A provider binding must use the same capability declaration.")
        return interface.combine(cast(Capability[B, T], entry[1]))
