"""Shared support, legalization, and emission contracts; concrete target IRs belong to their backends."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol, cast

from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, LegalizationContract, Subject
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey, callable_types
from naughtynodes.properties import Property

__all__ = ["Backend", "LegalizationObligation", "Support", "SupportReport"]


class Support(Enum):
    SUPPORTED = auto()
    REQUIRES_PROPERTIES = auto()
    NEEDS_LOWERING = auto()
    UNSUPPORTED = auto()
    UNKNOWN = auto()


@dataclass(frozen=True, slots=True)
class LegalizationObligation:
    """Verify a condition on the actual source and destination snapshots of legalization."""

    definition: DefinitionKey
    verify: Callable[[Snapshot[object], Snapshot[object], Evaluation], None]

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.definition), DefinitionKey) or not callable(self.verify):
            raise ContractError("A legalization obligation needs a definition and an executable verifier.")


@dataclass(frozen=True, slots=True)
class SupportReport:
    status: Support
    reason: str = ""
    requires: tuple[Property[object], ...] = ()
    capabilities: tuple[Capability[object, object], ...] = ()

    target_requires: tuple[Property[object], ...] = ()
    target_capabilities: tuple[Capability[object, object], ...] = ()
    obligations: tuple[LegalizationObligation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.status), Support) or type(self.reason) is not str:
            raise ContractError("A support report requires a support status and a diagnostic reason string.")
        for name in ("requires", "capabilities", "target_requires", "target_capabilities", "obligations"):
            if type(getattr(self, name)) is not tuple:
                raise ContractError(f"Backend {name} require an immutable tuple.")
        if (
            any(not isinstance(cast(object, item), Property) for item in (*self.requires, *self.target_requires))
            or any(
                not isinstance(cast(object, item), Capability)
                for item in (*self.capabilities, *self.target_capabilities)
            )
            or any(not isinstance(cast(object, item), LegalizationObligation) for item in self.obligations)
        ):
            raise ContractError(
                "Backend conditions require property, capability and legalization obligation declarations."
            )
        if len({item.definition for item in self.obligations}) != len(self.obligations):
            raise ContractError("Legalization obligations must have distinct definitions.")
        if self.status is Support.REQUIRES_PROPERTIES and not (self.requires or self.capabilities or self.obligations):
            raise ContractError("A conditional support report must name its required properties.")
        if (self.requires or self.capabilities or self.obligations) and self.status not in (
            Support.REQUIRES_PROPERTIES,
            Support.NEEDS_LOWERING,
        ):
            raise ContractError("Property requirements need a conditional support report.")
        if (self.target_requires or self.target_capabilities) and self.status is not Support.NEEDS_LOWERING:
            raise ContractError("Target conditions require a planned legalization route.")


class Backend[S: Subject[object], T: Subject[object], A](Protocol):
    @property
    def legalization(self) -> LegalizationContract: ...

    def analyze_support(self, source: S, evaluation: Evaluation) -> SupportReport: ...

    def lower(self, source: S, evaluation: Evaluation) -> T: ...

    def emit(self, target: T, evaluation: Evaluation) -> A: ...


def backend_types[S: Subject[object], T: Subject[object], A](
    backend: Backend[S, T, A],
) -> tuple[type[S], type[T], type[A]]:
    """Resolve annotated endpoints and check that the backend methods connect."""
    lower, target = callable_types(backend.lower, arity=2)
    analyze, report = callable_types(backend.analyze_support, arity=2)
    emit, artifact = callable_types(backend.emit, arity=2)
    if (
        not issubclass(lower[0], analyze[0])
        or not issubclass(target, emit[0])
        or not issubclass(report, SupportReport)
        or any(not issubclass(Evaluation, parameters[1]) for parameters in (lower, analyze, emit))
    ):
        raise ContractError("Backend annotations must connect support analysis, lowering, and emission.")
    return cast(type[S], lower[0]), cast(type[T], target), cast(type[A], artifact)
