"""ECMAScript target expressions, independent of every source IR stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, IRHandle, Ref
from naughtynodes.foundation.ir import Region, Snapshot, Stage, Transaction, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation

type MatchMode = Literal["fullmatch", "search"]


class Fragment:
    """A capture-free ECMAScript pattern fragment, not an algebraic language value."""


def fragment_type(context: Context) -> Type[Fragment]:
    return context.intern_type(DefinitionKey("naughtynodes.regexp", "fragment"), Fragment)


@dataclass(frozen=True, slots=True)
class RegexBody:
    region: Region
    root: Value[Fragment]
    mode: MatchMode
    observation: Observation | None = None

    def __post_init__(self) -> None:
        if self.region.stage != STAGE or self.root.owner is not self.region.owner:
            raise ContractError("RegExp target requires a root in its own target region.")
        if self.root.type != fragment_type(self.region.context) or self.mode not in ("fullmatch", "search"):
            raise ContractError("Invalid RegExp target type or matching mode.")


def _publish(context: Context, body: RegexBody, _evaluation: Evaluation) -> None:
    if body.region.context is not context or (
        body.observation is not None and body.observation.input.context is not context
    ):
        raise ContractError("RegExp body belongs to another context.")


STAGE = Stage(DefinitionKey("naughtynodes.regexp", "ecmascript"), RegexBody, validate=_publish)


def validate_snapshot(snapshot: Snapshot[object], context: Context, mode: MatchMode) -> None:
    if snapshot.context is not context or snapshot.stage != STAGE or not isinstance(snapshot.body, RegexBody):
        raise ContractError("Expected a RegExp target snapshot in the declared context.")
    if snapshot.body.mode != mode:
        raise ContractError("RegExp legalization changed the matching mode.")


@dataclass(frozen=True, slots=True)
class RegexIR(IRHandle[RegexBody]):
    mode: MatchMode

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE or self.mode not in ("fullmatch", "search"):
            raise ContractError("Invalid RegExp target reference.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[RegexBody]:
        snapshot = super(RegexIR, self).inspect_snapshot(evaluation)
        validate_snapshot(snapshot, self.context, self.mode)
        return snapshot

    @classmethod
    def from_region(
        cls, region: Region, root: Value[Fragment], mode: MatchMode, *, observation: Observation | None = None
    ) -> RegexIR:
        body = RegexBody(region, root, mode, observation)
        snapshot = Transaction[RegexBody](region.context, STAGE, lambda _: None).commit(body)
        return cls(
            Ref.ready(region.context, STAGE, snapshot, lambda value: validate_snapshot(value, region.context, mode)),
            mode,
        )
