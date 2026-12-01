"""Explicit word-observation preservation across Machine to Encoded adapters."""

from naughtynodes.encoded.repr import STAGE, EncodedBody
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import IRHandle, Ref
from naughtynodes.foundation.ir import SnapshotOrigins
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineBody
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Functional,
    Premise,
    Sequential,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.weights import WEIGHTED_WORDS
from naughtynodes.semantics.words import WORD_FUNCTION

_origins = SnapshotOrigins()


def record(before: Snapshot[MachineBody], after: Snapshot[EncodedBody]) -> None:
    if before.body.observation != after.body.observation:
        raise ContractError("Word evidence requires identical semantic input and result observations.")
    _origins.record(after, (before,))


def install(registry: Checkers | None = None) -> None:
    registry = default_checkers() if registry is None else registry
    for property_, meanings in ((Functional, (WEIGHTED_WORDS, WORD_FUNCTION)), (Sequential, (WORD_FUNCTION,))):
        definition = DefinitionKey("naughtynodes.encoded", f"{property_.definition.name}-from-machine")
        if registry.contains(definition):
            continue
        registry.register_derivation(
            Derivation(
                definition,
                property_,
                STAGE,
                (Premise(SOURCE_STAGE, (property_,), mapping=SemanticMapping.preserve(*meanings)),),
                lambda before, after, _e: _origins.matches(before, after),
            ),
            trusted=True,
        )

        def inspect(
            snapshot: Snapshot[object], evaluation: Evaluation, *, definition: DefinitionKey = definition
        ) -> Assessment | Derive:
            origins = _origins.sources(snapshot)
            if not origins:
                return Assessment(Verdict.UNKNOWN, "No retained word-observation lowering correspondence.")
            before = origins[0]
            source = IRHandle(Ref.ready(before.context, before.stage, before, lambda _: None))
            target = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, (source,), target)

        registry.register(
            Checker(
                definition,
                property_,
                STAGE,
                inspect,
                supports=lambda s, meanings=meanings: (
                    isinstance(s.body, EncodedBody)
                    and s.body.observation is not None
                    and s.body.observation.meaning in meanings
                    and bool(_origins.sources(s))
                ),
                priority=20,
            ),
            trusted=True,
        )
