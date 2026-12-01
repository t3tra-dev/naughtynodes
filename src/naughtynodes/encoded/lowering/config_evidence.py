"""Lifetime-bound adapter provenance; loading artifacts grants no lowering provenance."""

from typing import cast

from naughtynodes.encoded.registers import STORAGE as REGISTER_STORAGE
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.value_output import STORAGE as VALUE_STORAGE
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.evaluation import Ref
from naughtynodes.foundation.ir import SnapshotOrigins
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.machine.config_analysis import install as install_analysis
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Premise,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.words import WORD_FUNCTION

KEY = DefinitionKey("naughtynodes.encoded", "config-finite-reachable")
_origins = SnapshotOrigins()


def record(before: Snapshot[MachineBody], after: Snapshot[EncodedBody]) -> None:
    assert after.body.storage.contract is REGISTER_STORAGE or after.body.storage.contract is VALUE_STORAGE
    _origins.record(after, (before,))


def _correspondence(sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    return (
        len(sources) == 1
        and _origins.matches(sources, target)
        and isinstance(sources[0].body, MachineBody)
        and isinstance(target.body, EncodedBody)
        and any(target.body.storage.contract is c for c in (REGISTER_STORAGE, VALUE_STORAGE))
        and sources[0].body.schema == target.body.schema
    )


def install(registry: Checkers | None = None) -> None:
    registry = default_checkers() if registry is None else registry
    install_analysis(registry)
    if registry.contains(KEY):
        return
    registry.register_derivation(
        Derivation(
            KEY,
            FINITE_REACHABLE,
            STAGE,
            (Premise(SOURCE_STAGE, (FINITE_REACHABLE,), mapping=SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION)),),
            _correspondence,
        ),
        trusted=True,
    )

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment | Derive:
        origins = _origins.sources(snapshot)
        if not origins or not isinstance(snapshot.body, EncodedBody):
            return Assessment(Verdict.UNKNOWN, "No retained field-program lowering correspondence.")
        before = cast(Snapshot[MachineBody], origins[0])
        source = MachineIR(Ref.ready(before.context, before.stage, before, lambda _: None), before.body.schema)
        # Preserve the actual target snapshot identity for the correspondence check.
        target = EncodedIR(
            Ref.ready(snapshot.context, snapshot.stage, cast(Snapshot[EncodedBody], snapshot), lambda _: None),
            snapshot.body.schema,
            snapshot.body.layout,
        )
        return Derive(KEY, (source,), target)

    registry.register(
        Checker(
            KEY,
            FINITE_REACHABLE,
            STAGE,
            inspect,
            priority=20,
            supports=lambda s: (
                isinstance(s.body, EncodedBody)
                and any(s.body.storage.contract is c for c in (REGISTER_STORAGE, VALUE_STORAGE))
            ),
        ),
        trusted=True,
    )
