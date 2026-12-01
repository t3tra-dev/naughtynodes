"""Rewrite observation and configuration contracts, independent of IR stages."""

from __future__ import annotations

from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation
from naughtynodes.transition import MachineSchema

RANKED_REWRITE = DefinitionKey("naughtynodes.observation", "global-ranked-rewrite")


def ranked_schema(domain: Type[object]) -> MachineSchema:
    word = word_type(domain)
    return MachineSchema(
        word,
        domain,
        word,
        DefinitionKey("naughtynodes", "global-rank-then-leftmost"),
        DefinitionKey("naughtynodes", "irreducible-token-word"),
        observation=Observation(RANKED_REWRITE, domain, word),
    )
