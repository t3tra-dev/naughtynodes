"""Finite-control predicates and target assignment; not a universal config update language."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

from naughtynodes.algebra.predicates import Predicate
from naughtynodes.foundation import Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.semantics.words import Emission


def validate_input(
    domain: Type[object],
    word: tuple[int, ...],
    evaluation: Evaluation,
    *,
    offset: int = 0,
) -> None:
    """Validate a complete finite-domain query before any path can reject early."""
    size = domain.context.domain_size(domain)
    if size is None or type(word) is not tuple:
        raise ContractError("Finite input requires a declared finite domain and an immutable index word.")
    for position, label in enumerate(word, offset):
        evaluation.consume(operations=1 + ((label.bit_length() + 31) // 32 if type(label) is int else 0))
        if type(label) is not int or not 0 <= label < size:
            diagnostic = Diagnostic(
                "input-domain", "Input is outside the finite event domain.", (("position", str(position)),)
            )
            evaluation.record(diagnostic)
            raise ContractError(diagnostic.message, diagnostic=diagnostic)


@dataclass(frozen=True, slots=True)
class Guard[S]:
    predicate: Predicate[S]


@dataclass(frozen=True, slots=True)
class Effect[C]:
    """The finite-control atom assigns the next configuration."""

    target: C


@dataclass(frozen=True, slots=True)
class Rule[C, I, O: Hashable]:
    source: C
    guard: Guard[I]
    effect: Effect[C]
    emission: Emission[O]
