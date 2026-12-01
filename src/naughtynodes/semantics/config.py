"""Typed configuration values and successor selection, independent of observations."""

from __future__ import annotations

from dataclasses import dataclass

from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.transition import Selection


@dataclass(frozen=True, slots=True)
class RegisterConfig:
    """Represented fields; semantic search identity belongs to the owning config program."""

    location: int
    values: tuple[object, ...]


def config_type(domain: Type[object], count: int, fields: tuple[Type[object], ...] = ()) -> Type[RegisterConfig]:
    if type(count) is not int or count < 0:
        raise ContractError("A config field count must be a nonnegative integer.")
    context = domain.context
    integer = context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
    if fields and (len(fields) != count or any(t.context is not context for t in fields)):
        raise ContractError("Invalid typed register field schema.")
    return context.intern_type(
        DefinitionKey("naughtynodes", "register-config"), RegisterConfig, parameters=fields or (integer,) * count
    )


def selection_key(selection: Selection) -> DefinitionKey:
    return DefinitionKey("naughtynodes", f"register-choice.{selection.name.lower()}")
