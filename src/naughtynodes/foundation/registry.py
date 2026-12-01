"""Nominal definition identities and append-only, typed registration tables."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from inspect import Parameter, isfunction, ismethod, signature, unwrap
from json import dumps
from typing import Any, cast, get_type_hints

from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation


def _callable_annotations(function: Callable[..., object], arity: int) -> tuple[tuple[object, ...], object]:
    try:
        declared = signature(function)
        declared.bind(*(None for _ in range(arity)))
        parameters = tuple(
            parameter
            for parameter in declared.parameters.values()
            if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        )
        if len(parameters) < arity or any(
            parameter.kind is Parameter.VAR_POSITIONAL for parameter in declared.parameters.values()
        ):
            raise TypeError("Dispatch arguments must be named positional parameters.")
        annotated = function
        while isinstance(annotated, partial):
            annotated = cast(Callable[..., object], annotated.func)
        if not (isfunction(annotated) or ismethod(annotated)):
            annotated = annotated.__call__
        hints: dict[str, object] = get_type_hints(unwrap(annotated))
    except (NameError, TypeError, ValueError, AttributeError) as error:
        raise ContractError(f"Cannot resolve callable signature: {error}") from error
    return tuple(hints.get(parameter.name) for parameter in parameters[:arity]), hints.get("return")


def _dispatch_types(annotations: tuple[object, ...]) -> tuple[type[object], ...]:
    types: list[type[object]] = []
    for annotation in annotations:
        if annotation is Any or not isinstance(annotation, type):
            raise ContractError(
                "Dispatch annotations must name concrete runtime classes; "
                "use an annotated function or a partial of one."
            )
        types.append(annotation)
    return tuple(types)


def callable_parameters(function: Callable[..., object], *, arity: int) -> tuple[type[object], ...]:
    """Infer dispatch inputs once; the result may be a parameterized protocol."""
    parameters, _ = _callable_annotations(function, arity)
    return _dispatch_types(parameters)


def callable_types(function: Callable[..., object], *, arity: int) -> tuple[tuple[type[object], ...], type[object]]:
    """Infer concrete dispatch inputs/output; remaining required options must already be bound."""
    parameters, result = _callable_annotations(function, arity)
    types = _dispatch_types((*parameters, result))
    return types[:-1], types[-1]


@dataclass(frozen=True, slots=True)
class DefinitionKey:
    namespace: str
    name: str

    def __post_init__(self) -> None:
        if not all(type(part) is str and part for part in (self.namespace, self.name)):
            raise ContractError("A definition needs a nonempty namespace and name.")

    def __str__(self) -> str:
        return f"{self.namespace}.{self.name}"

    def derive(self, *components: DefinitionKey | None) -> DefinitionKey:
        """Identify an ordered composition without using ambiguous display names."""
        return DefinitionKey(
            self.namespace,
            dumps((self.name, [None if key is None else (key.namespace, key.name) for key in components])),
        )


class Registry[T]:
    """Definitions cannot be replaced underneath existing plans."""

    def __init__(self) -> None:
        self._entries: dict[DefinitionKey, T] = {}

    def register(self, key: DefinitionKey, value: T) -> None:
        if key in self._entries:
            raise ContractError(f"Definition already registered: {key}")
        self._entries[key] = value

    def get(self, key: DefinitionKey) -> T | None:
        return self._entries.get(key)

    def require(self, key: DefinitionKey) -> T:
        value = self.get(key)
        if value is None:
            raise MissingImplementation(f"No implementation registered for {key}.")
        return value


@dataclass(frozen=True, slots=True)
class PureFunction[**P, R]:
    """Pinned executable definition, not storage data.

    The registering host promises deterministic behavior without mutable captured
    semantics. This declaration fixes the callable's lifetime; it is not a proof
    of purity, just as an OpSchema's construction constraint is not one.
    """

    function: Callable[P, R]

    def __post_init__(self) -> None:
        # Re-pinning a declaration is transparent. Adapters, including subclasses
        # that override __call__, retain their own execution semantics.
        if type(self.function) is PureFunction:
            implementation = cast(PureFunction[P, R], self.function)
            object.__setattr__(self, "function", implementation.function)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.function(*args, **kwargs)
