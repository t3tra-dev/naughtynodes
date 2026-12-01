"""Semantic contexts and interned native type identities."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from functools import cache
from json import dumps
from typing import cast, final

from naughtynodes._native import Context as NativeContext
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError
from naughtynodes.foundation.registry import DefinitionKey


class Context:
    def __init__(self) -> None:
        self._native = NativeContext()
        self._python_types: dict[int, type[object]] = {}
        self._domain_values: dict[int, tuple[Hashable, ...]] = {}
        self._domain_indices: dict[int, dict[tuple[type[object], Hashable], int]] = {}
        self._types: dict[int, Type[object]] = {}

    @property
    def native(self) -> NativeContext:
        return self._native

    @property
    def identity(self) -> int:
        return self._native.identity

    def intern_type[T](
        self, key: DefinitionKey, python_type: type[T], *, parameters: tuple[Type[object], ...] = ()
    ) -> Type[T]:
        if type(parameters) is not tuple or any(not isinstance(cast(object, p), Type) for p in parameters):
            raise ContractError("Type parameters must be an immutable tuple of semantic types.")
        if any(parameter.context is not self for parameter in parameters):
            raise ContextMismatch("Type parameters belong to another context.")
        # Display names may contain '.' or '@'; preserve the key's structural identity.
        definition = dumps((key.namespace, key.name), separators=(",", ":"))
        identity = self.native.intern_type(definition, [parameter.identity for parameter in parameters])
        previous = self._python_types.get(identity)
        if previous is not None and previous is not python_type:
            raise ContractError("The same semantic type was registered with different Python types.")
        self._python_types[identity] = python_type
        result = _type(self, identity, key, python_type, parameters)
        self._types[identity] = result
        return result

    def domain_type[T: Hashable](
        self, size: int, python_type: type[T] | None, *, values: tuple[T, ...] | None = None
    ) -> Type[T]:
        from naughtynodes.foundation.storage import require_immutable

        if size < 0:
            raise ContractError("A finite domain cannot have negative size.")
        indices: dict[tuple[type[object], Hashable], int] = {}
        if values is not None:
            if type(values) is not tuple or len(values) != size:
                raise ContractError("Domain values must be an immutable tuple matching the declared cardinality.")
            require_immutable(values)
            try:
                indices = {(type(value), value): index for index, value in enumerate(values)}
            except TypeError as error:
                raise ContractError("Finite domain values must be hashable.") from error
            if len(indices) != len(values):
                raise ContractError("A finite symbol domain cannot contain duplicates of the same type and value.")
        identity = self.native.new_domain(size)
        if values is not None:
            self._domain_values[identity] = values
            self._domain_indices[identity] = indices
        result = _type(self, identity, DefinitionKey("naughtynodes", "finite-symbol"), python_type)
        self._types[identity] = result
        return result

    def lookup_type(self, identity: int) -> Type[object]:
        """Recover the semantic declaration belonging to a native storage identifier."""
        if identity not in self._types:
            raise ContractError("No type declaration belongs to this context identifier.")
        return self._types[identity]

    def domain_values[T](self, type_: Type[T]) -> tuple[T, ...] | None:
        if type_.context is not self:
            raise ContextMismatch("Type belongs to another context.")
        # Values are installed once, by the same typed domain declaration that issued this Type.
        return cast(tuple[T, ...] | None, self._domain_values.get(type_.identity))

    def domain_size(self, type_: Type[object]) -> int | None:
        if type_.context is not self:
            raise ContextMismatch("Type belongs to another context.")
        return self.native.domain_size(type_.identity)

    def domain_index(self, type_: Type[object], value: object) -> int | None:
        """Finite semantic membership uses exact value types and their hash/equality contract.

        The type tag prevents Python's cross-type equality (notably True == 1)
        from identifying different symbols. All semantic value adapters use this
        same index; scalar representation indices have their own validation.
        """
        if type_.context is not self:
            raise ContextMismatch("Type belongs to another context.")
        indices = self._domain_indices.get(type_.identity)
        if indices is None or not isinstance(value, Hashable):
            return None
        try:
            return indices.get((type(value), value))
        except TypeError:
            return None


@final
@dataclass(frozen=True, slots=True, init=False, eq=False)
class Type[T]:
    context: Context
    identity: int
    definition: DefinitionKey
    python_type: type[T] | None
    parameters: tuple[Type[object], ...] = field(repr=False)

    def __init__(self) -> None:
        raise ContractError("Types are interned or declared through a Context.")

    def __init_subclass__(cls) -> None:
        raise ContractError("Type is an issued value; declare semantic types through a Context instead.")

    def __hash__(self) -> int:
        return hash((self.context, self.identity))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Type) and self.context is other.context and self.identity == other.identity


def _type[T](
    context: Context,
    identity: int,
    definition: DefinitionKey,
    python_type: type[T] | None,
    parameters: tuple[Type[object], ...] = (),
) -> Type[T]:
    result = cast(Type[T], object.__new__(Type))
    object.__setattr__(result, "context", context)
    object.__setattr__(result, "identity", identity)
    object.__setattr__(result, "definition", definition)
    object.__setattr__(result, "python_type", python_type)
    object.__setattr__(result, "parameters", parameters)
    return result


@cache
def default_context() -> Context:
    """The high-level API shares a context unless one is supplied explicitly."""
    return Context()
