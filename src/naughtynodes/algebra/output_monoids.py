"""Typed free-monoid words with an explicit scalar interpretation."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import cast

from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, FiniteSymbols, ScalarEncoding, intrinsic_encoding
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.registry import DefinitionKey


class WordValue:
    """Semantic type marker for a word over a specific symbol domain."""


def word_type(domain: Type[object]) -> Type[WordValue]:
    return domain.context.intern_type(DefinitionKey("naughtynodes", "free-monoid"), WordValue, parameters=(domain,))


def symbols_of(word: Type[object]) -> Type[object]:
    if word.definition != DefinitionKey("naughtynodes", "free-monoid") or len(word.parameters) != 1:
        raise ContractError("Expected a free-monoid word type.")
    return word.parameters[0]


@dataclass(frozen=True, slots=True, init=False)
class Word[S: Hashable]:
    domain: Type[S]
    indices: tuple[int, ...]
    encoding: ScalarEncoding = field(repr=False)

    def __init__(self, domain: Type[S], indices: tuple[int, ...], *, encoding: ScalarEncoding | None = None) -> None:
        representation = intrinsic_encoding(domain) if encoding is None else encoding
        if representation is None or representation.domain != domain:
            raise ContractError("An output word needs its domain's scalar interpretation.")
        if type(indices) is not tuple:
            raise ContractError("Output words must be immutable.")
        if any(not representation.contains(i) for i in indices):
            raise ContractError("An output word must use values in its declared symbol domain.")
        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "encoding", representation)

    def __add__(self, other: Word[S]) -> Word[S]:
        if self.encoding != other.encoding:
            raise ContractError("Output monoids and their value representations must match.")
        return Word(self.domain, self.indices + other.indices, encoding=self.encoding)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self) -> Iterator[S]:
        if self.encoding.interpretation != CANONICAL_SCALAR:
            raise ContractError("This word requires its interpretation's symbol decoder.")
        values = self.domain.context.domain_values(self.domain)
        if values is None:
            if self.domain.definition.namespace == "naughtynodes.integer-events":
                yield from cast(tuple[S, ...], self.indices)
                return
            raise ContractError("This word's domain does not provide semantic symbol values.")
        for index in self.indices:
            yield values[index]

    @property
    def symbols(self) -> tuple[S, ...]:
        """Decoded values for presentation; equality and hashing retain domain identity."""
        return tuple(self)


@dataclass(frozen=True, slots=True)
class FreeMonoid[S: Hashable]:
    alphabet: FiniteSymbols[S]

    def word(self, symbols: Iterable[S]) -> Word[S]:
        return Word(self.alphabet.type, tuple(self.alphabet.index(symbol) for symbol in symbols))

    def empty(self) -> Word[S]:
        return Word(self.alphabet.type, ())
