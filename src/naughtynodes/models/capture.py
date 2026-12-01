"""Deterministic full matching with named, optional capture ranges."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.capture import CaptureBuilder, CaptureIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.models.query import InputRuntime, WordQuery, encode, identity, value_query
from naughtynodes.semantics.captures import CAPTURE_RESULT, CaptureMatch
from naughtynodes.standard import capturing


@dataclass(frozen=True, slots=True)
class CaptureMatcher[S: Hashable]:
    input_domain: FiniteSymbols[S]
    ir: CaptureIR
    runtime: InputRuntime[S, CaptureMatch | None] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, CaptureMatch | None] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.domain != self.input_domain.type:
            raise ContractError("Capture matcher and program domains differ.")
        runtime = self.runtime or capturing()
        object.__setattr__(
            self, "_query", value_query(self.ir, self.input_domain, runtime, CAPTURE_RESULT.definition, identity)
        )

    @staticmethod
    def builder[T: Hashable](
        *,
        input_domain: FiniteSymbols[T],
        groups: tuple[str, ...],
        runtime: InputRuntime[T, CaptureMatch | None] | None = None,
    ) -> CaptureBuilder[T, CaptureMatcher[T]]:
        return CaptureBuilder(input_domain, groups, lambda ir: CaptureMatcher(input_domain, ir, runtime=runtime))

    def match(
        self,
        word: Iterable[S],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> CaptureMatch | None:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)

    def reference_match(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> CaptureMatch | None:
        evaluation = Evaluation.request(budget, evaluation)
        body = evaluation.snapshot(self.ir).body
        return body.match(encode(word, self.input_domain, evaluation), evaluation)
