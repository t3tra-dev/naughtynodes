"""Global ranked adjacent merges over a shared vocabulary of input and produced tokens."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.models.query import InputRuntime, WordQuery, decode, encode, value_query
from naughtynodes.ranked import RankedBody, RankedIR, RankedMerge
from naughtynodes.semantics.words import TOTAL_WORD_RESULT
from naughtynodes.standard import rewriting


@dataclass(frozen=True, slots=True)
class RankedRewriter[S: Hashable]:
    vocabulary: FiniteSymbols[S]
    ir: RankedIR
    runtime: InputRuntime[S, tuple[int, ...]] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, tuple[S, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.ir.domain != self.vocabulary.type:
            raise ContractError("Ranked facade and token domain differ.")
        runtime = self.runtime or rewriting()
        object.__setattr__(
            self, "_query", value_query(self.ir, self.vocabulary, runtime, TOTAL_WORD_RESULT.definition, self._output)
        )

    @staticmethod
    def from_rules[T: Hashable](
        *,
        vocabulary: FiniteSymbols[T],
        rules: Iterable[tuple[T, T, T, int]],
        runtime: InputRuntime[T, tuple[int, ...]] | None = None,
    ) -> RankedRewriter[T]:
        records = tuple(
            RankedMerge(vocabulary.index(left), vocabulary.index(right), vocabulary.index(output), rank)
            for left, right, output, rank in rules
        )
        return RankedRewriter(vocabulary, RankedIR.from_rules(vocabulary.type, records), runtime=runtime)

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[RankedBody]:
        return evaluation.snapshot(self.ir)

    def _output(self, word: tuple[int, ...], evaluation: Evaluation) -> tuple[S, ...]:
        result = decode(word, self.vocabulary, evaluation)
        assert result is not None
        return result

    def rewrite(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> tuple[S, ...]:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)

    def reference_rewrite(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> tuple[S, ...]:
        evaluation = Evaluation.request(budget, evaluation)
        result = evaluation.snapshot(self.ir).body.rewrite(encode(word, self.vocabulary, evaluation), evaluation)
        return self._output(result, evaluation)
