"""Value words computed from the old config, with simultaneous field updates and terminal emission."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import cast, overload

from naughtynodes.algebra.symbol_spaces import FiniteSymbols, InputDomain, ScalarDomain
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.config import ConfigField, ConfigRule, ValueEncoding, expression_types, field_types
from naughtynodes.machine.operations import compose
from naughtynodes.machine.register_output import RegisterOutputBuilder, RegisterOutputRelation
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import (
    WordQuery,
    WordRuntime,
    WordStream,
    decode,
    encode,
    shared_runtime,
    transduction_query,
)
from naughtynodes.models.transducer import FunctionalWordTransducer
from naughtynodes.semantics.words import register_output_schema
from naughtynodes.standard import transduction as execution
from naughtynodes.transition import Selection


@dataclass(frozen=True, slots=True)
class RegisterTransducer[I: Hashable, O: Hashable]:
    input_domain: ScalarDomain[I]
    output_domain: ScalarDomain[O]
    fields: tuple[str | ConfigField[object], ...]
    ir: MachineIR
    selection: Selection = Selection.UNIQUE
    runtime: WordRuntime[I, O] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[I, tuple[O, ...] | None] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        integer, _ = expression_types(self.input_domain.context)
        natural = self.input_domain.context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
        types = tuple(natural if t == integer else t for t in field_types(self.input_domain.type, self.fields))
        if self.selection not in (Selection.UNIQUE, Selection.PRIORITY) or self.ir.schema != register_output_schema(
            self.input_domain.type, types, self.selection, self.output_domain.type
        ):
            raise ContractError("Register transducer requires matching fields, value domain and selection semantics.")
        runtime = self.runtime or execution()
        object.__setattr__(
            self,
            "_query",
            transduction_query(self.ir, self.input_domain, self.output_domain, runtime),
        )

    @staticmethod
    @overload
    def builder[T: Hashable](
        *,
        input_domain: ScalarDomain[T],
        fields: tuple[str | ConfigField[object], ...],
        selection: Selection = Selection.UNIQUE,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
        runtime: WordRuntime[T, T] | None = None,
    ) -> RegisterOutputBuilder[T, T, RegisterTransducer[T, T]]: ...

    @staticmethod
    @overload
    def builder[T: Hashable, U: Hashable](
        *,
        input_domain: ScalarDomain[T],
        output_domain: ScalarDomain[U],
        fields: tuple[str | ConfigField[object], ...],
        selection: Selection = Selection.UNIQUE,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
        runtime: WordRuntime[T, U] | None = None,
    ) -> RegisterOutputBuilder[T, U, RegisterTransducer[T, U]]: ...

    @staticmethod
    def builder[T: Hashable, U: Hashable](
        *,
        input_domain: ScalarDomain[T],
        output_domain: ScalarDomain[U] | None = None,
        fields: tuple[str | ConfigField[object], ...],
        selection: Selection = Selection.UNIQUE,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
        runtime: WordRuntime[T, U] | None = None,
    ) -> RegisterOutputBuilder[T, U, RegisterTransducer[T, U]] | RegisterOutputBuilder[T, T, RegisterTransducer[T, T]]:
        if output_domain is None:
            return RegisterOutputBuilder(
                input_domain,
                input_domain,
                fields,
                lambda ir: RegisterTransducer(
                    input_domain, input_domain, fields, ir, selection, runtime=cast(WordRuntime[T, T] | None, runtime)
                ),
                selection,
                expressions=expressions,
                domains=domains,
                values=values,
            )
        return RegisterOutputBuilder(
            input_domain,
            output_domain,
            fields,
            lambda ir: RegisterTransducer(input_domain, output_domain, fields, ir, selection, runtime=runtime),
            selection,
            expressions=expressions,
            domains=domains,
            values=values,
        )

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(self.ir)

    def transduce(
        self,
        word: Iterable[I],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> tuple[O, ...] | None:
        return self._query.run(word, Evaluation.request(budget, evaluation))

    def reference_transduce(
        self,
        word: Iterable[I],
        *,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> tuple[O, ...] | None:
        evaluation = Evaluation.request(budget, evaluation)
        indices = encode(word, self.input_domain, evaluation)
        relation = evaluation.snapshot(self.ir).body.relation
        if not isinstance(relation, RegisterOutputRelation):
            raise ContractError("Reference transduction requires value-output expression semantics.")
        if not self.input_domain.encoding.same_interpretation(
            relation.program.encoding
        ) or not self.output_domain.encoding.same_interpretation(relation.program.scalar(relation.output_domain)):
            raise ContractError("Reference execution and caller require different scalar interpretations.")
        result = relation.reference(indices, evaluation)
        return decode(result, self.output_domain, evaluation)

    def to_transducer(self) -> FunctionalWordTransducer[I, O]:
        """Plan finite reachable expansion for consumers that require an enumerated table."""
        from naughtynodes.machine.unfold import unfold_output

        if not isinstance(self.input_domain, FiniteSymbols) or not isinstance(self.output_domain, FiniteSymbols):
            raise ContractError("Finite transducer construction requires an enumerated symbol domain.")
        return FunctionalWordTransducer(
            self.input_domain,
            self.output_domain,
            unfold_output(self.ir, checkers=None if self.runtime is None else self.runtime.checkers),
            runtime=self.runtime,
        )

    def compose[P: Hashable](
        self, following: RegisterTransducer[O, P] | FunctionalWordTransducer[O, P]
    ) -> FunctionalWordTransducer[I, P]:
        runtime = cast(WordRuntime[I, P] | None, shared_runtime(self.runtime, following.runtime))
        runner = runtime or execution()
        return FunctionalWordTransducer(
            self.input_domain,
            following.output_domain,
            compose(
                self.ir,
                following.ir,
                input_encoding=self.input_domain.encoding,
                output_encoding=following.output_domain.encoding,
                planner=runner.planner,
                checkers=runner.checkers,
            ),
            runtime=runtime,
        )

    def stream(
        self, *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> WordStream[I, tuple[O, ...] | None]:
        return self._query.stream(Evaluation.request(budget, evaluation))
