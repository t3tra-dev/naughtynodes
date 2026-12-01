"""A field-based config facade; all updates read the same old configuration."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.config import ConfigField, ConfigRule, ValueEncoding, expression_types, field_types
from naughtynodes.machine.registers import RegisterBuilder, RegisterRelation
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import InputRuntime, WordQuery, acceptance_query, encode
from naughtynodes.semantics.acceptance import register_schema
from naughtynodes.standard import acceptance
from naughtynodes.transition import Selection


@dataclass(frozen=True, slots=True)
class RegisterMachine[S: Hashable]:
    input_domain: InputDomain[S]
    fields: tuple[str | ConfigField[object], ...]
    ir: MachineIR
    selection: Selection = Selection.EXISTENTIAL
    runtime: InputRuntime[S, bool] | None = field(default=None, kw_only=True, repr=False, compare=False)
    _query: WordQuery[S, bool] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        integer, _ = expression_types(self.input_domain.context)
        natural = self.input_domain.context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
        types = tuple(natural if t == integer else t for t in field_types(self.input_domain.type, self.fields))
        if self.ir.schema != register_schema(self.input_domain.type, len(self.fields), self.selection, fields=types):
            raise ContractError("Register facade requires matching fields and transition semantics.")
        runtime = self.runtime or acceptance()
        object.__setattr__(self, "_query", acceptance_query(self.ir, self.input_domain, runtime))

    @staticmethod
    def builder[T: Hashable](
        *,
        input_domain: InputDomain[T],
        fields: tuple[str | ConfigField[object], ...],
        selection: Selection = Selection.EXISTENTIAL,
        expressions: tuple[ConfigRule, ...] = (),
        domains: tuple[InputDomain[Hashable], ...] = (),
        values: tuple[ValueEncoding, ...] = (),
        runtime: InputRuntime[T, bool] | None = None,
    ) -> RegisterBuilder[T, RegisterMachine[T]]:
        return RegisterBuilder(
            input_domain,
            fields,
            lambda ir: RegisterMachine(input_domain, fields, ir, selection, runtime=runtime),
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

    def accepts(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        evaluation = Evaluation.request(budget, evaluation)
        return self._query.run(word, evaluation)

    def reference_accepts(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        evaluation = Evaluation.request(budget, evaluation)
        relation = evaluation.snapshot(self.ir).body.relation
        if not isinstance(relation, RegisterRelation):
            raise ContractError("Reference execution requires register expression semantics.")
        if not self.input_domain.encoding.same_interpretation(relation.program.encoding):
            raise ContractError("Reference execution and caller require different input interpretations.")
        return relation.accepts(encode(word, self.input_domain, evaluation), evaluation)
