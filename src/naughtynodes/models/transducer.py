"""Functional word transduction over a MachineIR's partial word observation."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import InitVar, dataclass, field
from typing import ClassVar, Self, final

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.algebra.symbol_spaces import ScalarDomain
from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.foundation.semantics import Observation
from naughtynodes.machine.builders.transducer import TransducerBuilder
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.models.query import WordQuery, WordRuntime, WordStream, transduction_query
from naughtynodes.models.refinement import Declaration, ModelCheck, ModelType, bind_proofs, check_model
from naughtynodes.properties import Checkers, Evidence
from naughtynodes.semantics.words import (
    WORD_FUNCTION,
)
from naughtynodes.standard import transduction
from naughtynodes.transition import MachineSchema


def _word_function(schema: MachineSchema, domain: Type[object]) -> None:
    observation = schema.observation
    if observation is None or observation.meaning != WORD_FUNCTION or observation.input != domain:
        raise ContractError("FunctionalWordTransducer requires a partial word function observation.")


@dataclass(frozen=True, slots=True)
class FunctionalWordTransducer[I: Hashable, O: Hashable](metaclass=ModelType, _meanings=(_word_function,)):
    """A partial function from finite input words to finite output words.

    None denotes rejection; () denotes a defined empty output. This observation
    does not expose a multivalued or weighted relation, nor require finite
    configurations, subsequential realizability or a particular storage layout.
    Property Evidence is checked independently of the declared observation.
    The standard builder constructs a finite subsequential representation.
    """

    __model__: ClassVar[Declaration]

    input_domain: ScalarDomain[I]
    output_domain: ScalarDomain[O]
    ir: MachineIR
    runtime: WordRuntime[I, O] | None = field(default=None, kw_only=True, repr=False, compare=False)
    proofs: tuple[Evidence[object], ...] = field(default=(), kw_only=True, repr=False)
    evaluation: InitVar[Evaluation | None] = field(default=None, kw_only=True)
    _query: WordQuery[I, tuple[O, ...] | None] = field(init=False, repr=False, compare=False)

    @final
    def __post_init__(self, evaluation: Evaluation | None) -> None:
        if self.ir.observation != Observation(
            WORD_FUNCTION, self.input_domain.type, word_type(self.output_domain.type)
        ):
            raise ContractError("FunctionalWordTransducer facade requires the declared input and output observation.")
        object.__setattr__(
            self, "proofs", bind_proofs(self.__model__, self.ir, self.input_domain.type, self.proofs, evaluation)
        )

        runtime = self.runtime or transduction()
        object.__setattr__(
            self,
            "_query",
            transduction_query(self.ir, self.input_domain, self.output_domain, runtime),
        )

    @classmethod
    def builder[A: Hashable, B: Hashable](
        cls,
        *,
        input_domain: FiniteSymbols[A],
        output_domain: FiniteSymbols[B],
        runtime: WordRuntime[A, B] | None = None,
    ) -> TransducerBuilder[A, B, FunctionalWordTransducer[A, B]]:
        if cls is not FunctionalWordTransducer:
            raise ContractError("Build a FunctionalWordTransducer first, then bind the declared model with view().")
        return TransducerBuilder(
            input_domain,
            output_domain,
            lambda ir: FunctionalWordTransducer(input_domain, output_domain, ir, runtime=runtime),
        )

    @classmethod
    def view(
        cls,
        source: FunctionalWordTransducer[I, O],
        *,
        proofs: tuple[Evidence[object], ...] = (),
        evaluation: Evaluation | None = None,
    ) -> Self:
        return cls(
            source.input_domain,
            source.output_domain,
            source.ir,
            runtime=source.runtime,
            proofs=(*source.proofs, *proofs),
            evaluation=evaluation,
        )

    @classmethod
    def check(
        cls,
        source: FunctionalWordTransducer[I, O],
        *,
        checkers: Checkers | None = None,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> ModelCheck[Self]:
        request = Evaluation.request(budget, evaluation)
        checks = checkers if checkers is not None else (source.runtime or transduction()).checkers
        return check_model(
            cls.__model__,
            source.ir,
            source.input_domain.type,
            source.proofs,
            checks,
            request,
            lambda proofs, e: cls.view(source, proofs=proofs, evaluation=e),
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
        evaluation = Evaluation.request(budget, evaluation)
        if self.proofs:
            (self.runtime or transduction()).checkers.adopt_view(self, evaluation)
        return self._query.run(word, evaluation)

    def stream(
        self, *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> WordStream[I, tuple[O, ...] | None]:
        evaluation = Evaluation.request(budget, evaluation)
        if self.proofs:
            (self.runtime or transduction()).checkers.adopt_view(self, evaluation)
        return self._query.stream(evaluation)
