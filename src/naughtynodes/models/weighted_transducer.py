"""Word distributions with exact natural weights, evaluated through registered kernels."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import InitVar, dataclass, field
from typing import ClassVar, Self, cast, final

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import Context, Evaluation, ResourceBudget, Snapshot, Stage, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.weighted_output import (
    WeightedComposition,
    WeightedOutputBuilder,
    WeightedOutputRelation,
    compose,
)
from naughtynodes.models.query import InputRuntime, WordQuery, encode, shared_runtime, value_query
from naughtynodes.models.refinement import Declaration, ModelCheck, ModelType, bind_proofs, check_model
from naughtynodes.properties import Checkers, Evidence
from naughtynodes.semantics.weights import WEIGHTED_RESULT, WeightedOutputs, weighted_observation
from naughtynodes.standard import weighted_transduction as execution
from naughtynodes.transition import MachineSchema


def _weighted_words(schema: MachineSchema, domain: Type[object]) -> None:
    observation = schema.observation
    if (
        observation is None
        or len(observation.result.parameters) != 1
        or observation != weighted_observation(domain, observation.result.parameters[0])
    ):
        raise ContractError("Weighted transducer requires natural weights aggregated by output word.")


@dataclass(frozen=True, slots=True)
class WeightedTransducer[I: Hashable, O: Hashable](metaclass=ModelType, _meanings=(_weighted_words,)):
    __model__: ClassVar[Declaration]

    input_domain: FiniteSymbols[I]
    output_domain: FiniteSymbols[O]
    ir: MachineIR
    runtime: InputRuntime[I, WeightedOutputs] | None = field(default=None, kw_only=True, repr=False, compare=False)
    proofs: tuple[Evidence[object], ...] = field(default=(), kw_only=True, repr=False)
    evaluation: InitVar[Evaluation | None] = field(default=None, kw_only=True)
    _query: WordQuery[I, dict[Word[O], int]] = field(init=False, repr=False, compare=False)

    @final
    def __post_init__(self, evaluation: Evaluation | None) -> None:
        if self.ir.observation != weighted_observation(self.input_domain.type, self.output_domain.type):
            raise ContractError("Weighted transducer domains do not match its observation.")
        object.__setattr__(
            self, "proofs", bind_proofs(self.__model__, self.ir, self.input_domain.type, self.proofs, evaluation)
        )
        runtime = self.runtime or execution()
        object.__setattr__(
            self, "_query", value_query(self.ir, self.input_domain, runtime, WEIGHTED_RESULT.definition, self._output)
        )

    @classmethod
    def builder[A: Hashable, B: Hashable](
        cls,
        *,
        input_domain: FiniteSymbols[A],
        output_domain: FiniteSymbols[B],
        runtime: InputRuntime[A, WeightedOutputs] | None = None,
    ) -> WeightedOutputBuilder[A, B, WeightedTransducer[A, B]]:
        if cls is not WeightedTransducer:
            raise ContractError("Build a WeightedTransducer first, then bind the declared model with view().")
        return WeightedOutputBuilder(
            input_domain, output_domain, lambda ir: WeightedTransducer(input_domain, output_domain, ir, runtime=runtime)
        )

    @classmethod
    def view(
        cls,
        source: WeightedTransducer[I, O],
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
        source: WeightedTransducer[I, O],
        *,
        checkers: Checkers | None = None,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> ModelCheck[Self]:
        request = Evaluation.request(budget, evaluation)
        checks = checkers if checkers is not None else (source.runtime or execution()).checkers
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

    def compose[P: Hashable](self, following: WeightedTransducer[O, P]) -> WeightedTransducer[I, P]:
        runtime = cast(InputRuntime[I, WeightedOutputs] | None, shared_runtime(self.runtime, following.runtime))
        runner = runtime or execution()
        ir = runner.checkers.bind_inputs(
            compose(self.ir, following.ir, planner=runner.planner, checkers=runner.checkers), self, following
        )
        return WeightedTransducer(
            self.input_domain,
            following.output_domain,
            ir,
            runtime=runtime,
        )

    def _output(self, value: WeightedOutputs, evaluation: Evaluation) -> dict[Word[O], int]:
        if value.domain != self.output_domain.type:
            raise ContractError("Weighted result changed its output domain.")
        result: dict[Word[O], int] = {}
        for word, weight in value.entries:
            evaluation.consume(operations=1 + len(word), bytes=64 + 8 * len(word))
            result[Word(self.output_domain.type, word)] = weight
        return result

    def transduce(
        self, word: Iterable[I], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> dict[Word[O], int]:
        evaluation = Evaluation.request(budget, evaluation)
        if self.proofs:
            (self.runtime or execution()).checkers.adopt_view(self, evaluation)
        return self._query.run(word, evaluation)

    def reference_transduce(
        self, word: Iterable[I], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> dict[Word[O], int]:
        evaluation = Evaluation.request(budget, evaluation)
        relation = evaluation.snapshot(self.ir).body.relation
        if not isinstance(relation, (WeightedOutputRelation, WeightedComposition)):
            raise ContractError("Reference execution requires weighted output relations.")
        return self._output(relation.reference(encode(word, self.input_domain, evaluation), evaluation), evaluation)
