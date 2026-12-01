"""Readable model operations backed by typed, deferred machine plans."""

from collections.abc import Hashable
from typing import cast, overload

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import ResourceBudget
from naughtynodes.machine.analysis import (
    EquivalenceResult,
    EquivalenceUnknown,
    Equivalent,
    Inequivalent,
    OutputInequivalent,
)
from naughtynodes.machine.analysis import equivalent as machine_equivalent
from naughtynodes.machine.analysis import equivalent_transducers as machine_output_equivalent
from naughtynodes.machine.operations import compose as machine_compose
from naughtynodes.machine.operations import product as machine_product
from naughtynodes.machine.opt import determinize as machine_determinize
from naughtynodes.machine.opt import minimize as machine_minimize
from naughtynodes.models import (
    CounterMachine,
    ExistentialAcceptor,
    FunctionalWordTransducer,
    LanguageRecognizer,
    RegisterMachine,
    RegisterTransducer,
    WeightedTransducer,
)
from naughtynodes.models.query import WordRuntime, shared_runtime
from naughtynodes.properties import Checkers
from naughtynodes.standard import acceptance, transduction

__all__ = [
    "EquivalenceResult",
    "EquivalenceUnknown",
    "Equivalent",
    "Inequivalent",
    "determinize",
    "equivalent",
    "minimize",
    "product",
    "compose",
    "OutputInequivalent",
]


def product[S: Hashable](
    left: LanguageRecognizer[S] | CounterMachine[S] | RegisterMachine[S],
    right: LanguageRecognizer[S] | CounterMachine[S] | RegisterMachine[S],
) -> ExistentialAcceptor[S]:
    runtime = shared_runtime(left.runtime, right.runtime)
    execution = runtime or acceptance()
    analyses = execution.checkers
    return ExistentialAcceptor(
        left.input_domain,
        analyses.bind_inputs(
            machine_product(
                left.ir,
                right.ir,
                checkers=analyses,
                planner=execution.planner,
            ),
            left,
            right,
        ),
        runtime=runtime,
    )


def determinize[S: Hashable](source: LanguageRecognizer[S]) -> ExistentialAcceptor[S]:
    """Compose a deterministic machine plan; property Evidence is issued on demand by check()."""
    execution = source.runtime or acceptance()
    analyses = execution.checkers
    return ExistentialAcceptor(
        source.input_domain,
        analyses.bind_inputs(
            machine_determinize(
                source.ir,
                checkers=analyses,
                planner=execution.planner,
            ),
            source,
        ),
        runtime=source.runtime,
    )


def minimize[S: Hashable](source: LanguageRecognizer[S], *, checkers: Checkers | None = None) -> ExistentialAcceptor[S]:
    execution = source.runtime or acceptance()
    analyses = checkers if checkers is not None else execution.checkers
    return ExistentialAcceptor(
        source.input_domain,
        analyses.bind_inputs(
            machine_minimize(source.ir, checkers=analyses, planner=execution.planner),
            source,
        ),
        runtime=source.runtime,
    )


@overload
def compose[I: Hashable, M: Hashable, O: Hashable](
    left: FunctionalWordTransducer[I, M] | RegisterTransducer[I, M],
    right: FunctionalWordTransducer[M, O] | RegisterTransducer[M, O],
) -> FunctionalWordTransducer[I, O]: ...


@overload
def compose[I: Hashable, M: Hashable, O: Hashable](
    left: WeightedTransducer[I, M], right: WeightedTransducer[M, O]
) -> WeightedTransducer[I, O]: ...


def compose[I: Hashable, M: Hashable, O: Hashable](
    left: FunctionalWordTransducer[I, M] | RegisterTransducer[I, M] | WeightedTransducer[I, M],
    right: FunctionalWordTransducer[M, O] | RegisterTransducer[M, O] | WeightedTransducer[M, O],
) -> FunctionalWordTransducer[I, O] | WeightedTransducer[I, O]:
    if isinstance(left, WeightedTransducer):
        if not isinstance(right, WeightedTransducer):
            raise ContractError("Composition requires matching computation models.")
        return left.compose(right)
    if isinstance(right, WeightedTransducer):
        raise ContractError("Composition requires matching computation models.")
    # Rebind the shared registrations to the composition's input and output endpoints.
    runtime = cast(WordRuntime[I, O] | None, shared_runtime(left.runtime, right.runtime))
    execution = runtime or transduction()
    ir = execution.checkers.bind_inputs(
        machine_compose(
            left.ir,
            right.ir,
            input_encoding=left.input_domain.encoding,
            output_encoding=right.output_domain.encoding,
            planner=execution.planner,
            checkers=execution.checkers,
        ),
        left,
        right,
    )
    return FunctionalWordTransducer(left.input_domain, right.output_domain, ir, runtime=runtime)


@overload
def equivalent[S: Hashable](
    left: LanguageRecognizer[S] | CounterMachine[S] | RegisterMachine[S],
    right: LanguageRecognizer[S] | CounterMachine[S] | RegisterMachine[S],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> EquivalenceResult[S]: ...


@overload
def equivalent[I: Hashable, O: Hashable](
    left: FunctionalWordTransducer[I, O] | RegisterTransducer[I, O],
    right: FunctionalWordTransducer[I, O] | RegisterTransducer[I, O],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> Equivalent | OutputInequivalent[I, O] | EquivalenceUnknown: ...


def equivalent[I: Hashable, O: Hashable](
    left: LanguageRecognizer[I]
    | CounterMachine[I]
    | RegisterMachine[I]
    | FunctionalWordTransducer[I, O]
    | RegisterTransducer[I, O],
    right: LanguageRecognizer[I]
    | CounterMachine[I]
    | RegisterMachine[I]
    | FunctionalWordTransducer[I, O]
    | RegisterTransducer[I, O],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> EquivalenceResult[I] | OutputInequivalent[I, O]:
    if isinstance(left, (FunctionalWordTransducer, RegisterTransducer)):
        from naughtynodes.standard import transduction

        if not isinstance(right, (FunctionalWordTransducer, RegisterTransducer)):
            raise ContractError("Equivalence requires the same observation semantics.")
        runtime = shared_runtime(left.runtime, right.runtime) or transduction()
        evaluation = Evaluation.request(budget, evaluation)
        try:
            runtime.checkers.adopt_view(left, evaluation)
            runtime.checkers.adopt_view(right, evaluation)
        except ResourceLimit as error:
            error.raise_if_cleanup_failed()
            return EquivalenceUnknown(str(error))
        return cast(
            Equivalent | OutputInequivalent[I, O] | EquivalenceUnknown,
            machine_output_equivalent(
                left.ir,
                right.ir,
                evaluation=evaluation,
                planner=runtime.planner,
                checkers=runtime.checkers,
                readers=(left.input_domain.decode, left.output_domain.decode, right.output_domain.decode),
            ),
        )
    if isinstance(right, (FunctionalWordTransducer, RegisterTransducer)):
        raise ContractError("Equivalence requires the same observation semantics.")
    acceptance_runtime = shared_runtime(left.runtime, right.runtime) or acceptance()
    evaluation = Evaluation.request(budget, evaluation)
    try:
        acceptance_runtime.checkers.adopt_view(left, evaluation)
        acceptance_runtime.checkers.adopt_view(right, evaluation)
    except ResourceLimit as error:
        error.raise_if_cleanup_failed()
        return EquivalenceUnknown(str(error))
    return cast(
        EquivalenceResult[I],
        machine_equivalent(
            left.ir,
            right.ir,
            evaluation=evaluation,
            planner=acceptance_runtime.planner,
            checkers=acceptance_runtime.checkers,
        ),
    )
