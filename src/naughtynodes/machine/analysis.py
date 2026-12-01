"""Read-only finite machine analyses, independent of all other IR stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import cast
from uuid import UUID

from naughtynodes._native import AcceptorStorage, ProductAcceptor
from naughtynodes._native import equivalent as native_equivalent
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.algorithms import BinaryKernel, Kernels
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import (
    ContextMismatch,
    ContractError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import (
    AnalysisContract,
    Evaluation,
    IRHandle,
    OperationContract,
    Ref,
    ResourceBudget,
)
from naughtynodes.foundation.ir import Attributes, Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey, PureFunction
from naughtynodes.foundation.semantics import Observation, observation_of
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.graph_analysis import FiniteGraph, GraphFacts
from naughtynodes.graph_analysis import analyze as analyze_graph
from naughtynodes.graph_analysis import install_checkers as install_graph_checkers
from naughtynodes.machine.preparation import select_binary
from naughtynodes.machine.reindex import comparison_adapter
from naughtynodes.machine.repr import (
    FINITE_ACCEPTOR,
    FINITE_TABLE,
    STAGE,
    SUBSEQUENTIAL,
    FiniteRelation,
    MachineBody,
    MachineIR,
    TransducerRelation,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Acyclic,
    Analysis,
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Deterministic,
    Enumerable,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Premise,
    Property,
    Scope,
    Sequential,
    Terminating,
    Unambiguous,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import WORD_FUNCTION


@dataclass(frozen=True, slots=True)
class Equivalent:
    """Both machines have the same observation; this is not unary property Evidence."""


@dataclass(frozen=True, slots=True)
class StructuralWord[S]:
    """A structural word; semantic presentation is an independent, budgeted operation."""

    domain: Type[object]
    labels: tuple[object, ...]
    reader: PureFunction[[object, Evaluation], S] | None

    @staticmethod
    def from_labels[P, R](
        domain: Type[object], labels: tuple[P, ...], reader: Callable[[P, Evaluation], R] | None
    ) -> StructuralWord[R]:
        def read(value: object, evaluation: Evaluation) -> R:
            assert reader is not None
            return reader(cast(P, value), evaluation)

        return StructuralWord(domain, labels, None if reader is None else PureFunction(read))

    @staticmethod
    def from_indices(
        domain: Type[object],
        indices: tuple[int, ...],
        reader: Callable[[int, Evaluation], object] | None = None,
    ) -> StructuralWord[object]:
        def read(index: int, evaluation: Evaluation) -> object:
            evaluation.consume(operations=1)
            if reader is not None:
                return reader(index, evaluation)
            symbols = domain.context.domain_values(domain)
            if symbols is None:
                raise MissingImplementation("No semantic symbol decoder is bound to this witness domain.")
            if not 0 <= index < len(symbols):
                raise ContractError("Witness symbol is outside its domain.")
            return symbols[index]

        return StructuralWord.from_labels(domain, indices, read)

    def decode(self, evaluation: Evaluation) -> tuple[S, ...]:
        evaluation.consume(operations=1)
        if not self.labels:
            return ()
        evaluation.consume(bytes=32)
        values: list[S] = []
        for label in self.labels:
            evaluation.consume(operations=1, bytes=8)
            if self.reader is None:
                raise MissingImplementation("No semantic symbol decoder is bound to this witness domain.")
            values.append(self.reader(label, evaluation))
        evaluation.consume(bytes=8 * len(values))
        return tuple(values)


@dataclass(frozen=True, slots=True)
class LanguageDifference[S]:
    """An algorithm's structural distinction, before binding it to public snapshots."""

    counterexample: StructuralWord[S]
    left_accepts: bool
    right_accepts: bool

    def __post_init__(self) -> None:
        if self.left_accepts == self.right_accepts:
            raise ContractError("An equivalence counterexample must distinguish the two machines.")


@dataclass(frozen=True, slots=True)
class Inequivalent[S](LanguageDifference[S]):
    subjects: tuple[UUID, UUID]
    observation: Observation

    def verify(self, left: Snapshot[object], right: Snapshot[object]) -> None:
        if (
            self.subjects != (left.identity, right.identity)
            or self.observation != observation_of(left.body)
            or self.observation != observation_of(right.body)
            or self.counterexample.domain != self.observation.input
        ):
            raise ContractError("Counterexample does not apply to these snapshots and observations.")


def bind_comparison[S](
    result: Equivalent | LanguageDifference[S],
    left: Snapshot[object],
    right: Snapshot[object],
    evaluation: Evaluation,
) -> Equivalent | Inequivalent[S]:
    if isinstance(result, Equivalent):
        return result
    observation = observation_of(left.body)
    if (
        observation is None
        or observation != observation_of(right.body)
        or result.counterexample.domain != observation.input
    ):
        raise ContractError("Language comparison and snapshots have different observations.")
    require_immutable(result.counterexample, evaluation)
    evaluation.consume(bytes=64)
    return Inequivalent(
        result.counterexample, result.left_accepts, result.right_accepts, (left.identity, right.identity), observation
    )


@dataclass(frozen=True, slots=True)
class EquivalenceUnknown:
    reason: str


type EquivalenceResult[S] = Equivalent | Inequivalent[S] | EquivalenceUnknown

EQUIVALENT = AnalysisContract(DefinitionKey("naughtynodes", "machine.equivalent"), (STAGE, STAGE), None)


def equivalence_kernels() -> Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]]:
    from naughtynodes.machine.labels import FINITE_ENUMERATION, FINITE_SOURCE, install_equivalence

    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )

    def run(
        left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation
    ) -> Equivalent | Inequivalent[object]:
        lhs, rhs = left.body.relation, right.body.relation
        assert isinstance(lhs, FiniteRelation) and isinstance(rhs, FiniteRelation)
        with native_errors(evaluation):
            result = native_equivalent(lhs.storage, rhs.storage, limits(evaluation))
        charge(evaluation, result.usage)
        if result.counterexample is None:
            return Equivalent()
        evaluation.consume(operations=len(result.counterexample), bytes=8 * len(result.counterexample))
        witness = StructuralWord.from_indices(left.body.schema.input, tuple(result.counterexample))
        return bind_comparison(
            LanguageDifference(witness, result.left_accepts, result.right_accepts), left, right, evaluation
        )

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.native", "equivalent"),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation),
            run,
            capabilities=(FINITE_ACCEPTOR,),
            right_capabilities=(FINITE_ACCEPTOR,),
        )
    )
    install_equivalence(registry, FINITE_SOURCE, enumeration=FINITE_ENUMERATION, priority=-1)
    return registry


def equivalent(
    left: MachineIR,
    right: MachineIR,
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]] | None = None,
) -> EquivalenceResult[object]:
    """Compare languages exactly; shortest structural counterexamples can be decoded independently."""
    if left.context is not right.context:
        raise ContextMismatch("Equivalence inputs must share a context.")
    if left.observation is None or left.observation != right.observation or left.observation.meaning != LANGUAGE:
        raise ContractError("Boolean equivalence requires matching input and acceptance observations.")
    request = Evaluation.request(budget, evaluation)
    checks = default_checkers() if checkers is None else checkers

    dispatch = equivalence_kernels() if kernels is None else kernels.copy()
    if kernels is None and planner is not None:
        dispatch = planner.kernels.extend(dispatch)
    if dispatch.operation != EQUIVALENT.definition or dispatch.stage != STAGE:
        raise ContractError("Kernel registry does not implement equivalence.")
    try:
        originals = request.snapshot(left), request.snapshot(right)
        if planner is None:
            from naughtynodes.machine.unfold import install_acceptance

            planner = Planner()
            install_acceptance(planner, checks)
        lhs, rhs, selected = select_binary(left, right, dispatch, planner, checks, request, adapt=comparison_adapter)
        result = selected()
        if isinstance(result, Inequivalent):
            result.verify(request.snapshot(lhs), request.snapshot(rhs))
            if lhs is not left or rhs is not right:
                request.consume(bytes=64)
                result = replace(result, subjects=(originals[0].identity, originals[1].identity))
            result.verify(*originals)
        return result
    except (ResourceLimit, MissingImplementation, PreconditionError) as error:
        error.raise_if_cleanup_failed()
        # An unresolved input plan is not a completed machine on which to assert equivalence.
        return EquivalenceUnknown(str(error))


def _deterministic(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
    body = snapshot.body
    if not isinstance(body, MachineBody) or not isinstance(body.relation, FiniteRelation):
        return Assessment(Verdict.UNKNOWN, "No native finite-relation determinism checker for this representation.")
    with native_errors(evaluation):
        result = body.relation.storage.deterministic(limits(evaluation))
    charge(evaluation, result.usage)
    return Assessment(Verdict.PROVEN if result.deterministic else Verdict.REFUTED, result.reason, result.state)


PRODUCT_DETERMINISM = DefinitionKey("naughtynodes.machine", "product-determinism")
PRODUCT_PROPERTIES: dict[Property[object], DefinitionKey] = {
    property_.within(scope): DefinitionKey("naughtynodes.machine", f"product-{property_.definition.name}.{scope.name}")
    for property_ in (Enumerable, EpsilonFree, Acyclic, Terminating)
    for scope in Scope
}


def _finite_topology(snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation) -> GraphFacts:
    """The explicit native Boolean table identifies each control with one full config."""
    storage = FINITE_TABLE.require(snapshot)
    relation = FINITE_ACCEPTOR.require(snapshot)
    evaluation.consume(bytes=64)
    rows: list[tuple[int, ...]] = []
    epsilon: list[tuple[int, ...]] = []
    finals: set[int] = set()
    for state in range(storage.state_count):
        edges = relation.successors(state, evaluation)
        evaluation.consume(operations=1 + 2 * len(edges), bytes=64 + 16 * len(edges))
        rows.append(tuple(edge.target for edge in edges))
        epsilon.append(tuple(edge.target for edge in edges if edge.input is None))
        if relation.accepting(state, evaluation):
            evaluation.consume(bytes=16)
            finals.add(state)
    evaluation.consume(bytes=96 + 8 * (2 * len(rows) + len(finals)))
    return analyze_graph(
        FiniteGraph(storage.initial, tuple(rows), frozenset(finals), epsilon=tuple(epsilon)), evaluation
    )


FINITE_TOPOLOGY = Analysis(DefinitionKey("naughtynodes.machine", "finite-topology"), STAGE, _finite_topology)


def _product_correspondence(
    sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
) -> bool:
    evaluation.consume(operations=1)
    if (
        len(sources) != 2
        or not isinstance(target.body, MachineBody)
        or not isinstance(target.body.relation, FiniteRelation)
        or not isinstance(target.body.relation.storage, ProductAcceptor)
    ):
        return False
    identities: list[int] = []
    for source in sources:
        if (
            not isinstance(source.body, MachineBody)
            or source.body.schema != target.body.schema
            or not isinstance(source.body.relation, FiniteRelation)
        ):
            return False
        identities.append(source.body.relation.storage.identity)
    storage = target.body.relation.storage
    return identities == [storage.left_identity, storage.right_identity]


def install_checkers(registry: Checkers | None = None) -> None:
    from naughtynodes.machine.labels import FINITE_LABELS, install_label_checkers
    from naughtynodes.machine.operations import PRODUCT
    from naughtynodes.machine.predicate_product import install_product_checkers

    registry = registry if registry is not None else default_checkers()
    for property_ in (Functional, Unambiguous, Sequential, *(Terminating.within(scope) for scope in Scope)):
        definition = DefinitionKey(
            "naughtynodes.machine", f"subsequential-{property_.definition.name}.{property_.scope.name}"
        )
        if not registry.contains(definition):
            registry.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda s: (
                        isinstance(s.body, MachineBody) and isinstance(s.body.relation, TransducerRelation)
                    ),
                ),
                trusted=True,
            )
    install_label_checkers(registry, FINITE_LABELS, trusted=True)
    install_product_checkers(registry, trusted=True)
    install_graph_checkers(
        registry, FINITE_TOPOLOGY, supports=lambda s: FINITE_TABLE.resolve(s) is not None, trusted=True, priority=10
    )
    for claim, definition in PRODUCT_PROPERTIES.items():
        if not registry.contains_derivation(definition):
            registry.register_rule(
                OperationContract(PRODUCT, (STAGE, STAGE), STAGE),
                proves=claim,
                requires=((claim,), (claim,)),
                correspondence=_product_correspondence,
                definition=definition,
                trusted=True,
                priority=5,
            )
    for scope in Scope:
        claim = EpsilonFree.within(scope)
        definition = DefinitionKey("naughtynodes.machine", f"epsilon-free.{scope.name}")
        if not registry.contains(definition):

            def inspect_epsilon(snapshot: Snapshot[object], evaluation: Evaluation, scope: Scope = scope) -> Assessment:
                assert isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, FiniteRelation)
                relation = snapshot.body.relation
                evaluation.consume(operations=1)
                # The immutable native summary is computed at construction, also
                # for products. A negative summary needs a scoped edge witness.
                if relation.storage.epsilon_free:
                    return Assessment(Verdict.PROVEN)
                if not isinstance(relation.storage, AcceptorStorage):
                    return Assessment(Verdict.UNKNOWN, "An explicit scoped epsilon-edge inspection is required.")
                # Inspect the native adjacency rows without constructing a
                # predicate universe, even for a very large finite alphabet.
                evaluation.consume(bytes=64)
                states = (
                    range(relation.storage.state_count) if scope is Scope.ALL_CONFIGS else [relation.storage.initial]
                )
                seen: set[int] = set() if scope is Scope.ALL_CONFIGS else {relation.storage.initial}
                for state in states:
                    evaluation.consume(operations=1, states=1)
                    for edge in relation.successors(state, evaluation):
                        evaluation.consume(operations=1)
                        if edge.input is None:
                            return Assessment(Verdict.REFUTED, "An input-epsilon edge exists.", (state, edge.target))
                        if isinstance(states, list) and edge.target not in seen:
                            evaluation.consume(bytes=40)
                            seen.add(edge.target)
                            states.append(edge.target)
                return Assessment(Verdict.PROVEN)

            registry.register(
                Checker(definition, claim, STAGE, inspect_epsilon, capabilities=(FINITE_ACCEPTOR,), priority=10),
                trusted=True,
            )
        definition = DefinitionKey("naughtynodes.machine", f"deterministic-epsilon-free.{scope.name}")
        if registry.contains(definition):
            continue

        def same_finite_boolean(
            sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
        ) -> bool:
            evaluation.consume(operations=1)
            return (
                sources[0] is target
                and isinstance(target.body, MachineBody)
                and target.body.schema == acceptor_schema(target.body.schema.input)
            )

        registry.register_derivation(
            Derivation(
                definition,
                claim,
                STAGE,
                (Premise(STAGE, (Deterministic.within(scope), FiniteConfigurations.within(scope))),),
                same_finite_boolean,
            ),
            trusted=True,
        )

        def from_determinism(
            snapshot: Snapshot[object],
            evaluation: Evaluation,
            *,
            scope: Scope = scope,
            definition: DefinitionKey = definition,
        ) -> Assessment | Derive:
            if registry.known(snapshot, Deterministic.within(scope), evaluation) is None:
                return Assessment(Verdict.UNKNOWN, "No retained determinism evidence.")
            evaluation.consume(bytes=32)
            subject = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, (subject,), subject)

        registry.register(
            Checker(
                definition,
                claim,
                STAGE,
                from_determinism,
                supports=lambda s: (
                    isinstance(s.body, MachineBody) and s.body.schema == acceptor_schema(s.body.schema.input)
                ),
                priority=20,
            ),
            trusted=True,
        )
    # A finite native relation remains finite even when its product has no practical
    # all-config enumerator or representable Cartesian cardinality.
    for property_ in (p.within(scope) for p in (FiniteControl, FiniteConfigurations) for scope in Scope):
        definition = DefinitionKey("naughtynodes.machine", f"{property_.definition.name}.{property_.scope.name}")
        if not registry.contains(definition):
            registry.register(
                Checker(
                    definition,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda snapshot: (
                        isinstance(snapshot.body, MachineBody)
                        and isinstance(snapshot.body.relation, (FiniteRelation, TransducerRelation))
                    ),
                    priority=10,
                ),
                trusted=True,
            )
    if not registry.contains_derivation(PRODUCT_DETERMINISM):
        # Native summaries already prove many products in linear time. Prefer
        # that inexpensive check before building a separate evidence DAG.
        registry.register_rule(
            OperationContract(PRODUCT, (STAGE, STAGE), STAGE),
            proves=Deterministic,
            requires=((Deterministic,), (Deterministic,)),
            correspondence=_product_correspondence,
            definition=PRODUCT_DETERMINISM,
            trusted=True,
            priority=5,
        )
    if not registry.contains(DefinitionKey("naughtynodes.machine", "determinism")):
        registry.register(
            Checker(
                DefinitionKey("naughtynodes.machine", "determinism"),
                Deterministic,
                STAGE,
                _deterministic,
                supports=lambda snapshot: (
                    isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, FiniteRelation)
                ),
                priority=10,
            ),
            trusted=True,
        )


@dataclass(frozen=True, slots=True)
class OutputDifference[I, O]:
    """Semantic presentation of an already established structural counterexample."""

    counterexample: tuple[I, ...]
    left_output: tuple[O, ...] | None
    right_output: tuple[O, ...] | None


@dataclass(frozen=True, slots=True)
class OutputInequivalent[I, O]:
    counterexample: StructuralWord[I]
    left_output: StructuralWord[O] | None
    right_output: StructuralWord[O] | None
    subjects: tuple[UUID, UUID]
    observation: Observation

    def __post_init__(self) -> None:
        left = None if self.left_output is None else self.left_output.labels
        right = None if self.right_output is None else self.right_output.labels
        if left == right:
            raise ContractError("An output counterexample must distinguish the transducers.")
        if self.counterexample.domain != self.observation.input or any(
            output is not None and output.domain != symbols_of(self.observation.result)
            for output in (self.left_output, self.right_output)
        ):
            raise ContractError("Output counterexample domains differ from its observation.")

    def verify(self, left: Snapshot[object], right: Snapshot[object]) -> None:
        if (
            self.subjects != (left.identity, right.identity)
            or self.observation != observation_of(left.body)
            or self.observation != observation_of(right.body)
        ):
            raise ContractError("Counterexample does not apply to these snapshots and observations.")

    def decode(self, evaluation: Evaluation) -> OutputDifference[I, O]:
        evaluation.consume(operations=1, bytes=32)
        return OutputDifference(
            self.counterexample.decode(evaluation),
            None if self.left_output is None else self.left_output.decode(evaluation),
            None if self.right_output is None else self.right_output.decode(evaluation),
        )


OUTPUT_EQUIVALENT = DefinitionKey("naughtynodes", "machine.output-equivalent")


def output_equivalence_kernels(
    readers: tuple[
        Callable[[int, Evaluation], object],
        Callable[[int, Evaluation], object],
        Callable[[int, Evaluation], object],
    ]
    | None = None,
) -> Kernels[MachineBody, Snapshot[MachineBody], Equivalent | OutputInequivalent[object, object]]:
    from naughtynodes._native import equivalent_transducers as native_equivalent_transducers

    def run(
        left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation
    ) -> Equivalent | OutputInequivalent[object, object]:
        with native_errors(evaluation):
            result = native_equivalent_transducers(
                SUBSEQUENTIAL.require(left).storage, SUBSEQUENTIAL.require(right).storage, limits(evaluation)
            )
        charge(evaluation, result.usage)
        if result.counterexample is None:
            return Equivalent()
        observation = observation_of(left.body)
        assert observation is not None
        output_domain = symbols_of(observation.result)

        def word(domain: Type[object], values: list[int], index: int) -> StructuralWord[object]:
            evaluation.consume(operations=len(values) + 1, bytes=48 + 8 * len(values))
            return StructuralWord.from_indices(domain, tuple(values), None if readers is None else readers[index])

        witness = OutputInequivalent(
            word(observation.input, result.counterexample, 0),
            None if result.left_output is None else word(output_domain, result.left_output, 1),
            None if result.right_output is None else word(output_domain, result.right_output, 2),
            (left.identity, right.identity),
            observation,
        )
        require_immutable(witness, evaluation)
        evaluation.consume(bytes=64)
        witness.verify(left, right)
        return witness

    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | OutputInequivalent[object, object]](
        OUTPUT_EQUIVALENT, STAGE
    )
    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.native", "output-equivalent"),
            lambda s: SUBSEQUENTIAL.resolve(s) is not None,
            run,
            capabilities=(SUBSEQUENTIAL,),
            right_capabilities=(SUBSEQUENTIAL,),
        )
    )
    return registry


def equivalent_transducers(
    left: MachineIR,
    right: MachineIR,
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
    readers: tuple[
        Callable[[int, Evaluation], object], Callable[[int, Evaluation], object], Callable[[int, Evaluation], object]
    ]
    | None = None,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], Equivalent | OutputInequivalent[object, object]] | None = None,
) -> Equivalent | OutputInequivalent[object, object] | EquivalenceUnknown:
    from naughtynodes.machine.words import install_preparations

    if left.context is not right.context:
        raise ContextMismatch("Equivalence inputs must share a context.")
    if left.observation is None or left.observation != right.observation or left.observation.meaning != WORD_FUNCTION:
        raise ContractError("Word-function equivalence requires matching input and output observations.")
    request = Evaluation.request(budget, evaluation)
    checks = default_checkers() if checkers is None else checkers
    if planner is None:
        planner = Planner()
        install_preparations(planner, checks)
    dispatch = output_equivalence_kernels(readers) if kernels is None else kernels.copy()
    if dispatch.operation != OUTPUT_EQUIVALENT or dispatch.stage != STAGE:
        raise ContractError("Kernel registry does not implement word equivalence.")
    try:
        originals = request.snapshot(left), request.snapshot(right)
        lhs, rhs, selected = select_binary(left, right, dispatch, planner, checks, request, adapt=comparison_adapter)
        # Execution failures are not applicability failures: never retry a selected kernel.
        result = selected()
        if isinstance(result, OutputInequivalent):
            result.verify(request.snapshot(lhs), request.snapshot(rhs))
            if lhs is not left or rhs is not right:
                request.consume(bytes=64)
                result = replace(result, subjects=(originals[0].identity, originals[1].identity))
            result.verify(*originals)
        return result
    except (ResourceLimit, MissingImplementation, PreconditionError) as error:
        error.raise_if_cleanup_failed()
        return EquivalenceUnknown(str(error))
