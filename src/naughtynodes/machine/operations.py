"""Machine-level composition and execution, independent of other IR stages."""

from naughtynodes._native import AcceptorStorage, ProductAcceptor
from naughtynodes._native import materialize as native_materialize
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.algorithms import BinaryKernel, Kernel, Kernels
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Call, Evaluation, OperationContract, Ref
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors, observe, validate_word
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.repr import (
    FINITE_ACCEPTOR,
    STAGE,
    SUBSEQUENTIAL,
    FiniteRelation,
    MachineBody,
    MachineIR,
    TransducerRelation,
    validate_snapshot,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers, default_checkers
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT

ACCEPTS = DefinitionKey("naughtynodes.machine", "accepts")
PRODUCT = DefinitionKey("naughtynodes", "machine.product")
MATERIALIZE = DefinitionKey("naughtynodes.machine", "materialize")
TRANSDUCE = DefinitionKey("naughtynodes.machine", "transduce")


def transduction_kernels() -> Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]:
    registry = Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None](
        TRANSDUCE, STAGE, result=INDEX_WORD_RESULT, inputs=INDEX_WORD_INPUT
    )

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        relation = SUBSEQUENTIAL.require(snapshot)
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = relation.storage.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        output = result.output
        if output is None:
            return None
        evaluation.consume(operations=len(output), bytes=40 + 8 * len(output))
        return tuple(output)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "subsequential"),
            lambda snapshot: isinstance(snapshot.body.relation, TransducerRelation),
            run,
            capabilities=(SUBSEQUENTIAL,),
        )
    )
    return registry


def transduce(
    source: MachineIR,
    word: tuple[int, ...],
    evaluation: Evaluation,
    *,
    kernels: Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None] | None = None,
) -> tuple[int, ...] | None:
    dispatch = kernels if kernels is not None else transduction_kernels()
    if dispatch.operation != TRANSDUCE:
        raise ContractError("Kernel registry does not implement transduction.")
    return dispatch.run(source, word, evaluation)


def acceptance_kernels() -> Kernels[MachineBody, tuple[int, ...], bool]:
    from naughtynodes.machine.predicate_product import install_acceptance

    registry = Kernels[MachineBody, tuple[int, ...], bool](
        ACCEPTS, STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    install_acceptance(registry)

    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        relation = snapshot.body.relation
        assert isinstance(relation, FiniteRelation)
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = relation.storage.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return result.accepted

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "accepts"),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation),
            run,
        )
    )
    return registry


def accepts(
    source: MachineIR,
    word: tuple[int, ...],
    evaluation: Evaluation,
    *,
    kernels: Kernels[MachineBody, tuple[int, ...], bool] | None = None,
    checkers: Checkers | None = None,
) -> bool:
    dispatch = kernels if kernels is not None else acceptance_kernels()
    if dispatch.operation != ACCEPTS:
        raise ContractError("Kernel registry does not implement acceptance.")
    return dispatch.run(source, word, evaluation, checkers=checkers)


def materialization_kernels() -> Kernels[MachineBody, None, AcceptorStorage]:
    from naughtynodes.machine.predicate_product import finite_product, materialize_finite

    registry = Kernels[MachineBody, None, AcceptorStorage](MATERIALIZE, STAGE)
    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.predicates", "materialize-finite-product"),
            finite_product,
            lambda snapshot, _argument, evaluation: materialize_finite(snapshot, evaluation),
        )
    )

    def run(snapshot: Snapshot[MachineBody], argument: None, evaluation: Evaluation) -> AcceptorStorage:
        relation = snapshot.body.relation
        assert isinstance(relation, FiniteRelation)
        with native_errors(evaluation):
            result = native_materialize(relation.storage, limits(evaluation))
        charge(evaluation, result.usage)
        return result.storage

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "materialize"),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation),
            run,
        )
    )
    return registry


def materialize(
    source: MachineIR, evaluation: Evaluation, *, kernels: Kernels[MachineBody, None, AcceptorStorage] | None = None
) -> AcceptorStorage:
    dispatch = kernels if kernels is not None else materialization_kernels()
    if dispatch.operation != MATERIALIZE:
        raise ContractError("Kernel registry does not implement materialization.")
    storage = dispatch.run(source, None, evaluation)
    evaluation.snapshot(MachineIR.from_storage(source.schema.input, storage))
    return storage


def product_kernels() -> Kernels[MachineBody, Snapshot[MachineBody], MachineBody]:
    from naughtynodes.machine.labels import FINITE_BUILDER, FINITE_SOURCE
    from naughtynodes.machine.predicate_product import prepare_product

    registry = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> MachineBody:
        lhs, rhs = left.body.relation, right.body.relation
        if not isinstance(lhs, FiniteRelation) or not isinstance(rhs, FiniteRelation):
            raise MissingImplementation("Native product requires two finite acceptor relations.")
        with native_errors(evaluation):
            view = ProductAcceptor(lhs.storage, rhs.storage)
        return MachineBody(left.body.schema, FiniteRelation(left.body.schema, view))

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.native", "product"),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation),
            run,
            supports_argument=lambda snapshot, right, _e: isinstance(right.body.relation, FiniteRelation),
            capabilities=(FINITE_ACCEPTOR,),
            right_capabilities=(FINITE_ACCEPTOR,),
        )
    )

    def prepare(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> MachineBody:
        return prepare_product(left, right, FINITE_SOURCE, evaluation, builder=FINITE_BUILDER)

    def supports(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> bool:
        prepare(left, right, evaluation)
        return True

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.predicates", "finite-product-view"),
            lambda _: True,
            prepare,
            capabilities=(FINITE_SOURCE,),
            right_capabilities=(FINITE_SOURCE,),
            supports_argument=supports,
            priority=-1,
        )
    )
    return registry


def product(
    left: MachineIR,
    right: MachineIR,
    *,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], MachineBody] | None = None,
    checkers: Checkers | None = None,
    planner: Planner | None = None,
) -> MachineIR:
    if left.context is not right.context:
        raise ContextMismatch("Product inputs must share a context.")
    if left.observation is None or left.observation != right.observation or left.observation.meaning != LANGUAGE:
        raise ContractError("Product inputs must share their input domain and Boolean acceptance observation.")
    schema = acceptor_schema(left.schema.input)
    if schema.observation != left.observation:
        raise ContractError("Finite product requires the standard Boolean acceptance observation.")

    dispatch = product_kernels() if kernels is None else kernels.copy()
    if kernels is None and planner is not None:
        dispatch = planner.kernels.extend(dispatch)
    if dispatch.operation != PRODUCT:
        raise ContractError("Kernel registry does not implement product.")

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        from naughtynodes.machine.analysis import PRODUCT_PROPERTIES
        from naughtynodes.machine.preparation import select_binary

        analyses = default_checkers() if checkers is None else checkers
        routes = planner
        if routes is None:
            from naughtynodes.machine.config_opt import install_preparations
            from naughtynodes.machine.unfold import install_acceptance

            routes = Planner()
            install_preparations(routes, analyses)
            install_acceptance(routes, analyses)
        lhs, rhs, selected = select_binary(left, right, dispatch, routes, analyses, evaluation)
        body = selected()
        result = MachineIR.from_relation(body.relation)
        if isinstance(body.relation, FiniteRelation) and isinstance(body.relation.storage, ProductAcceptor):
            for claim, definition in PRODUCT_PROPERTIES.items():
                if analyses.contains_derivation(definition) and all(
                    analyses.known(evaluation.snapshot(source), claim, evaluation) is not None for source in (lhs, rhs)
                ):
                    analyses.derive(definition, (lhs, rhs), result, evaluation)
        return evaluation.snapshot(result)

    call = Call[Snapshot[MachineBody]](
        left.context,
        OperationContract(PRODUCT, (STAGE, STAGE), STAGE),
        (left.reference, right.reference),
        execute,
        lambda value: validate_snapshot(value, left.context, schema),
        observation=left.observation,
    )
    return MachineIR(Ref.deferred(call), schema)


COMPOSE = DefinitionKey("naughtynodes.machine", "compose")


def composition_kernels() -> Kernels[MachineBody, Snapshot[MachineBody], MachineBody]:
    from naughtynodes._native import TransducerComposition
    from naughtynodes.semantics.words import subsequential_schema

    registry = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](COMPOSE, STAGE)

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> MachineBody:
        lhs, rhs = left.body.relation, right.body.relation
        assert isinstance(lhs, TransducerRelation) and isinstance(rhs, TransducerRelation)
        with native_errors(evaluation):
            storage = TransducerComposition(lhs.storage, rhs.storage)
        schema = subsequential_schema(lhs.schema.input, rhs.output_symbols)
        return MachineBody(schema, TransducerRelation(schema, rhs.output_symbols, storage))

    registry.register(
        BinaryKernel(
            DefinitionKey("naughtynodes.native", "compose-subsequential"),
            lambda snapshot: isinstance(snapshot.body.relation, TransducerRelation),
            run,
            supports_argument=lambda snapshot, right, _e: isinstance(right.body.relation, TransducerRelation),
            capabilities=(SUBSEQUENTIAL,),
            right_capabilities=(SUBSEQUENTIAL,),
        )
    )
    return registry


def compose(
    left: MachineIR,
    right: MachineIR,
    *,
    input_encoding: ScalarEncoding | None = None,
    output_encoding: ScalarEncoding | None = None,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], MachineBody] | None = None,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
) -> MachineIR:
    """Choose a word composition representation before publishing its deferred plan."""
    from naughtynodes.machine.words import WORD_STEPS
    from naughtynodes.machine.words import compose as compose_steps

    if (input_encoding is not None and input_encoding.domain != left.schema.input) or (
        output_encoding is not None and output_encoding.domain != symbols_of(right.schema.output)
    ):
        raise ContractError("Word composition codecs must belong to its input and output domains.")
    providers = WORD_STEPS if planner is None else planner.providers.extend(STAGE, WORD_STEPS)
    # The native table and step pipeline declare different config semantics.
    # Choose that contract now; each plan selects and verifies its kernels lazily.
    if kernels is not None or (
        providers == WORD_STEPS
        and left.schema.terminal == right.schema.terminal == DefinitionKey("naughtynodes", "subsequential-final-output")
    ):
        return _compose_subsequential(left, right, kernels=kernels, planner=planner, checkers=checkers)
    return compose_steps(
        left,
        right,
        input_encoding=input_encoding,
        output_encoding=output_encoding,
        planner=planner,
        checkers=checkers,
    )


def _compose_subsequential(
    left: MachineIR,
    right: MachineIR,
    *,
    kernels: Kernels[MachineBody, Snapshot[MachineBody], MachineBody] | None,
    planner: Planner | None,
    checkers: Checkers | None,
) -> MachineIR:
    from dataclasses import replace

    from naughtynodes.algebra.output_monoids import word_type

    if left.context is not right.context:
        raise ContextMismatch("Composition inputs must share a context.")
    if (
        left.schema.terminal != DefinitionKey("naughtynodes", "subsequential-final-output")
        or left.schema.terminal != right.schema.terminal
        or left.schema.selection != right.schema.selection
        or left.schema.config != right.schema.config
        or left.schema.output != word_type(right.schema.input)
    ):
        raise ContractError("Composition requires subsequential semantics and matching intermediate domains.")
    observation = right.observation
    if observation is None:
        raise ContractError("Composition requires declared output observation semantics.")
    schema = replace(right.schema, input=left.schema.input, observation=replace(observation, input=left.schema.input))
    dispatch = composition_kernels() if kernels is None else kernels.copy()
    if kernels is None and planner is not None:
        dispatch = planner.kernels.extend(dispatch)
    if dispatch.operation != COMPOSE or dispatch.stage != STAGE:
        raise ContractError("Kernel registry does not implement composition.")

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        from naughtynodes.machine.preparation import select_binary

        _, _, selected = select_binary(
            left,
            right,
            dispatch,
            Planner() if planner is None else planner,
            default_checkers() if checkers is None else checkers,
            evaluation,
        )
        body = selected()
        return evaluation.snapshot(MachineIR.from_relation(body.relation))

    call = Call(
        left.context,
        OperationContract(COMPOSE, (STAGE, STAGE), STAGE),
        (left.reference, right.reference),
        execute,
        lambda value: validate_snapshot(value, left.context, schema),
        observation=schema.observation,
    )
    return MachineIR(Ref.deferred(call), schema)


def materialize_transducer(source: MachineIR, evaluation: Evaluation) -> TransducerRelation:
    from naughtynodes._native import materialize_transducer as native_materialize_transducer

    relation = evaluation.snapshot(source).body.relation
    if not isinstance(relation, TransducerRelation):
        raise MissingImplementation("Subsequential materialization requires a native transducer relation.")
    with native_errors(evaluation):
        result = native_materialize_transducer(relation.storage, limits(evaluation))
    charge(evaluation, result.usage)
    if result.storage.identity != relation.storage.identity:
        # Construction includes the completed residents as well as temporary work.
        # Mark both control and output storage paid before exposing the new IR.
        for resident in result.storage.residents():
            observe(evaluation, resident.identity, states=0, transitions=0, bytes=0)
    materialized = TransducerRelation(source.schema, relation.output_symbols, result.storage)
    evaluation.snapshot(MachineIR.from_relation(materialized))
    return materialized
