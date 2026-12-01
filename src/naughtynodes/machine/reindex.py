"""Finite Machine symbol adapters and verified pullback of comparison preparations."""

from collections.abc import Callable

from naughtynodes._native import AcceptorDraft, AcceptorStorage, StateHandle, TransducerStorage
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.semantics import (
    AdaptedInput,
    Correspondence,
    InputCorrespondence,
    SemanticBinding,
    SemanticMapping,
    SymbolPermutation,
)
from naughtynodes.machine.operations import materialize, materialize_transducer
from naughtynodes.machine.repr import (
    STAGE,
    FiniteRelation,
    MachineBody,
    MachineIR,
    TransducerRelation,
    validate_snapshot,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION, subsequential_schema

INPUT, OUTPUT, RESTORE = (
    DefinitionKey("naughtynodes.reindex", name) for name in ("index-input", "index-output", "index-observer")
)
LANGUAGE_CONTRACT = OptimizationContract(
    DefinitionKey("naughtynodes.machine", "reindex-language"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), input_map=INPUT),
    materializes=True,
)
WORD_CONTRACT = OptimizationContract(
    DefinitionKey("naughtynodes.machine", "reindex-words"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping(
        frozenset({WORD_FUNCTION}), input_map=INPUT, result_map=OUTPUT, result_observer=RESTORE
    ),
    materializes=True,
)


def identity(domain: Type[object], evaluation: Evaluation) -> SymbolPermutation:
    size = domain.context.domain_size(domain)
    if size is None:
        raise MissingImplementation("Finite symbol bijections require an enumerated domain.")
    evaluation.consume(operations=2 * size, bytes=24 * size)
    return SymbolPermutation(tuple(range(size)))


def reindex(
    source: MachineIR,
    *,
    input_domain: Type[object],
    inputs: SymbolPermutation,
    output_domain: Type[object] | None = None,
    outputs: SymbolPermutation | None = None,
) -> MachineIR:
    origin = source.observation
    if origin is None or origin.meaning not in (LANGUAGE, WORD_FUNCTION):
        raise MissingImplementation("Finite reindexing implements Boolean and subsequential observations.")
    word = origin.meaning == WORD_FUNCTION
    if word != (output_domain is not None and outputs is not None):
        raise ContractError("Word reindexing needs both input and output bijections.")
    if not word and (output_domain is not None or outputs is not None):
        raise ContractError("Boolean reindexing has no output symbol map.")
    contract = WORD_CONTRACT if word else LANGUAGE_CONTRACT
    schema = (
        acceptor_schema(input_domain) if output_domain is None else subsequential_schema(input_domain, output_domain)
    )
    destination = schema.observation
    assert destination is not None

    def prepare(value: object, evaluation: Evaluation) -> AdaptedInput:
        indices = inputs.word(value, evaluation)
        if indices is None:
            raise ContractError("An input word cannot be semantic rejection.")
        return AdaptedInput(indices)

    def forward(value: object, _trace: object, evaluation: Evaluation) -> object:
        assert outputs is not None
        return outputs.word(value, evaluation)

    def backward(value: object, _trace: object, evaluation: Evaluation) -> object:
        assert outputs is not None
        return outputs.inverse(evaluation).word(value, evaluation)

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        inputs.validate(source.schema.input, input_domain, evaluation)
        if outputs is not None:
            assert output_domain is not None
            outputs.validate(symbols_of(source.schema.output), output_domain, evaluation)
        table: AcceptorStorage | TransducerStorage
        if word:
            transducer = materialize_transducer(source, evaluation).storage
            assert isinstance(transducer, TransducerStorage)
            table = transducer
        else:
            table = materialize(source, evaluation)
        draft = AcceptorDraft(source.context.native, input_domain.identity)
        try:
            states: list[StateHandle] = []
            for _ in range(table.state_count):
                evaluation.consume(states=1, bytes=32)
                states.append(draft.state())
            draft.set_initial(states[table.initial])
            emissions: list[tuple[int, ...]] = []
            finals: list[tuple[int, ...]] = []
            for q, state in enumerate(states):
                evaluation.consume(operations=1)
                if isinstance(table, TransducerStorage):
                    assert outputs is not None
                    with native_errors(evaluation):
                        terminal = table.terminal(q, limits(evaluation))
                    charge(evaluation, terminal.usage)
                    suffix = None if terminal.output is None else outputs.word(tuple(terminal.output), evaluation)
                    finals.append(() if suffix is None else suffix)
                    if suffix is not None:
                        draft.set_final(state)
                    for label, mapped in enumerate(inputs.images):
                        with native_errors(evaluation):
                            step = table.step(q, label, limits(evaluation))
                        charge(evaluation, step.usage)
                        if step.output is not None:
                            emission = outputs.word(tuple(step.output), evaluation)
                            assert emission is not None
                            evaluation.consume(transitions=1, bytes=24)
                            draft.transition(state, draft.symbol(mapped), states[step.state])
                            emissions.append(emission)
                else:
                    if FiniteRelation(source.schema, table).accepting(q, evaluation):
                        draft.set_final(state)
                    with native_errors(evaluation):
                        edges = table.expand(q, limits(evaluation))
                    charge(evaluation, edges.usage)
                    for edge in edges.transitions:
                        evaluation.consume(transitions=1, bytes=24)
                        label = None if edge.input is None else draft.symbol(inputs.images[edge.input])
                        draft.transition(state, label, states[edge.target])
            control = draft.finish()
            if output_domain is None:
                result = MachineIR.from_storage(input_domain, control)
            else:
                result = MachineIR.from_relation(
                    TransducerRelation(
                        schema, output_domain, TransducerStorage(control, output_domain.identity, emissions, finals)
                    )
                )
            return evaluation.snapshot(result)
        finally:
            draft.close()

    # Forward correspondences carry explicit permutations; the observer applies
    # their inverse. Comparison adapters never guess inverses of callbacks.
    return MachineIR(
        Ref.deferred(
            Call(
                source.context,
                contract,
                (source.reference,),
                execute,
                lambda s: validate_snapshot(s, source.context, schema),
                observation=destination,
                input_mapping=InputCorrespondence(
                    INPUT,
                    origin.input,
                    destination.input,
                    prepare,
                    permutation=inputs,
                    accepts=INDEX_WORD_INPUT,
                    produces=INDEX_WORD_INPUT,
                ),
                result_mapping=None
                if not word
                else Correspondence(
                    OUTPUT,
                    origin.result,
                    destination.result,
                    forward,
                    result=INDEX_WORD_RESULT,
                    permutation=outputs,
                    accepts=INDEX_WORD_RESULT.definition,
                ),
                result_observer=None
                if not word
                else Correspondence(
                    RESTORE,
                    destination.result,
                    origin.result,
                    backward,
                    result=INDEX_WORD_RESULT,
                    accepts=INDEX_WORD_RESULT.definition,
                ),
            )
        ),
        schema,
    )


def comparison_adapter(
    source: MachineIR,
    bindings: tuple[SemanticBinding, ...],
    evaluation: Evaluation,
) -> Callable[[MachineIR, Evaluation], MachineIR]:
    origin = source.observation
    if origin is None or origin.meaning not in (LANGUAGE, WORD_FUNCTION):
        raise MissingImplementation("No finite comparison adapter for this observation.")
    current = origin
    inputs = identity(origin.input, evaluation)
    outputs = identity(symbols_of(origin.result), evaluation) if origin.meaning == WORD_FUNCTION else None
    for binding in bindings:
        evaluation.consume(operations=1)
        if not binding.executable or binding.source != current or binding.query is not None:
            raise MissingImplementation("Comparison needs a connected path of word bijections.")
        if binding.inputs is not None:
            permutation = binding.inputs.permutation
            if permutation is None:
                raise MissingImplementation("Input correspondence has no explicit finite symbol bijection.")
            permutation.validate(binding.source.input, binding.target.input, evaluation)
            inputs = inputs.then(permutation, evaluation)
        if binding.results is not None:
            permutation = binding.results.permutation
            if outputs is None or permutation is None:
                raise MissingImplementation("Result correspondence has no explicit word-symbol bijection.")
            permutation.validate(symbols_of(binding.source.result), symbols_of(binding.target.result), evaluation)
            outputs = outputs.then(permutation, evaluation)
        elif binding.observer is not None:
            raise MissingImplementation("A result observer without a forward bijection cannot transport comparisons.")
        current = binding.target
    inverse_input = inputs.inverse(evaluation)
    inverse_output = None if outputs is None else outputs.inverse(evaluation)

    def restore(target: MachineIR, request: Evaluation) -> MachineIR:
        if target.observation != current:
            raise ContractError("Comparison target does not match the validated correspondence path.")
        result = reindex(
            target,
            input_domain=origin.input,
            inputs=inverse_input,
            output_domain=None if outputs is None else symbols_of(origin.result),
            outputs=inverse_output,
        )
        request.snapshot(result)
        return result

    return restore
