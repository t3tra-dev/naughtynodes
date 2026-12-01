"""Example executable correspondence: semantic symbols become reversed numeric alphabets."""

from typing import cast

from naughtynodes._native import TransducerStorage, TransducerTable, encode_transducer
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.transducer import (
    RELABELLED_LAYOUT,
    RELABELLED_STORAGE,
    SUBSEQUENTIAL_STORAGE,
    SUBSEQUENTIAL_TABLE,
    RelabelledTable,
)
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.native import charge, limits, native_errors, observe
from naughtynodes.foundation.semantics import AdaptedInput, Correspondence, InputCorrespondence, SemanticMapping
from naughtynodes.machine.operations import materialize_transducer
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.semantics.words import (
    INDEX_WORD_INPUT,
    INDEX_WORD_RESULT,
    SYMBOL_WORD_INPUT,
    SYMBOL_WORD_RESULT,
    WORD_FUNCTION,
    subsequential_schema,
)

INPUTS, OUTPUTS, OBSERVER = (DefinitionKey("naughtynodes.reindex", name) for name in ("inputs", "outputs", "observe"))
CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.reindexed-transducer"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping(frozenset({WORD_FUNCTION}), input_map=INPUTS, result_map=OUTPUTS, result_observer=OBSERVER),
    materializes=True,
)
STEP_CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.reindexed-word-steps"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(WORD_FUNCTION),
    materializes=True,
)


def _word(value: object) -> tuple[object, ...]:
    if not isinstance(value, tuple):
        raise ContractError("A word correspondence requires a tuple.")
    return cast(tuple[object, ...], value)


def lower(source: MachineIR) -> EncodedIR:
    origin = source.observation
    inputs = source.context.domain_values(source.schema.input)
    if origin is None or origin.meaning != WORD_FUNCTION or inputs is None:
        raise MissingImplementation("Reindexing requires finite subsequential symbol semantics.")
    # The output domain is a parameter of the word type, supplied by the relation
    # when evaluated. Metadata is available through the facade's type declaration.
    output_domain = symbols_of(source.schema.output)
    outputs = source.context.domain_values(output_domain)
    if outputs is None:
        raise MissingImplementation("Reindexing requires an explicit output alphabet.")
    input_domain = FiniteSymbols(range(len(inputs)), context=source.context)
    destination_outputs = FiniteSymbols(range(len(outputs)), context=source.context)
    schema = subsequential_schema(input_domain.type, destination_outputs.type)
    assert schema.observation is not None

    def encode(value: object, domain: Type[object], evaluation: Evaluation) -> tuple[int, ...]:
        size = domain.context.domain_size(domain)
        assert size is not None
        result: list[int] = []
        for symbol in _word(value):
            evaluation.consume(operations=1)
            index = domain.context.domain_index(domain, symbol)
            if index is None:
                raise ContractError("Word contains a symbol outside its declared domain.")
            evaluation.consume(bytes=8)
            result.append(size - 1 - index)
        return tuple(result)

    def decode(value: object, evaluation: Evaluation) -> object:
        if value is None:
            return None
        result: list[object] = []
        for index in _word(value):
            evaluation.consume(operations=1)
            if type(index) is not int or not 0 <= index < len(outputs):
                raise ContractError("Invalid reindexed output symbol.")
            evaluation.consume(bytes=8)
            result.append(outputs[len(outputs) - 1 - index])
        return tuple(result)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        relation = materialize_transducer(source, evaluation)
        assert isinstance(relation.storage, TransducerStorage)
        with native_errors(evaluation):
            encoded = encode_transducer(relation.storage, limits(evaluation))
        charge(evaluation, encoded.usage)
        table = encoded.table
        observe(
            evaluation,
            table.identity,
            states=table.state_count,
            transitions=table.transition_count,
            bytes=table.byte_count,
        )
        offsets, targets, labels = table.offsets, table.targets, table.inputs
        starts, emissions = table.emission_offsets, table.emissions
        evaluation.consume(operations=table.state_count + table.transition_count + len(emissions))
        new_targets: list[int] = []
        new_labels: list[int] = []
        new_emissions: list[int] = []
        new_starts = [0]
        for state in range(table.state_count):
            for edge in reversed(range(offsets[state], offsets[state + 1])):
                new_targets.append(targets[edge])
                new_labels.append(len(inputs) - 1 - labels[edge])
                new_emissions.extend(len(outputs) - 1 - symbol for symbol in emissions[starts[edge] : starts[edge + 1]])
                new_starts.append(len(new_emissions))
        result = TransducerTable(
            source.context.native,
            input_domain.type.identity,
            destination_outputs.type.identity,
            table.initial,
            offsets,
            new_targets,
            new_labels,
            table.finals,
            new_starts,
            new_emissions,
            table.final_offsets,
            [len(outputs) - 1 - symbol for symbol in table.final_outputs],
        )
        owner = SUBSEQUENTIAL_STORAGE.publish((schema, destination_outputs.type), result, trusted_native=True)
        owner.observe(evaluation)
        return evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))

    binding = CONTRACT.semantic_mapping.bind(
        origin,
        schema.observation,
        inputs=InputCorrespondence(
            INPUTS,
            origin.input,
            schema.input,
            lambda word, e: AdaptedInput(encode(word, origin.input, e)),
            accepts=SYMBOL_WORD_INPUT,
            produces=INDEX_WORD_INPUT,
        ),
        results=Correspondence(
            OUTPUTS,
            origin.result,
            schema.observation.result,
            lambda word, _trace, e: None if word is None else encode(word, output_domain, e),
            result=INDEX_WORD_RESULT,
            accepts=SYMBOL_WORD_RESULT.definition,
        ),
        observer=Correspondence(
            OBSERVER,
            schema.observation.result,
            origin.result,
            lambda value, _trace, e: decode(value, e),
            result=SYMBOL_WORD_RESULT,
            accepts=INDEX_WORD_RESULT.definition,
        ),
    )
    return EncodedIR.plan(source, CONTRACT, execute, schema=schema, layout=SUBSEQUENTIAL_TABLE, binding=binding)


def lower_steps(source: MachineIR) -> EncodedIR:
    """Explicit one-symbol adapter; batch correspondences alone do not define word steps."""
    inner = lower(source)
    output = symbols_of(source.schema.output)
    schema = subsequential_schema(source.schema.input, output)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        body = evaluation.snapshot(inner).body
        input_size, output_size = source.context.domain_size(schema.input), source.context.domain_size(output)
        assert input_size is not None and output_size is not None
        evaluation.consume(operations=input_size + output_size, bytes=64 + 8 * (input_size + output_size))
        payload = RelabelledTable(body, tuple(reversed(range(input_size))), tuple(reversed(range(output_size))))
        owner = RELABELLED_STORAGE.publish((schema, output), payload)
        owner.observe(evaluation)
        return evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))

    return EncodedIR.plan(
        source, STEP_CONTRACT, execute, schema=schema, layout=RELABELLED_LAYOUT, preparations=(inner.reference,)
    )
