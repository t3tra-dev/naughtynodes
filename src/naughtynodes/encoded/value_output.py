"""Native scalar-value programs and word results; no Machine expressions cross this boundary."""

from dataclasses import dataclass

from naughtynodes._native import Integer, ValueOutputTable
from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.encoded.scalar import bindings, domain_types
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.native import charge, from_integer, limits, native_errors, to_integer
from naughtynodes.foundation.semantics import ResultContract
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.words import INDEX_WORD_INPUT, register_output_schema, scalar_word_result
from naughtynodes.transition import Selection

LAYOUT = DefinitionKey("naughtynodes.encoded", "register-value-output")


@dataclass(frozen=True, slots=True)
class ValueLayout:
    table: ValueOutputTable


def _validate(binding: LayoutBinding, payload: ValueLayout) -> None:
    schema, output = binding
    table = payload.table
    if output is None:
        raise ContractError("Value layout requires an output domain.")
    bindings(schema, table.program, output)
    if (
        schema
        != register_output_schema(
            schema.input, schema.config.parameters, Selection.PRIORITY if table.priority else Selection.UNIQUE, output
        )
        or schema.output != word_type(output)
        or table.domain_id != schema.input.identity
        or table.context_id != schema.input.context.identity
        or table.output_kind != 2 + domain_types(schema, output).index(output)
    ):
        raise ContractError("Value output layout does not match its fields, domain or observation.")


STORAGE = StorageContract(
    LAYOUT,
    ValueLayout,
    _validate,
    lambda p: (
        Resident(("native", p.table.identity), p.table.location_count, p.table.transition_count, p.table.byte_count),
    ),
    Ownership.SHARED_NATIVE,
)


def register(result: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None]) -> None:
    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        payload = snapshot.body.data
        assert isinstance(payload, ValueLayout)
        encoding = bindings(snapshot.body.schema, payload.table.program, snapshot.body.output_symbols)[0]
        encoded: list[Integer] = []
        for position, value in enumerate(word):
            evaluation.consume(operations=1)
            if not encoding.contains(value):
                message = "Value transducer input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
            evaluation.consume(bytes=24 + 4 * max(1, (value.bit_length() + 31) // 32))
            encoded.append(to_integer(value, evaluation))
        with native_errors(evaluation, snapshot.body.source_map):
            completed = payload.table.run(encoded, limits(evaluation))
        charge(evaluation, completed.usage)
        if completed.output is None:
            return None
        output: list[int] = []
        for item in completed.output:
            evaluation.consume(operations=1 + len(item.limbs), bytes=8 + 4 * len(item.limbs))
            output.append(from_integer(item))
        return tuple(output)

    result.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "register-value-transduction"),
            lambda s: s.body.layout == LAYOUT and s.body.storage.contract is STORAGE,
            run,
        )
    )


def result_contract(snapshot: Snapshot[EncodedBody], evaluation: Evaluation) -> ResultContract:
    payload = snapshot.body.data
    if not isinstance(payload, ValueLayout) or snapshot.body.storage.contract is not STORAGE:
        raise ContractError("Scalar output validation requires the owned value layout.")
    encodings = bindings(snapshot.body.schema, payload.table.program, snapshot.body.output_symbols)
    return scalar_word_result(encodings[payload.table.output_kind - 2], evaluation)


def kernels() -> Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None]:
    result = Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None](
        DefinitionKey("naughtynodes.encoded", "transduce-values"),
        STAGE,
        result=result_contract,
        inputs=INDEX_WORD_INPUT,
    )
    register(result)
    return result
