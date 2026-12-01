"""Natural weighted-word native layout and stage-local execution kernels."""

from naughtynodes._native import Integer, WeightedOutputArc, WeightedOutputTable, WeightedOutputView, WordWeight
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, array_values, index_value, object_fields
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.native import charge, from_integer, limits, native_errors, to_integer, validate_word
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.weights import WEIGHTED_RESULT, WeightedOutputs, weighted_output_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema

LAYOUT = DefinitionKey("naughtynodes.encoded", "natural-word-output")
VIEW_LAYOUT = DefinitionKey("naughtynodes.encoded", "natural-word-output-view")
TRANSDUCE = DefinitionKey("naughtynodes.encoded", "weighted-transduce")


class WeightedViewConfig:
    """Request-local tuples of native factor state IDs, independent of Machine configs."""


def view_schema(domain: Type[object], output: Type[object]) -> MachineSchema:
    config = domain.context.intern_type(VIEW_LAYOUT, WeightedViewConfig, parameters=(domain, output))
    return weighted_output_schema(domain, output, config=config)


def _validate(binding: LayoutBinding, table: WeightedOutputTable | WeightedOutputView) -> None:
    schema, output = binding
    if (
        output is None
        or schema
        != (
            view_schema(schema.input, output)
            if isinstance(table, WeightedOutputView)
            else weighted_output_schema(schema.input, output)
        )
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
        or table.output_domain_id != output.identity
    ):
        raise ContractError("Weighted output layout requires matching domains and observation semantics.")


STORAGE = StorageContract(
    LAYOUT,
    WeightedOutputTable,
    _validate,
    lambda table: (Resident(("native", table.identity), table.state_count, table.transition_count, table.byte_count),),
    Ownership.SHARED_NATIVE,
)

VIEW_STORAGE = StorageContract(
    VIEW_LAYOUT,
    WeightedOutputView,
    _validate,
    lambda view: (
        Resident(("native", view.identity), bytes=view.byte_count),
        *(Resident(("native", t.identity), t.state_count, t.transition_count, t.byte_count) for t in view.factors),
    ),
    Ownership.SHARED_NATIVE,
)


def kernels() -> Kernels[EncodedBody, tuple[int, ...], WeightedOutputs]:
    registry = Kernels[EncodedBody, tuple[int, ...], WeightedOutputs](
        TRANSDUCE, STAGE, result=WEIGHTED_RESULT, inputs=INDEX_WORD_INPUT
    )

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> WeightedOutputs:
        table = snapshot.body.data
        assert isinstance(table, (WeightedOutputTable, WeightedOutputView))
        output = snapshot.body.output_symbols
        assert output is not None
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = table.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        entries: list[tuple[tuple[int, ...], int]] = []
        for entry in result.outputs:
            evaluation.consume(operations=1 + len(entry.output) + len(entry.weight.limbs))
            entries.append((tuple(entry.output), from_integer(entry.weight)))
        return WeightedOutputs(output, tuple(entries))

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "weighted-word-output"),
            lambda snapshot: (
                snapshot.body.layout == LAYOUT
                and isinstance(snapshot.body.data, WeightedOutputTable)
                and snapshot.body.storage.contract is STORAGE
            ),
            run,
        )
    )
    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "weighted-output-view"),
            lambda snapshot: (
                snapshot.body.layout == VIEW_LAYOUT
                and isinstance(snapshot.body.data, WeightedOutputView)
                and snapshot.body.storage.contract is VIEW_STORAGE
            ),
            run,
        )
    )
    return registry


def _schema(
    domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext
) -> MachineSchema:
    evaluation = archive.evaluation
    record = object_fields(model, {"weights", "epsilon", "terminal"})
    evaluation.consume(operations=1)
    if (
        output is None
        or record["weights"] != "natural"
        or record["epsilon"] is not False
        or record["terminal"] != "finite-word-weights"
    ):
        raise ContractError("Weighted output artifacts require epsilon-free natural weights and terminal emissions.")
    return weighted_output_schema(domain, output)


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    table = body.data
    if not isinstance(table, WeightedOutputTable):
        raise ContractError("Weighted output codec requires native output storage.")
    evaluation.consume(operations=table.state_count + table.transition_count, bytes=table.byte_count)

    def weight(value: Integer) -> str:
        evaluation.consume(operations=1 + len(value.limbs))
        return hex(from_integer(value))

    return {
        "initial": table.initial,
        "rows": [[[arc.input, arc.target, arc.output, weight(arc.weight)] for arc in row] for row in table.rows],
        "finals": [[[final.output, weight(final.weight)] for final in row] for row in table.finals],
    }


def _decode(binding: LayoutBinding, payload: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, output = binding
    assert output is not None
    record = object_fields(payload, {"initial", "rows", "finals"})
    rows, finals = array_values(record["rows"]), array_values(record["finals"])
    if not rows or len(rows) >= 1 << 32 or len(rows) != len(finals):
        raise ContractError("Weighted output artifact has invalid control dimensions.")
    width, output_width = schema.input.context.domain_size(schema.input), output.context.domain_size(output)
    assert width is not None and output_width is not None
    symbols = integer_bytes = count = 0

    def word(raw: object) -> list[int]:
        nonlocal symbols
        parts = array_values(raw)
        result: list[int] = []
        for part in parts:
            evaluation.consume(operations=1, bytes=4)
            result.append(index_value(part, output_width - 1))
        symbols += len(result)
        return result

    def weight(raw: object) -> Integer:
        nonlocal integer_bytes
        if type(raw) is not str:
            raise ContractError("Natural weights require hexadecimal strings.")
        evaluation.consume(operations=len(raw) + 1, bytes=(len(raw) + 1) // 2)
        try:
            value = int(raw, 16)
        except ValueError as error:
            raise ContractError("Invalid natural weight.") from error
        if value < 0 or hex(value) != raw:
            raise ContractError("Natural weights require nonnegative canonical hexadecimal strings.")
        integer_bytes += 4 * ((value.bit_length() + 31) // 32)
        return to_integer(value, evaluation)

    decoded: list[list[WeightedOutputArc]] = []
    for row in rows:
        evaluation.consume(operations=1, bytes=24)
        arcs: list[WeightedOutputArc] = []
        for entry in array_values(row):
            evaluation.consume(operations=1, bytes=40)
            fields = array_values(entry)
            if len(fields) != 4:
                raise ContractError("Weighted arcs require input, target, output and weight.")
            arcs.append(
                WeightedOutputArc(
                    index_value(fields[0], width - 1),
                    index_value(fields[1], len(rows) - 1),
                    word(fields[2]),
                    weight(fields[3]),
                )
            )
        count += len(arcs)
        if count >= 1 << 32:
            raise ContractError("Weighted output artifact exceeds native edge capacity.")
        evaluation.consume(operations=len(arcs) * max(1, len(arcs).bit_length()))
        decoded.append(arcs)
    terminals: list[list[WordWeight]] = []
    terminal_count = 0
    for row in finals:
        evaluation.consume(operations=1, bytes=24)
        alternatives: list[WordWeight] = []
        for entry in array_values(row):
            evaluation.consume(operations=1, bytes=32)
            fields = array_values(entry)
            if len(fields) != 2:
                raise ContractError("Weighted terminals require output and weight.")
            alternatives.append(WordWeight(word(fields[0]), weight(fields[1])))
            terminal_count += 1
        terminals.append(alternatives)
    evaluation.ensure_available(
        states=len(rows),
        transitions=count,
        bytes=WeightedOutputTable.storage_size(len(rows), count, terminal_count, symbols, integer_bytes),
    )
    table = WeightedOutputTable(
        schema.input.context.native,
        schema.input.identity,
        output.identity,
        index_value(record["initial"], len(rows) - 1),
        decoded,
        terminals,
    )
    owner = STORAGE.publish(binding, table, trusted_native=True)
    return EncodedBody(owner)


CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "natural-word-output"),
    LAYOUT,
    _schema,
    _encode,
    _decode,
    describe=lambda _body, _evaluation: {"weights": "natural", "epsilon": False, "terminal": "finite-word-weights"},
)
