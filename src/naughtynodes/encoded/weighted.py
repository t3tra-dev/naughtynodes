"""Exact natural-weight CSR layout and path aggregation, independent of Machine representations."""

from naughtynodes._native import NaturalTable
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, from_integer, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.weights import NATURAL_RESULT, natural_weight_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT

__all__ = ["LAYOUT", "STORAGE", "WEIGHT", "weight", "weight_kernels"]

WEIGHT = DefinitionKey("naughtynodes.encoded", "weight")


LAYOUT = DefinitionKey("naughtynodes.encoded", "natural-weight-csr")


def _validate_natural(binding: LayoutBinding, table: NaturalTable) -> None:
    schema, output = binding
    if (
        output is not None
        or schema != natural_weight_schema(schema.input)
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
    ):
        raise ContractError("Natural-weight layout requires matching domain and path-aggregation semantics.")


STORAGE = StorageContract(
    LAYOUT,
    NaturalTable,
    _validate_natural,
    lambda table: (Resident(("native", table.identity), table.state_count, table.transition_count, table.byte_count),),
    Ownership.SHARED_NATIVE,
)


def weight_kernels() -> Kernels[EncodedBody, tuple[int, ...], int]:
    registry = Kernels[EncodedBody, tuple[int, ...], int](WEIGHT, STAGE, result=NATURAL_RESULT, inputs=INDEX_WORD_INPUT)

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> int:
        body = snapshot.body
        assert isinstance(body.data, NaturalTable)
        size = body.schema.input.context.domain_size(body.schema.input)
        assert size is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < size:
                message = "Weighted input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        with native_errors(evaluation):
            result = body.data.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return from_integer(result.weight)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "natural-csr-weight"),
            lambda snapshot: snapshot.body.storage.contract is STORAGE,
            run,
        )
    )
    return registry


def weight(
    source: EncodedIR,
    word: tuple[int, ...],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    kernels: Kernels[EncodedBody, tuple[int, ...], int] | None = None,
) -> int:
    evaluation = Evaluation.request(budget, evaluation)
    dispatch = weight_kernels() if kernels is None else kernels
    if dispatch.operation != WEIGHT:
        raise ContractError("Kernel registry does not implement encoded path weights.")
    return dispatch.run(source, word, evaluation)
