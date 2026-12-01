"""Encoded config field program: immutable native storage and its acceptance kernel."""

from types import MappingProxyType

from naughtynodes._native import RegisterSelection, RegisterTable
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import EncodedBody, LayoutBinding
from naughtynodes.encoded.scalar import bindings
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.acceptance import register_schema
from naughtynodes.transition import Selection

LAYOUT = DefinitionKey("naughtynodes.encoded", "register-config-csr")


SELECTIONS = MappingProxyType(
    {
        Selection.EXISTENTIAL: RegisterSelection.EXISTENTIAL,
        Selection.PRIORITY: RegisterSelection.PRIORITY,
        Selection.UNIQUE: RegisterSelection.UNIQUE,
    }
)


def _validate_registers(binding: LayoutBinding, table: RegisterTable) -> None:
    schema, output = binding
    if (
        output is not None
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
        or not any(
            schema == register_schema(schema.input, table.field_count, key, fields=schema.config.parameters)
            and table.selection == value
            for key, value in SELECTIONS.items()
        )
    ):
        raise ContractError("Register layout requires matching config fields, selection, and input semantics.")

    bindings(schema, table.program)


STORAGE = StorageContract(
    LAYOUT,
    RegisterTable,
    _validate_registers,
    lambda table: (
        Resident(("native", table.identity), table.location_count, table.transition_count, table.byte_count),
    ),
    Ownership.SHARED_NATIVE,
)


def register(registry: Kernels[EncodedBody, tuple[int, ...], bool]) -> None:
    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        body = snapshot.body
        assert isinstance(body.data, RegisterTable)
        size = body.schema.input.context.domain_size(body.schema.input)
        assert size is not None
        for position, label in enumerate(word):
            evaluation.consume(operations=1)
            if type(label) is not int or not 0 <= label < size:
                message = "Register input is outside the event domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        with native_errors(evaluation, snapshot.body.source_map):
            result = body.data.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return result.accepted

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "register-accepts"),
            lambda snapshot: snapshot.body.storage.contract is STORAGE,
            run,
        )
    )
