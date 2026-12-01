"""Encoded payloads carry their layout contract, without depending on MachineIR."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from naughtynodes._native import (
    TransducerTable,
)
from naughtynodes.algebra.output_monoids import word_type
from naughtynodes.encoded.repr import EncodedBody, LayoutBinding
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.words import subsequential_schema

SUBSEQUENTIAL_TABLE = DefinitionKey("naughtynodes.encoded", "subsequential-csr")


def _validate_subsequential(binding: LayoutBinding, data: TransducerTable) -> None:
    schema, output_symbols = binding
    if (
        output_symbols is None
        or schema != subsequential_schema(schema.input, output_symbols)
        or schema.output != word_type(output_symbols)
        or data.context_id != schema.input.context.identity
        or data.domain_id != schema.input.identity
        or data.output_domain_id != output_symbols.identity
    ):
        raise ContractError("The subsequential CSR layout requires matching word-output semantics.")


SUBSEQUENTIAL_STORAGE = StorageContract(
    SUBSEQUENTIAL_TABLE,
    TransducerTable,
    _validate_subsequential,
    lambda table: (Resident(("native", table.identity), table.state_count, table.transition_count, table.byte_count),),
    Ownership.SHARED_NATIVE,
)


@dataclass(frozen=True, slots=True)
class RelabelledTable:
    """Explicit per-symbol input map and output observer over an owned finite table."""

    inner: EncodedBody
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    identity: UUID = field(default_factory=uuid4, init=False, compare=False)


RELABELLED_LAYOUT = DefinitionKey("naughtynodes.encoded", "relabelled-subsequential")


def _validate_relabelled(binding: LayoutBinding, payload: RelabelledTable) -> None:
    schema, output = binding
    inner = payload.inner
    if (
        output is None
        or inner.output_symbols is None
        or inner.storage.contract is not SUBSEQUENTIAL_STORAGE
        or schema != subsequential_schema(schema.input, output)
        or inner.schema.input.context is not schema.input.context
    ):
        raise ContractError("A step relabelling requires finite subsequential semantics in one context.")
    context = schema.input.context
    sizes = (
        (payload.inputs, context.domain_size(schema.input), context.domain_size(inner.schema.input)),
        (payload.outputs, context.domain_size(inner.output_symbols), context.domain_size(output)),
    )
    for mapping, source_size, target_size in sizes:
        if (
            type(mapping) is not tuple
            or source_size is None
            or target_size is None
            or len(mapping) != source_size
            or any(type(value) is not int or not 0 <= value < target_size for value in mapping)
        ):
            raise ContractError("A step relabelling must map every symbol into its declared destination domain.")


RELABELLED_STORAGE = StorageContract(
    RELABELLED_LAYOUT,
    RelabelledTable,
    _validate_relabelled,
    lambda payload: (Resident(payload.identity, bytes=64 + 8 * (len(payload.inputs) + len(payload.outputs))),),
    children=lambda payload: (payload.inner.storage,),
)
