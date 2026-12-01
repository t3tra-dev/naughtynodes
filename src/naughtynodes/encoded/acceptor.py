"""Encoded payloads carry their layout contract, without depending on MachineIR."""

from __future__ import annotations

from naughtynodes._native import (
    AcceptorTable,
)
from naughtynodes.encoded.repr import LayoutBinding
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.acceptance import acceptor_schema

FINITE_TABLE = DefinitionKey("naughtynodes.encoded", "finite-csr")


def _validate_finite(binding: LayoutBinding, data: AcceptorTable) -> None:
    schema, output_symbols = binding
    if schema != acceptor_schema(schema.input) or output_symbols is not None:
        raise ContractError("The finite CSR layout requires Boolean acceptor semantics.")
    if data.context_id != schema.input.context.identity or data.domain_id != schema.input.identity:
        raise ContractError("Encoded table belongs to another context or input domain.")


FINITE_STORAGE = StorageContract(
    FINITE_TABLE,
    AcceptorTable,
    _validate_finite,
    lambda table: (Resident(("native", table.identity), table.state_count, table.transition_count, table.byte_count),),
    Ownership.SHARED_NATIVE,
)
