"""One Encoded-stage layout, its native owner, executable capability, checks and kernel."""

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Verdict,
)
from naughtynodes.semantics.acceptance import acceptor_schema
from nn_native_demo._dense import DenseTable
from nn_native_demo.native import run

LAYOUT = DefinitionKey("nn_native_demo", "dense-dfa")


def _validate(binding: LayoutBinding, table: DenseTable) -> None:
    schema, output = binding
    if (
        output is not None
        or schema != acceptor_schema(schema.input)
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
        or table.width != schema.input.context.domain_size(schema.input)
    ):
        raise ContractError("Dense storage does not match its finite Boolean semantics or symbol domain.")


STORAGE = StorageContract(
    LAYOUT,
    DenseTable,
    _validate,
    lambda table: (
        Resident(("nn_native_demo", table.identity), table.state_count, table.transition_count, table.byte_count),
    ),
    Ownership.SHARED_NATIVE,
)


def _resolve(snapshot: Snapshot[object]) -> DenseTable | None:
    body = snapshot.body
    return (
        body.data
        if isinstance(body, EncodedBody) and body.layout == LAYOUT and isinstance(body.data, DenseTable)
        else None
    )


DENSE_LOOKUP = Capability(DefinitionKey("nn_native_demo", "dense-lookup"), _resolve)


def install_checkers(registry: Checkers) -> None:
    for property_ in (Deterministic, FiniteControl, FiniteConfigurations):
        key = DefinitionKey("nn_native_demo", property_.definition.name)
        if not registry.contains(key):
            registry.register(
                Checker(
                    key,
                    property_,
                    STAGE,
                    lambda _s, _e: Assessment(Verdict.PROVEN),
                    supports=lambda snapshot: _resolve(snapshot) is not None,
                ),
                trusted=True,
            )


def install_kernel(registry: Kernels[EncodedBody, tuple[int, ...], bool]) -> None:
    def execute(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        return run(DENSE_LOOKUP.require(snapshot), word, evaluation)

    registry.register(
        Kernel(
            DefinitionKey("nn_native_demo", "accepts"),
            lambda snapshot: _resolve(snapshot) is not None,
            execute,
            capabilities=(DENSE_LOOKUP,),
        )
    )
