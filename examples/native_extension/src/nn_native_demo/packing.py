"""A same-Encoded-stage preparation from CSR to a dense deterministic layout."""

from functools import partial

from naughtynodes._native import AcceptorTable
from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.acceptor import FINITE_TABLE
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR, validate_snapshot
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.properties import (
    Checkers,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Passes,
    Transformation,
    default_checkers,
)
from naughtynodes.semantics.acceptance import LANGUAGE
from nn_native_demo._dense import DenseTable
from nn_native_demo.layout import DENSE_LOOKUP, LAYOUT, STORAGE, install_checkers

PACK = OptimizationContract(
    DefinitionKey("nn_native_demo", "pack-dense"),
    (STAGE,),
    STAGE,
    preserves=frozenset({Deterministic.definition, FiniteControl.definition, FiniteConfigurations.definition}),
    effects=frozenset({DefinitionKey("naughtynodes.encoded", "layout")}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


def _pack(snapshot: Snapshot[EncodedBody], evaluation: Evaluation) -> Snapshot[EncodedBody]:
    body = snapshot.body
    table = body.data
    if body.layout != FINITE_TABLE or not isinstance(table, AcceptorTable):
        raise MissingImplementation("Dense packing requires finite CSR storage.")
    BOOLEAN.require(IDEMPOTENT_ADD)
    width = snapshot.context.domain_size(body.schema.input)
    assert width is not None
    evaluation.ensure_available(
        states=table.state_count,
        transitions=table.transition_count,
        bytes=DenseTable.storage_size(table.state_count, width),
    )
    evaluation.consume(operations=table.state_count * width + table.state_count + table.transition_count)
    targets = [(1 << 32) - 1] * (table.state_count * width)
    offsets, labels, destinations = table.offsets, table.inputs, table.targets
    for state in range(table.state_count):
        for edge in range(offsets[state], offsets[state + 1]):
            evaluation.consume(operations=1)
            targets[state * width + labels[edge]] = destinations[edge]
    data = DenseTable(
        snapshot.context.identity, body.schema.input.identity, width, table.initial, targets, table.finals
    )
    owner = STORAGE.publish((body.schema, None), data, trusted_native=True)
    owner.observe(evaluation)
    return evaluation.snapshot(EncodedIR.from_body(EncodedBody(owner), evaluation=evaluation))


_passes = Passes[EncodedBody]()
TRANSFORMATION = Transformation(PACK, _pack, (Deterministic,))
_passes.register(TRANSFORMATION, trusted=True)


def pack(source: EncodedIR, *, checkers: Checkers | None = None) -> EncodedIR:
    analyses = default_checkers() if checkers is None else checkers
    return EncodedIR(
        _passes.plan(
            source,
            PACK.definition,
            lambda value: validate_snapshot(value, source.context, source.schema, LAYOUT),
            checkers=analyses,
        ),
        source.schema,
        LAYOUT,
    )


def install(pipeline: Compiler) -> None:
    install_checkers(pipeline.checkers)
    pipeline.planner.register_preparation(
        TRANSFORMATION,
        partial(pack, checkers=pipeline.checkers),
        establishes=(Deterministic, FiniteControl, FiniteConfigurations),
        provides=(DENSE_LOOKUP,),
        supports=lambda source: source.layout == FINITE_TABLE,
    )
