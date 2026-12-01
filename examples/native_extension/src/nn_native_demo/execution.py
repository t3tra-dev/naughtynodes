"""Select CSR or dense lookup using query frequency and explicit advisory estimates."""

from typing import cast

from naughtynodes._native import AcceptorTable
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.acceptor import FINITE_TABLE
from naughtynodes.encoded.operations import acceptance_kernels
from naughtynodes.encoded.repr import EncodedBody, EncodedIR
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.evaluation import Ref, Subject
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from nn_native_demo._dense import DenseTable
from nn_native_demo.layout import LAYOUT, install_kernel
from nn_native_demo.packing import install

CSR = DefinitionKey("nn_native_demo.execution", "csr")
DENSE = DefinitionKey("nn_native_demo.execution", "dense")


def _estimate(
    source: Subject[object], target: EncodedIR, word: tuple[int, ...], _workload: Workload, evaluation: Evaluation
) -> CostEstimate:
    if isinstance(source, EncodedIR):
        table = evaluation.snapshot(source).body.data
    elif target.layout == FINITE_TABLE:
        # An upstream finite expansion may be needed to obtain useful sizes.
        # This measured trial shares the request, including a failed prerequisite.
        table = evaluation.snapshot(target).body.data
    elif target.reference.dependencies and isinstance(target.reference.dependencies[0], Ref):
        body = evaluation.resolve(cast(Ref[Snapshot[EncodedBody]], target.reference.dependencies[0])).body
        table = body.data
    else:
        return CostEstimate()
    if isinstance(table, DenseTable):
        return CostEstimate(0, 1 + 3 * len(word), 0)
    if not isinstance(table, AcceptorTable):
        return CostEstimate()
    width = target.context.domain_size(target.schema.input)
    assert width is not None
    # Counts include native traversal plus Python symbol validation. They are
    # estimates, not time predictions or proofs that a query fits its budget.
    if target.layout == FINITE_TABLE:
        fanout = (table.transition_count + table.state_count - 1) // table.state_count
        return CostEstimate(0, 1 + len(word) * (6 + 3 * fanout), 0)
    cells = table.state_count * width
    setup = 0 if target.reference.cached else cells + table.state_count + 2 * table.transition_count
    allocation = DenseTable.storage_size(table.state_count, width)
    return CostEstimate(
        setup,
        1 + 3 * len(word),
        allocation,
        minimum_bytes=0 if target.reference.cached else allocation,
        minimum_states=0 if target.reference.cached else table.state_count,
        state_upper_bound=table.state_count,
    )


def execution() -> Execution[tuple[int, ...], bool]:
    pipeline = Compiler()
    install(pipeline)
    registry = acceptance_kernels()
    install_kernel(registry)
    result = Execution[tuple[int, ...], bool](
        LANGUAGE,
        pipeline.planner,
        checkers=pipeline.checkers,
        inputs=INDEX_WORD_INPUT,
        result=BOOLEAN_RESULT.definition,
    )
    result.register(CSR, EncodedIR, registry, supports=lambda ir: ir.layout == FINITE_TABLE, estimate=_estimate)
    result.register(DENSE, EncodedIR, registry, supports=lambda ir: ir.layout == LAYOUT, estimate=_estimate)
    return result
