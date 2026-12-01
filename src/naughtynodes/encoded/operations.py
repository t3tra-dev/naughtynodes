"""Execution operations for encoded layouts; no machine or target IR dependencies."""

from functools import partial

from naughtynodes._native import AcceptorTable, TransducerTable
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.encoded import value_output, word_pipeline
from naughtynodes.encoded.acceptor import FINITE_STORAGE
from naughtynodes.encoded.registers import register as register_fields
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.transducer import SUBSEQUENTIAL_STORAGE
from naughtynodes.encoded.weighted import weight as weight
from naughtynodes.encoded.weighted import weight_kernels as weight_kernels
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors, validate_word
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT
from naughtynodes.word_execution import WordSource

ACCEPTS = DefinitionKey("naughtynodes.encoded", "accepts")


def acceptance_kernels() -> Kernels[EncodedBody, tuple[int, ...], bool]:
    registry = Kernels[EncodedBody, tuple[int, ...], bool](
        ACCEPTS, STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> bool:
        data = snapshot.body.data
        assert isinstance(data, AcceptorTable)
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = data.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return result.accepted

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "csr-accepts"),
            lambda snapshot: snapshot.body.storage.contract is FINITE_STORAGE,
            run,
        )
    )
    register_fields(registry)
    return registry


def accepts(
    source: EncodedIR,
    word: tuple[int, ...],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    kernels: Kernels[EncodedBody, tuple[int, ...], bool] | None = None,
) -> bool:
    evaluation = Evaluation.request(budget, evaluation)
    dispatch = acceptance_kernels() if kernels is None else kernels
    if dispatch.operation != ACCEPTS:
        raise ContractError("Kernel registry does not implement encoded acceptance.")
    return dispatch.run(source, word, evaluation)


TRANSDUCE = DefinitionKey("naughtynodes.encoded", "transduce")


def transduction_kernels(
    capability: Capability[object, WordSource] = word_pipeline.WORD_STEPS,
) -> Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None]:
    registry = Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None](
        TRANSDUCE,
        STAGE,
        result=INDEX_WORD_RESULT,
        inputs=INDEX_WORD_INPUT,
        prepare=partial(word_pipeline.prepare, capability=capability),
    )

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...] | None:
        data = snapshot.body.data
        assert isinstance(data, TransducerTable)
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = data.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        return None if result.output is None else tuple(result.output)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "csr-transduce"),
            lambda snapshot: snapshot.body.storage.contract is SUBSEQUENTIAL_STORAGE,
            run,
        )
    )
    value_output.register(registry)
    word_pipeline.register(registry)
    return registry


def transduce(
    source: EncodedIR,
    word: tuple[int, ...],
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    kernels: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None] | None = None,
) -> tuple[int, ...] | None:
    evaluation = Evaluation.request(budget, evaluation)
    dispatch = transduction_kernels() if kernels is None else kernels
    if dispatch.operation != TRANSDUCE:
        raise ContractError("Kernel registry does not implement encoded transduction.")
    return dispatch.run(source, word, evaluation)
