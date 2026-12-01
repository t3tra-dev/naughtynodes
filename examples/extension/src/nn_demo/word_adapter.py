"""An external Machine word provider and its explicit adapter to an externally owned layout."""

from dataclasses import dataclass

from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.encoded.lowering.from_register_output import lower as lower_values
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody, EncodedIR
from naughtynodes.encoded.word_pipeline import WORD_STEPS as ENCODED_STEPS
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import STAGE, MachineIR, capability
from naughtynodes.machine.words import WORD_STEPS, RegisterWords
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import MachineSchema
from naughtynodes.word_execution import WordSource, WordStepper
from nn_demo.boxed_words import LAYOUT, STORAGE, Box
from nn_demo.boxed_words import STEPS as BOX_STEPS


@dataclass(frozen=True, slots=True)
class WrappedWords:
    inner: RegisterWords

    @property
    def schema(self) -> MachineSchema:
        return self.inner.schema

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.inner.input_encoding

    @property
    def input_universe(self) -> ScalarEncoding:
        return self.inner.input_universe

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.inner.output_encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        return self.inner.open(evaluation)


@dataclass(frozen=True, slots=True)
class WrappedIR(MachineIR):
    pass


def wrap(source: MachineIR, evaluation: Evaluation) -> WrappedIR:
    relation = evaluation.snapshot(source).body.relation
    if not isinstance(relation, RegisterOutputRelation):
        raise ContractError("The example wrapper requires a register word program.")
    inner = MachineIR.from_relation(WrappedWords(RegisterWords(relation)))
    return WrappedIR(inner.reference, inner.schema)


def wrapped_steps(relation: WrappedWords) -> WordSource:
    return relation


STEPS = capability(wrapped_steps).combine(WORD_STEPS)
CONTRACT = LoweringContract(
    DefinitionKey("nn_demo", "lower-wrapped-words"), (STAGE,), ENCODED, SemanticMapping.preserve(WORD_FUNCTION)
)


def lower(source: WrappedIR) -> EncodedIR:
    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        relation = evaluation.snapshot(source).body.relation
        if not isinstance(relation, WrappedWords):
            raise ContractError("Expected the external word provider.")
        inner = evaluation.snapshot(lower_values(MachineIR.from_relation(relation.inner.relation))).body
        return evaluation.snapshot(
            EncodedIR.from_body(EncodedBody(STORAGE.publish(inner.storage.binding, Box(inner))), evaluation=evaluation)
        )

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=LAYOUT)


def install(planner: Planner) -> None:
    planner.providers.register(STAGE, WORD_STEPS, STEPS)
    planner.providers.register(ENCODED, ENCODED_STEPS, BOX_STEPS)
    planner.register(CONTRACT, lower, priority=50)
