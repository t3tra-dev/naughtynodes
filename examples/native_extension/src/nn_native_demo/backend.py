"""Dedicated Encoded-to-executable adapter; requests drive the full upstream route."""

from typing import cast

from naughtynodes.encoded.repr import STAGE as SOURCE_STAGE
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Transaction
from naughtynodes.foundation.evaluation import LegalizationContract, Ref
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.properties import Deterministic
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.target_contracts import Support, SupportReport
from nn_native_demo.layout import DENSE_LOOKUP
from nn_native_demo.target import STAGE, Program, ProgramIR


class DenseBackend:
    legalization = LegalizationContract(
        DefinitionKey("nn_native_demo", "legalize"), (SOURCE_STAGE,), STAGE, SemanticMapping.preserve(LANGUAGE)
    )

    def analyze_support(self, source: EncodedIR, evaluation: Evaluation) -> SupportReport:
        values = source.context.domain_values(source.schema.input)
        if (
            source.schema != acceptor_schema(source.schema.input)
            or values is None
            or any(type(value) is not str for value in values)
        ):
            return SupportReport(
                Support.UNSUPPORTED, "Dense executable requires a Boolean machine with Unicode symbols."
            )
        return SupportReport(Support.REQUIRES_PROPERTIES, requires=(Deterministic,), capabilities=(DENSE_LOOKUP,))

    def lower(self, source: EncodedIR, evaluation: Evaluation) -> ProgramIR:
        snapshot = evaluation.snapshot(source)
        values = source.context.domain_values(source.schema.input)
        assert values is not None and source.observation is not None
        program = Program(DENSE_LOOKUP.require(snapshot), cast(tuple[str, ...], values), source.observation)
        result = Transaction[Program](source.context, STAGE, lambda _: None).commit(program, evaluation=evaluation)
        return ProgramIR(Ref.ready(source.context, STAGE, result, lambda _: None))

    def emit(self, target: ProgramIR, evaluation: Evaluation) -> Program:
        return evaluation.snapshot(target).body
