"""Package a capture program's checked trace and result interpretation as one owned artifact."""

from naughtynodes.capture import STAGE as SOURCE_STAGE
from naughtynodes.capture import CaptureIR
from naughtynodes.encoded.captures import LAYOUT, STORAGE, CaptureTrace
from naughtynodes.encoded.lowering.from_machine import lower as encode_trace
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.lowering.from_capture import lower as lower_trace
from naughtynodes.properties import Checkers
from naughtynodes.semantics.captures import CAPTURE_MATCH

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.capture-artifact"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(CAPTURE_MATCH),
    materializes=True,
)


def lower(source: CaptureIR, *, checkers: Checkers | None = None) -> EncodedIR:
    trace = encode_trace(lower_trace(source), checkers=checkers)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        payload = CaptureTrace.build(evaluation.snapshot(trace).body, evaluation)
        body = EncodedBody(STORAGE.publish((source.schema, source.groups), payload))
        return evaluation.snapshot(EncodedIR.from_body(body, evaluation=evaluation))

    return EncodedIR.plan(
        source, CONTRACT, execute, schema=source.schema, layout=LAYOUT, preparations=(trace.reference,)
    )
