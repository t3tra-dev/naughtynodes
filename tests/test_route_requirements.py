"""A backend taking EncodedIR can request preparation at an upstream stage."""

from dataclasses import dataclass

from tests.test_preparation import epsilon_machine

from naughtynodes._native import AcceptorTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import LayoutBinding
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Stage, Transaction
from naughtynodes.foundation.evaluation import IRHandle, LegalizationContract, Ref, explain
from naughtynodes.foundation.semantics import Observation, SemanticMapping
from naughtynodes.foundation.storage import OwnedStorage
from naughtynodes.machine.opt import DETERMINIZE
from naughtynodes.properties import Deterministic, Proven
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.target_contracts import Support, SupportReport


@dataclass(frozen=True)
class ArtifactBody:
    storage: OwnedStorage[LayoutBinding, object]
    observation: Observation | None

    @property
    def table(self) -> AcceptorTable:
        assert isinstance(self.storage.payload, AcceptorTable)
        return self.storage.payload


ARTIFACT_STAGE = Stage(DefinitionKey("tests", "dfa-artifact"), ArtifactBody)


@dataclass(frozen=True)
class ArtifactIR(IRHandle[ArtifactBody]):
    pass


class EncodedBackend:
    legalization = LegalizationContract(
        DefinitionKey("tests", "encoded-backend"),
        (ENCODED_STAGE,),
        ARTIFACT_STAGE,
        SemanticMapping.preserve(LANGUAGE),
    )

    def __init__(self) -> None:
        self.input: EncodedIR | None = None

    def analyze_support(self, source: EncodedIR, evaluation: Evaluation) -> SupportReport:
        return SupportReport(Support.REQUIRES_PROPERTIES, requires=(Deterministic,))

    def lower(self, source: EncodedIR, evaluation: Evaluation) -> ArtifactIR:
        self.input = source
        body = evaluation.snapshot(source).body
        assert isinstance(body.data, AcceptorTable)
        snapshot: Snapshot[ArtifactBody] = Transaction[ArtifactBody](
            source.context, ARTIFACT_STAGE, lambda _: None
        ).commit(ArtifactBody(body.storage, body.observation), evaluation=evaluation)
        return ArtifactIR(Ref.ready(source.context, ARTIFACT_STAGE, snapshot, lambda _: None))

    def emit(self, target: ArtifactIR, evaluation: Evaluation) -> AcceptorTable:
        return evaluation.snapshot(target).body.table


def test_deterministic_encoded_backend_prepares_machine_then_transports_evidence(
    alphabet: FiniteSymbols[str],
) -> None:
    source = epsilon_machine(alphabet)
    pipeline = Compiler()
    backend = EncodedBackend()
    evaluation = Evaluation()
    artifact = pipeline.compile(source, target=backend, evaluation=evaluation)
    assert artifact.run(()).accepted and artifact.run((0, 0)).accepted
    assert not artifact.run((1,)).accepted
    assert backend.input is not None
    plan = explain(backend.input)
    assert plan[-2].definition == DETERMINIZE.definition
    assert plan[-1].definition == DefinitionKey("naughtynodes", "lower.machine-to-encoded")
    proof = pipeline.checkers.evaluate(backend.input, Deterministic, evaluation)
    assert isinstance(proof, Proven)
    assert proof.evidence.premises
    assert [item.code for item in evaluation.diagnostics if item.code.startswith("selected-")].count(
        "selected-preparation"
    ) == 1
