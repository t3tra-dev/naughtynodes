"""Machine-to-encoded lowering; no encoded representation imports its source IR."""

from naughtynodes._native import AcceptorTable, TransducerStorage, encode_acceptor, encode_transducer
from naughtynodes.encoded.acceptor import FINITE_STORAGE, FINITE_TABLE
from naughtynodes.encoded.analysis import install_checkers
from naughtynodes.encoded.lowering import output_evidence
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.transducer import SUBSEQUENTIAL_STORAGE, SUBSEQUENTIAL_TABLE
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.foundation.evaluation import Evaluation, LoweringContract
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.operations import materialize, materialize_transducer
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import FiniteRelation, MachineBody, MachineIR
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Checkers,
    Coaccessible,
    Derivation,
    Deterministic,
    Enumerable,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Premise,
    Scope,
    Terminating,
    default_checkers,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import WORD_FUNCTION

__all__ = ["CONTRACT", "lower", "supports"]

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.machine-to-encoded"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    return source.context.domain_size(source.schema.input) is not None and (
        source.schema == acceptor_schema(source.schema.input)
        or source.schema.terminal == DefinitionKey("naughtynodes", "subsequential-final-output")
    )


PRESERVED = (
    Deterministic,
    FiniteControl,
    FiniteConfigurations,
    *(
        p.within(scope)
        for p in (Enumerable, EpsilonFree, Acyclic, Accessible, Coaccessible, Terminating)
        for scope in Scope
    ),
)


def _correspondence(sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation) -> bool:
    evaluation.consume(operations=1)
    source = sources[0].body
    body = target.body
    return (
        isinstance(source, MachineBody)
        and isinstance(source.relation, FiniteRelation)
        and isinstance(body, EncodedBody)
        and body.schema == source.schema
        and body.layout == FINITE_TABLE
        and isinstance(body.data, AcceptorTable)
        # Only the native adapter can set this origin; reloads have no origin.
        and body.data.origin_identity == source.relation.storage.identity
    )


def install_derivations(registry: Checkers) -> None:
    install_checkers(registry)
    for property_ in PRESERVED:
        definition = DefinitionKey(
            "naughtynodes.encoded", f"from-machine.{property_.definition.name}.{property_.scope.name}"
        )
        if not registry.contains_derivation(definition):
            registry.register_derivation(
                Derivation(
                    definition,
                    property_,
                    STAGE,
                    (Premise(SOURCE_STAGE, (property_,), mapping=CONTRACT.semantic_mapping),),
                    _correspondence,
                ),
                trusted=True,
            )


def lower(source: MachineIR, *, checkers: Checkers | None = None) -> EncodedIR:
    analyses = default_checkers() if checkers is None else checkers
    if source.schema == acceptor_schema(source.schema.input):
        layout = FINITE_TABLE
    elif source.schema.terminal == DefinitionKey("naughtynodes", "subsequential-final-output"):
        layout = SUBSEQUENTIAL_TABLE
    else:
        raise MissingImplementation("No encoded layout for these transition semantics.")

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        if layout == FINITE_TABLE:
            storage = materialize(source, evaluation)
            with native_errors(evaluation):
                result = encode_acceptor(storage, limits(evaluation))
            charge(evaluation, result.usage)
            body = EncodedBody(FINITE_STORAGE.publish((source.schema, None), result.table, trusted_native=True))
        else:
            relation = materialize_transducer(source, evaluation)
            assert isinstance(relation.storage, TransducerStorage)
            with native_errors(evaluation):
                output_result = encode_transducer(relation.storage, limits(evaluation))
            charge(evaluation, output_result.usage)
            body = EncodedBody(
                SUBSEQUENTIAL_STORAGE.publish(
                    (source.schema, relation.output_symbols), output_result.table, trusted_native=True
                )
            )
        body.storage.observe(evaluation)
        ready = EncodedIR.from_body(body, evaluation=evaluation)
        snapshot = evaluation.snapshot(ready)
        before = evaluation.snapshot(source)
        if layout == SUBSEQUENTIAL_TABLE:
            output_evidence.record(before, snapshot)
        for property_ in PRESERVED:
            definition = DefinitionKey(
                "naughtynodes.encoded", f"from-machine.{property_.definition.name}.{property_.scope.name}"
            )
            if analyses.known(before, property_, evaluation) is not None and analyses.contains_derivation(definition):
                analyses.derive(definition, (source,), ready, evaluation)
        return snapshot

    return EncodedIR.plan(source, CONTRACT, execute, schema=source.schema, layout=layout)
