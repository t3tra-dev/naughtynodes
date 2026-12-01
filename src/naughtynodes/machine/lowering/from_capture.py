"""Capture markers become a canonical boundary trace; its observer reconstructs source ranges."""

from typing import cast

from naughtynodes._native import AcceptorDraft, AcceptorStorage, StateHandle, TransducerStorage
from naughtynodes.capture import STAGE as SOURCE_STAGE
from naughtynodes.capture import BoundaryMark, CaptureIR
from naughtynodes.capture_trace import RANGES, TRACE, ranges, trace
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Call, LoweringContract, Ref
from naughtynodes.foundation.semantics import Correspondence, SemanticMapping
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, TransducerRelation, validate_snapshot
from naughtynodes.semantics.captures import CAPTURE_MATCH, CAPTURE_RESULT
from naughtynodes.semantics.words import INDEX_WORD_RESULT, WORD_FUNCTION, subsequential_schema

MAPPING = SemanticMapping(frozenset({CAPTURE_MATCH}), target=WORD_FUNCTION, result_map=TRACE, result_observer=RANGES)
CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.capture"), (SOURCE_STAGE,), STAGE, MAPPING, materializes=True
)


def lower(source: CaptureIR) -> MachineIR:
    names = source.context.domain_values(source.groups)
    if names is None:
        raise ContractError("Capture lowering needs named groups.")
    names = cast(tuple[str, ...], names)
    # The trace is an internal alphabet; no materialized symbol table is needed
    # while merely constructing a lazy route.
    output = source.context.domain_type(1 + 2 * len(names), int)
    schema = subsequential_schema(source.domain, output)
    origin, target = source.observation, schema.observation
    assert origin is not None and target is not None
    binding = MAPPING.bind(
        origin,
        target,
        results=Correspondence(
            TRACE, origin.result, target.result, trace, result=INDEX_WORD_RESULT, accepts=CAPTURE_RESULT.definition
        ),
        observer=Correspondence(
            RANGES,
            target.result,
            origin.result,
            lambda value, _trace, e: ranges(names, value, e),
            result=CAPTURE_RESULT,
            accepts=INDEX_WORD_RESULT.definition,
        ),
    )

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        body = evaluation.snapshot(source).body
        # A manually supplied body must satisfy the same construction contract as a builder result.
        body.validate(evaluation)
        edges = sum(len(row) for row in body.rows)
        evaluation.consume(bytes=32 + 16 * len(body.rows) + 8 * edges)
        evaluation.ensure_available(bytes=AcceptorStorage.storage_size(len(body.rows), edges))
        draft = AcceptorDraft(source.context.native, source.domain.identity)

        def marks(values: tuple[BoundaryMark, ...]) -> tuple[int, ...]:
            evaluation.consume(operations=len(values) * max(1, len(values).bit_length()), bytes=16 * len(values))
            return tuple(sorted(1 + 2 * mark.group + int(mark.closing) for mark in values))

        try:
            states: list[StateHandle] = []
            for _ in body.rows:
                evaluation.consume(operations=1, states=1, bytes=16)
                states.append(draft.state())
            draft.set_initial(states[body.initial])
            emissions: list[tuple[int, ...]] = []
            finals: list[tuple[int, ...]] = []
            for q, row in enumerate(body.rows):
                final = body.finals[q]
                if final is not None:
                    draft.set_final(states[q])
                finals.append(() if final is None else marks(final))
                for edge in row:
                    evaluation.consume(operations=1, transitions=1, bytes=40 + 8 * len(edge.marks))
                    draft.transition(states[q], draft.symbol(edge.symbol), states[edge.target])
                    emissions.append((*marks(edge.marks), 0))
            symbols = sum(len(word) for word in (*emissions, *finals))
            evaluation.consume(operations=len(emissions) + len(finals))
            evaluation.ensure_available(
                states=len(body.rows),
                transitions=edges,
                bytes=AcceptorStorage.storage_size(len(body.rows), edges)
                + TransducerStorage.storage_size(len(body.rows), edges, symbols),
            )
            storage = TransducerStorage(draft.finish(), output.identity, emissions, finals)
            return evaluation.snapshot(MachineIR.from_relation(TransducerRelation(schema, output, storage)))
        finally:
            draft.close()

    return MachineIR(
        Ref.deferred(
            Call(
                source.context,
                CONTRACT,
                (source.reference,),
                execute,
                lambda value: validate_snapshot(value, source.context, schema),
                observation=target,
                binding=binding,
            )
        ),
        schema,
    )
