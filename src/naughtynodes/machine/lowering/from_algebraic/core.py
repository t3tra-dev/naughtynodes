"""Finite rational expressions to epsilon-NFAs; only this adapter knows both stages."""

from dataclasses import dataclass

from naughtynodes._native import AcceptorDraft, AcceptorStorage, StateHandle
from naughtynodes.algebraic.operations import CONCAT, EMPTY, EPSILON, STAR, SYMBOL, UNION, language_ops
from naughtynodes.algebraic.repr import STAGE as SOURCE_STAGE
from naughtynodes.algebraic.repr import AlgebraicBody, AlgebraicIR
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Call, Evaluation, LoweringContract, Ref
from naughtynodes.foundation.ir import OpRecord, Snapshot
from naughtynodes.foundation.native import observe
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.lowering.from_algebraic.rules import LanguageLowerings
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.algebraic-to-machine"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


@dataclass(frozen=True, slots=True)
class _Size:
    states: int
    transitions: int
    operations: int


def _program(body: AlgebraicBody, evaluation: Evaluation) -> tuple[dict[int, OpRecord], _Size]:
    schemas = language_ops(body.schema.input).schemas
    evaluation.consume(
        operations=len(schemas) + len(body.region.schemas) + len(body.region.operations),
        bytes=128 + 32 * (len(schemas) + len(body.region.schemas) + len(body.region.operations)),
    )
    supported = {op.definition: op for op in schemas}
    declared = {op.definition: op for op in body.region.schemas}
    if any(not op.pure for op in body.region.schemas):
        raise MissingImplementation("Finite language lowering does not interpret impure algebraic operations.")
    definitions = {op.result: op for op in body.region.operations}
    pending = [body.root.index]
    reachable: dict[int, OpRecord] = {}
    while pending:
        index = pending.pop()
        if index in reachable:
            continue
        evaluation.consume(operations=1)
        op = definitions.get(index)
        if op is None:
            raise MissingImplementation("Finite language lowering cannot resolve an unbound algebraic argument.")
        if declared[op.definition] != supported.get(op.definition):
            raise MissingImplementation(f"Unsupported algebraic operation schema: {op.definition}.")
        evaluation.consume(bytes=32 + 8 * len(op.operands))
        reachable[index] = op
        pending.extend(op.operands)

    # The DAG shares syntax. Each occurrence needs its own NFA fragment: reusing
    # the same entry/exit states in concat(x, x) would change the accepted language.
    sizes: dict[int, _Size] = {}
    evaluation.consume(operations=len(reachable), bytes=64 + 8 * len(reachable))
    for index in sorted(reachable):
        op = reachable[index]
        evaluation.consume(operations=1 + len(op.operands), bytes=80 + 8 * len(op.operands))
        children = [sizes[operand] for operand in op.operands]
        if op.definition == CONCAT:
            states, transitions = 0, 1
        elif op.definition in (UNION, STAR):
            states, transitions = 2, 4
        else:
            states, transitions = 2, 0 if op.definition == EMPTY else 1
        size = _Size(
            states + sum(child.states for child in children),
            transitions + sum(child.transitions for child in children),
            1 + sum(child.operations for child in children),
        )
        # Check growth before expanding even a single shared subexpression.
        evaluation.ensure_available(operations=size.operations, states=size.states, transitions=size.transitions)
        if size.states > (1 << 32) - 1:
            raise ResourceLimit("Expression expansion exceeds the native state ID space.")
        sizes[index] = size
    return reachable, sizes[body.root.index]


def _execute(source: AlgebraicIR, evaluation: Evaluation, rules: LanguageLowerings | None) -> Snapshot[MachineBody]:
    body = evaluation.snapshot(source).body
    if rules is not None:
        body = rules.normalize(body, evaluation)
    program, size = _program(body, evaluation)
    # Resident sizing includes the successor index built at finish. Logical
    # records are charged incrementally, even when construction is interrupted.
    base = AcceptorStorage.storage_size(0, 0)
    state_bytes = AcceptorStorage.storage_size(1, 0) - base
    edge_bytes = AcceptorStorage.storage_size(0, 1) - base
    evaluation.ensure_available(bytes=AcceptorStorage.storage_size(size.states, size.transitions) + 64)
    evaluation.consume(operations=1, bytes=base + 64)
    draft = AcceptorDraft(source.context.native, source.schema.input.identity)
    pending = [(body.root.index, False)]
    fragments: list[tuple[StateHandle, StateHandle]] = []

    def state() -> StateHandle:
        evaluation.consume(operations=1, states=1, bytes=state_bytes)
        return draft.state()

    def transition(source: StateHandle, label: int | None, target: StateHandle) -> None:
        evaluation.consume(operations=1, transitions=1, bytes=edge_bytes)
        draft.transition(source, None if label is None else draft.symbol(label), target)

    try:
        # Iterative traversal also handles deeply nested, generated expressions.
        while pending:
            index, expanded = pending.pop()
            op = program[index]
            if not expanded:
                evaluation.consume(operations=1)
                if op.operands:
                    evaluation.consume(bytes=24 * (1 + len(op.operands)))
                    pending.append((index, True))
                    pending.extend((operand, False) for operand in reversed(op.operands))
                    continue
                start, end = state(), state()
                if op.definition == EPSILON:
                    transition(start, None, end)
                elif op.definition == SYMBOL:
                    symbol = op.attributes[0][1]
                    assert isinstance(symbol, int)  # The exact built-in schema was checked in _program.
                    transition(start, symbol, end)
                evaluation.consume(bytes=24)
                fragments.append((start, end))
                continue

            if op.definition == STAR:
                child_start, child_end = fragments.pop()
                start, end = state(), state()
                transition(start, None, end)
                transition(start, None, child_start)
                transition(child_end, None, child_start)
                transition(child_end, None, end)
            else:
                right_start, right_end = fragments.pop()
                left_start, left_end = fragments.pop()
                if op.definition == CONCAT:
                    start, end = left_start, right_end
                    transition(left_end, None, right_start)
                else:  # UNION, validated before construction.
                    start, end = state(), state()
                    transition(start, None, left_start)
                    transition(start, None, right_start)
                    transition(left_end, None, end)
                    transition(right_end, None, end)
            evaluation.consume(bytes=24)
            fragments.append((start, end))

        start, end = fragments.pop()
        evaluation.consume(operations=2)
        draft.set_initial(start)
        draft.set_final(end)
        evaluation.consume(operations=1 + size.states + size.transitions, bytes=64)
        storage = draft.finish()
        # The allocation was already charged to this request. A different
        # request will still observe the complete resident storage normally.
        observe(evaluation, storage.identity, states=0, transitions=0, bytes=0)
        result = MachineIR.from_storage(source.schema.input, storage)
        return evaluation.snapshot(result)
    finally:
        draft.close()


def supports(source: AlgebraicIR) -> bool:
    return (
        source.schema == acceptor_schema(source.schema.input)
        and source.context.domain_size(source.schema.input) is not None
    )


def lower(source: AlgebraicIR, *, rules: LanguageLowerings | None = None) -> MachineIR:
    if source.schema != acceptor_schema(source.schema.input):
        raise MissingImplementation("This algebraic lowering supports finite Boolean acceptor semantics only.")
    if source.context.domain_size(source.schema.input) is None:
        raise MissingImplementation("This algebraic lowering requires a finite symbol domain.")
    frozen_rules = rules.copy() if rules is not None else None
    call = Call[Snapshot[MachineBody]](
        source.context,
        CONTRACT,
        (source.reference,),
        lambda evaluation: _execute(source, evaluation, frozen_rules),
        lambda value: validate_snapshot(value, source.context, source.schema),
    )
    return MachineIR(Ref.deferred(call), source.schema)
