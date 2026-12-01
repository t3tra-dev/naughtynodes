"""Client adapter from a lazy canonical quotient directly to the new dialect.

Only the persistent BPE adjacency and quotient are consumed. No legacy REIR
node, equation builder, selector class, analysis or emitter is imported.
"""

from typing import cast

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.ir import RegionBuilder

from .bridge import field, integer, items
from .equations import STAGE, Body, Module, Selectors, schemas


def from_canonical_quotient(
    quotient: object, tokens: tuple[bytes | None, ...], context: Context, evaluation: Evaluation
) -> Module:
    adjacency = field(quotient, "adjacency")
    active = cast(tuple[int, ...], items(field(adjacency, "active_tokens")))
    parents = cast(tuple[int | None, ...], items(field(adjacency, "token_parents")))
    births = cast(tuple[int | None, ...], items(field(adjacency, "token_births")))
    if integer(quotient, "alphabet_size") != len(tokens) or len(parents) != len(tokens) or len(births) != len(tokens):
        raise ContractError("Canonical quotient and vocabulary dimensions differ.")
    evaluation.consume(operations=len(tokens), bytes=40 * len(tokens))
    children: list[list[int]] = [[] for _ in tokens]
    for token in active:
        parent = parents[token]
        if parent is not None:
            children[parent].append(token)
    positions: list[int | None] = [None] * len(tokens)
    for row in children:
        evaluation.consume(operations=1 + len(row) * max(1, len(row).bit_length()))
        row.sort(key=lambda token: -1 if births[token] is None else cast(int, births[token]))
        for position, token in enumerate(row):
            positions[token] = position
    signatures = tuple(
        tuple((integer(cone, "root"), integer(cone, "child_cutoff")) for cone in items(field(signature, "cones")))
        for signature in items(field(quotient, "signatures"))
    )
    occurrences = sum(map(len, signatures))
    evaluation.consume(operations=occurrences, bytes=24 * occurrences)
    cones = tuple(sorted({cone for signature in signatures for cone in signature}))
    evaluation.consume(operations=len(cones) * max(1, len(cones).bit_length()), bytes=64 * len(cones))
    cone_ids = {cone: index for index, cone in enumerate(cones)}
    roots: list[tuple[int, ...] | None] = [None]
    interned: dict[tuple[int, ...], int] = {}
    state_selectors: list[int] = []
    for signature in signatures:
        root = tuple(cone_ids[cone] for cone in signature)
        if root not in interned:
            interned[root] = len(roots)
            roots.append(root)
        state_selectors.append(interned[root])
    selectors = Selectors(active, parents, tuple(positions), cones, tuple(roots))
    state_map = items(field(quotient, "state_map"))
    raw_targets = items(field(adjacency, "token_targets"))
    targets: list[int | None] = [None] * len(tokens)
    for token in active:
        raw = raw_targets[token]
        if type(raw) is not int or not 0 <= raw < len(state_map):
            raise ContractError("Active canonical token has no residual target.")
        target = state_map[raw]
        if type(target) is not int:
            raise ContractError("Active canonical token target is unreachable.")
        targets[token] = target
    base_count = integer(adjacency, "base_token_count")
    base = tokens[:base_count]
    if any(value is None or len(value) != 1 for value in base) or len(set(base)) != len(base):
        raise ContractError("Canonical equations require distinct single-byte base tokens.")
    alphabet = sum(1 << value[0] for value in base if value is not None)
    builder = RegionBuilder(context, STAGE, evaluation=evaluation)
    ops = {schema.definition.name.split(".")[1]: schema for schema in schemas(context)}
    universal = builder.emit(ops["universal"])
    selector_values = tuple(
        builder.emit(ops["selector"], attributes=(("index", index),)) for index in range(len(roots))
    )
    bodies = tuple(
        universal if not roots[selector] else builder.emit(ops["difference"], universal, selector_values[selector])
        for selector in state_selectors
    )
    start = integer(quotient, "start")
    if not 0 <= start < len(bodies):
        raise ContractError("Invalid canonical quotient start state.")
    denial = state_selectors[start]
    entry = selector_values[0]
    if roots[denial]:
        entry = builder.emit(ops["difference"], entry, selector_values[denial])
    return Module.publish(
        Body(builder.finish(), bodies, entry, alphabet, tokens, tuple(targets), selectors, denial), evaluation
    )
