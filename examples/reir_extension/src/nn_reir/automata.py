"""Predicate DFA adapters and algebraic elimination using naughtynodes algorithms."""

from __future__ import annotations

import zlib
from collections.abc import Callable, Hashable
from dataclasses import dataclass

from naughtynodes.algebra.predicates import BOOLEAN_PARTITION, PredicateAlgebra
from naughtynodes.algebra.semiring import IDEMPOTENT_ADD, SEMIRING, KleeneStar, Semiring
from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.search import Objective
from naughtynodes.machine.elimination import EliminationState, eliminate_all, prepare, search_elimination
from naughtynodes.machine.labels import LabelGraph, validate_graph
from naughtynodes.machine.quotient import Quotient, minimize_outputs

from .analysis import analyze_value
from .ir import IR, Builder, Expr, Nodes, key
from .source import Source, emit

_BITSETS = object()


def bitsets(context: Context, size: int = 256) -> PredicateAlgebra[int]:
    if type(size) is not int or size <= 0:
        raise ContractError("Bitset alphabet size must be positive.")
    domain = context.intern_type(key(f"integer-alphabet/{size}"), int)
    universe = (1 << size) - 1

    def domain_of(bits: int):
        if type(bits) is not int or not 0 <= bits <= universe:
            raise ContractError("Predicate bitset is outside its alphabet.")
        return domain

    def intersect(a: int, b: int, e: Evaluation) -> int:
        e.consume(operations=1 + size // 32, bytes=4 * (1 + size // 32))
        return a & b

    def difference(a: int, b: int, e: Evaluation) -> int:
        e.consume(operations=1 + size // 32, bytes=4 * (1 + size // 32))
        return a & ~b

    def empty(a: int, e: Evaluation) -> bool:
        e.consume(operations=1)
        return a == 0

    def witness(a: int, e: Evaluation) -> int:
        e.consume(operations=1 + size // 32)
        if a == 0:
            raise ContractError("Empty predicate has no witness.")
        return (a & -a).bit_length() - 1

    return PredicateAlgebra(
        domain,
        universe,
        domain_of,
        intersect,
        difference,
        empty,
        frozenset({BOOLEAN_PARTITION}),
        witness,
        lambda bits, symbol, _e: bool(bits & (1 << symbol)),
        representation=_BITSETS,
    )


@dataclass(frozen=True, slots=True)
class DFA[O: Hashable]:
    graph: LabelGraph[int]
    outputs: tuple[O | None, ...]

    def run(self, word: bytes | tuple[int, ...], evaluation: Evaluation) -> O | None:
        state = self.graph.initial
        for symbol in word:
            evaluation.consume(operations=1)
            if type(symbol) is not int or symbol < 0 or not self.graph.algebra.universe & (1 << symbol):
                raise ContractError("Input symbol is outside the DFA alphabet.")
            target: int | None = None
            for bits, destination in self.graph.rows[state]:
                evaluation.consume(operations=1)
                if bits & (1 << symbol):
                    if target is not None and target != destination:
                        raise ContractError("DFA row is nondeterministic.")
                    target = destination
            if target is None:
                return None
            state = target
        return self.outputs[state]

    def minimize(self, evaluation: Evaluation, *, complete: bool = False) -> Quotient[int, O]:
        return minimize_outputs(self.graph, self.outputs, evaluation, complete=complete)


def language_algebra(nodes: Nodes, semantic: str = "pure") -> tuple[Semiring[Expr], KleeneStar[Expr]]:
    if semantic not in ("pure", "marked"):
        raise ContractError("Ordered tagged choice does not declare commutative semiring addition.")
    algebra = Semiring(
        key(f"{semantic}.kleene-algebra"),
        nodes.never(semantic),
        nodes.epsilon(semantic),
        lambda a, b, _e: nodes.alternate(a, b),
        lambda a, b, _e: nodes.concat(a, b),
        frozenset({SEMIRING, IDEMPOTENT_ADD}),
        lambda value, _e: value == nodes.never(semantic),
    )
    return algebra, KleeneStar(algebra.definition, lambda value, _e: nodes.repeat(value))


@dataclass(frozen=True, slots=True)
class EliminationResult:
    ir: IR
    order: tuple[int, ...]
    explored: int
    bounded: bool


def deflated_source(source: Source) -> tuple[int, ...]:
    raw = source.pattern.encode("ascii")
    return len(zlib.compress(raw, level=9, wbits=-15)), len(raw)


def eliminate_dfa(
    graph: LabelGraph[int],
    finals: tuple[int, ...],
    evaluation: Evaluation,
    *,
    label_lowerer: Callable[[int, Builder], Expr] | None = None,
    beam_width: int = 0,
    measure: Callable[[Source], tuple[int, ...]] = deflated_source,
    max_source_bytes: int | None = 5_000_000,
    max_edges: int | None = 100_000,
) -> EliminationResult:
    """Lower an explicitly selected residual language, retaining output choice outside.

    Labels may denote token ranks; their interpretation as byte languages is an
    explicit user-supplied homomorphism. The generic elimination engine never
    assumes a byte alphabet or a particular source syntax.
    """
    validate_graph(graph, frozenset(finals), evaluation)
    builder = Builder(graph.algebra.domain.context, evaluation)
    algebra, star = language_algebra(builder)

    def labels(bits: int) -> Expr:
        return builder.charset(bits) if label_lowerer is None else label_lowerer(bits, builder)

    arcs = [(i, target, labels(bits)) for i, row in enumerate(graph.rows) for bits, target in row]
    arcs.extend((i, target, builder.epsilon()) for i, row in enumerate(graph.epsilon) for target in row)
    prepared = prepare(len(graph.rows), graph.initial, finals, arcs, algebra, evaluation, max_edges=max_edges)
    if beam_width == 0:
        selected = eliminate_all(prepared, algebra, star, evaluation, max_edges=max_edges)
        return EliminationResult(builder.snapshot(selected.expression(algebra)), selected.order, 0, False)

    def cost(value: Expr, request: Evaluation) -> tuple[int, ...]:
        lowered = emit(builder.snapshot(value), request, max_source_bytes=max_source_bytes)
        request.consume(operations=len(lowered.pattern), bytes=len(lowered.pattern))
        return measure(lowered)

    def proxy(state: EliminationState[Expr], _request: Evaluation) -> tuple[int, ...]:
        facts = tuple(analyze_value(builder, value) for _, _, value in state.edges)
        return sum(f.occurrences for f in facts), sum(f.literal_bytes for f in facts)

    searched = search_elimination(
        prepared,
        algebra,
        star,
        Objective(key("source-objective"), cost, lambda cost: cost),
        proxy,
        evaluation,
        beam_width=beam_width,
        max_edges=max_edges,
    )
    selected = searched.selected.value
    return EliminationResult(
        builder.snapshot(selected.expression(algebra)), selected.order, searched.expansions, searched.bounded
    )
