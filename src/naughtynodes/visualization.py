"""Finite machine inspection adapters and Unicode diagrams, independent of terminal input.

Diagram data is presentation only: it grants no evidence and introduces no IR.
Checkers always inspect the original subject, including when a finite view is prepared.
"""

import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from math import isqrt
from typing import cast

from naughtynodes._native import TransducerStorage
from naughtynodes._native import materialize_transducer as native_materialize_transducer
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import IRFacade
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.machine.labels import FINITE_ENUMERATION, read_graph
from naughtynodes.machine.opt import minimize
from naughtynodes.machine.preparation import prepare_finite
from naughtynodes.machine.repr import FINITE_TABLE, STAGE, SUBSEQUENTIAL, MachineBody, MachineIR, TransducerRelation
from naughtynodes.machine.weighted_output import WEIGHTED_ENUMERATION, WeightedOutputRelation
from naughtynodes.machine.weighted_output import materialize as materialize_weighted
from naughtynodes.models.refinement import Declaration
from naughtynodes.planning import PlanCache
from naughtynodes.properties import (
    Accessible,
    Acyclic,
    Checkers,
    Coaccessible,
    Complete,
    Deterministic,
    Enumerable,
    EpsilonFree,
    EvidenceSource,
    FiniteAlphabet,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Property,
    Proven,
    Refuted,
    Scope,
    Sequential,
    Terminating,
    Unambiguous,
)
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.weights import WEIGHTED_WORDS
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.standard import configure
from naughtynodes.terminal import Style, cell_width, paint, safe


@dataclass(frozen=True, slots=True)
class State:
    accepting: bool = False
    # Terminal annotations are separate: a zero-weight terminal rule contributes no accepted result.
    terminal: str | None = None


@dataclass(frozen=True, slots=True)
class Edge:
    source: int
    target: int
    label: str


@dataclass(frozen=True, slots=True)
class Diagram:
    initial: int
    states: tuple[State, ...]
    edges: tuple[Edge, ...]
    scope: Scope = Scope.ALL_CONFIGS

    def validate(self, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        if (
            type(self.states) is not tuple
            or type(self.edges) is not tuple
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.states)
            or type(self.scope) is not Scope
        ):
            raise ContractError("A diagram requires finite configurations, their initial ID and exact coverage.")
        for state in self.states:
            evaluation.consume(operations=1)
            if (
                type(state) is not State
                or type(state.accepting) is not bool
                or (state.terminal is not None and type(state.terminal) is not str)
            ):
                raise ContractError("Invalid diagram terminal observation.")
        for edge in self.edges:
            evaluation.consume(operations=1)
            if (
                type(edge) is not Edge
                or type(edge.source) is not int
                or type(edge.target) is not int
                or not 0 <= edge.source < len(self.states)
                or not 0 <= edge.target < len(self.states)
                or type(edge.label) is not str
            ):
                raise ContractError("A diagram edge must connect configurations in its declared coverage.")


@dataclass(frozen=True, slots=True)
class DiagramSource:
    """Read a complete finite view; extension work uses the caller's Evaluation."""

    read: Callable[[Evaluation], Diagram]


def _literal(value: object, evaluation: Evaluation) -> str:
    # Hexadecimal remains exact beyond Python's configurable decimal conversion limit.
    if type(value) is int:
        evaluation.consume(operations=1 + value.bit_length() // 64, bytes=1 + value.bit_length() // 3)
    text = safe(hex(value) if type(value) is int and value.bit_length() > 4096 else repr(value))
    evaluation.consume(bytes=len(text.encode("utf-8")))
    return text


def _symbol(domain: Type[object], index: int, evaluation: Evaluation) -> str:
    evaluation.consume(operations=1)
    values = domain.context.domain_values(domain)
    return f"#{index}" if values is None else _literal(values[index], evaluation)


def _word(domain: Type[object], indices: Sequence[int], evaluation: Evaluation) -> str:
    return " ".join(_symbol(domain, index, evaluation) for index in indices) or "ε"


def _boolean(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Diagram:
    graph, finals = read_graph(FINITE_ENUMERATION.require(snapshot), evaluation)
    edges: list[Edge] = []
    for source, (row, epsilon) in enumerate(zip(graph.rows, graph.epsilon, strict=True)):
        for predicate, target in row:
            evaluation.consume(operations=1, bytes=64)
            symbols = [_symbol(graph.algebra.domain, index, evaluation) for index in sorted(predicate.indices)]
            label = symbols[0] if len(symbols) == 1 else "{" + ", ".join(symbols) + "}"
            edges.append(Edge(source, target, label if symbols else "∅"))
        for target in epsilon:
            evaluation.consume(operations=1, bytes=64)
            edges.append(Edge(source, target, "ε"))
    evaluation.consume(bytes=32 * len(graph.rows))
    return Diagram(
        graph.initial,
        tuple(State(q in finals) for q in range(len(graph.rows))),
        tuple(edges),
        graph.scope,
    )


def _transducer(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Diagram:
    original = snapshot.body.relation
    assert isinstance(original, TransducerRelation)
    relation = original
    storage = relation.storage
    if not isinstance(storage, TransducerStorage):
        with native_errors(evaluation):
            result = native_materialize_transducer(storage, limits(evaluation))
        charge(evaluation, result.usage)
        storage = result.storage
    assert isinstance(storage, TransducerStorage)
    width = snapshot.context.domain_size(relation.schema.input)
    assert width is not None
    states: list[State] = []
    edges: list[Edge] = []
    for state in range(storage.state_count):
        with native_errors(evaluation):
            terminal = storage.terminal(state, limits(evaluation))
        charge(evaluation, terminal.usage)
        evaluation.consume(bytes=32)
        states.append(
            State(
                terminal.output is not None,
                None if terminal.output is None else _word(relation.output_symbols, terminal.output, evaluation),
            )
        )
        for label in range(width):
            evaluation.consume(operations=1)
            with native_errors(evaluation):
                step = storage.step(state, label, limits(evaluation))
            charge(evaluation, step.usage)
            if step.output is not None:
                evaluation.consume(bytes=64)
                text = (
                    _symbol(relation.schema.input, label, evaluation)
                    + " / "
                    + _word(relation.output_symbols, step.output, evaluation)
                )
                edges.append(Edge(state, step.state, text))
    return Diagram(
        storage.initial,
        tuple(states),
        tuple(edges),
        Scope.ALL_CONFIGS if isinstance(original.storage, TransducerStorage) else Scope.REACHABLE,
    )


def _weighted(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Diagram:
    original = snapshot.body.relation
    relation = original if isinstance(original, WeightedOutputRelation) else materialize_weighted(snapshot, evaluation)
    states: list[State] = []
    edges: list[Edge] = []
    for source, (row, finals) in enumerate(zip(relation.rows, relation.finals, strict=True)):
        evaluation.consume(operations=1, bytes=32)
        terminal = " + ".join(
            f"{_word(relation.output_domain, final.emission.word.indices, evaluation)}"
            f" × {_literal(final.weight, evaluation)}"
            for final in finals
        )
        states.append(State(any(final.weight > 0 for final in finals), terminal if finals else None))
        for edge in row:
            evaluation.consume(operations=1, bytes=64)
            label = "ε" if edge.input is None else _symbol(relation.domain, edge.input, evaluation)
            output = _word(relation.output_domain, edge.emission.word.indices, evaluation)
            edges.append(Edge(source, edge.target, f"{label} / {output} × {_literal(edge.weight, evaluation)}"))
    return Diagram(
        relation.initial, tuple(states), tuple(edges), Scope.ALL_CONFIGS if relation is original else Scope.REACHABLE
    )


def _source(snapshot: Snapshot[object]) -> DiagramSource | None:
    if snapshot.stage != STAGE or not isinstance(snapshot.body, MachineBody):
        return None
    # The checked body and stage recover the typed snapshot, retaining its identity and origins.
    subject = cast(Snapshot[MachineBody], snapshot)
    if snapshot.body.observation is None:
        return None
    meaning = snapshot.body.observation.meaning
    if meaning == LANGUAGE and FINITE_ENUMERATION.resolve(snapshot) is not None:
        return DiagramSource(lambda e: _boolean(subject, e))
    if meaning == WORD_FUNCTION and isinstance(snapshot.body.relation, TransducerRelation):
        return DiagramSource(lambda e: _transducer(subject, e))
    if meaning == WEIGHTED_WORDS and (
        isinstance(snapshot.body.relation, WeightedOutputRelation) or WEIGHTED_ENUMERATION.resolve(snapshot) is not None
    ):
        return DiagramSource(lambda e: _weighted(subject, e))
    return None


DIAGRAM = Capability(DefinitionKey("naughtynodes.display", "finite-config-diagram"), _source)


type _Point = tuple[int, int]
type _Step = tuple[int, int, int]

# Clockwise directions; masks represent the two neighbours of a routed cell.
_DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
_LINES = {1: "│", 2: "─", 3: "└", 4: "│", 5: "│", 6: "┌", 8: "─", 9: "┘", 10: "─", 12: "┐", 15: "─"}


def _distance(a: _Point, b: _Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _compact(
    strips: list[list[str]],
    anchors: list[int],
    span: int,
    straight: str,
    protected: set[int],
    evaluation: Evaluation,
) -> list[list[str]]:
    """Remove straight-only routing space, preserving boxes, crossings and uniform grid intervals."""
    evaluation.consume(operations=len(strips) * len(strips[0]), bytes=8 * len(strips))
    protected.update(i for anchor in anchors for i in range(anchor, anchor + span))
    removable: set[int] = set()
    start = 0
    while start < len(strips):
        if start in protected or any(c not in (" ", straight) for c in strips[start]):
            start += 1
            continue
        end = start + 1
        while end < len(strips) and end not in protected and all(c in (" ", straight) for c in strips[end]):
            end += 1
        # A blank column separates labels. A blank row separates parallel horizontal
        # strokes; a vertical stem can meet its label or arrow without extra rows.
        before, after = strips[start - 1] if start else [], strips[end] if end < len(strips) else []
        keep = straight == "─" or (
            not any(straight in strip for strip in strips[start:end])
            or (any(c in "─═" for c in before) and any(c in "─═" for c in after))
        )
        removable.update(range(start + keep, end))
        start = end
    # Compact every inter-state interval by the same amount. Busy intervals set the
    # necessary spacing, while unused outer margins need not be retained.
    gaps = [tuple(i for i in range(a + span, b) if i in removable) for a, b in zip(anchors, anchors[1:])]
    if gaps:
        count = min(map(len, gaps))
        for gap in gaps:
            removable.difference_update(gap[count:])
    return [strip for i, strip in enumerate(strips) if i not in removable]


@dataclass(frozen=True, slots=True)
class _Port:
    point: _Point
    direction: int

    def stub(self) -> tuple[_Point, ...]:
        x, y = self.point
        dx, dy = _DIRECTIONS[self.direction]
        return tuple((x + i * dx, y + i * dy) for i in range(4))


def _positions(diagram: Diagram, box: int, gap: int, evaluation: Evaluation) -> tuple[_Point, ...]:
    """Seed a balanced grid from connectivity, then shorten edges without moving the initial state."""
    count = len(diagram.states)
    evaluation.consume(operations=count, bytes=64 * (count + len(diagram.edges)))
    neighbours: list[list[int]] = [[] for _ in diagram.states]
    for edge in diagram.edges:
        evaluation.consume(operations=1)
        neighbours[edge.source].append(edge.target)
        neighbours[edge.target].append(edge.source)
    order: list[int] = []
    seen: set[int] = set()
    for seed in (diagram.initial, *range(count)):
        if seed in seen:
            continue
        queue = deque((seed,))
        seen.add(seed)
        while queue:
            evaluation.consume(operations=1)
            node = queue.popleft()
            order.append(node)
            for neighbour in neighbours[node]:
                evaluation.consume(operations=1)
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
    columns = isqrt(count - 1) + 1
    rows = (count + columns - 1) // columns
    result: list[_Point] = [(0, 0)] * count
    cursor = 0
    for row in range(rows):
        size = count // rows + (row < count % rows)
        left = gap + ((columns - size) * (box + gap) if row % 2 else 0)
        for column in range(size):
            slot = column if row % 2 == 0 else size - column - 1
            result[order[cursor]] = left + slot * (box + gap), gap + row * (1 + gap)
            cursor += 1
    if not diagram.edges:
        return tuple(result)

    # A small, bounded placement improvement keeps the grid uniform while bringing
    # connected states closer. Squared lengths discourage long diagonal connections.
    def length(a: _Point, b: _Point) -> int:
        dx, dy = (a[0] - b[0]) * (1 + gap), (a[1] - b[1]) * (box + gap)
        return dx * dx + dy * dy

    for _ in range(2):
        changed = False
        for a in range(count):
            for b in range(a + 1, count):
                if diagram.initial in (a, b):
                    continue
                evaluation.consume(operations=1 + len(neighbours[a]) + len(neighbours[b]))
                before = after = 0
                for node, other in ((a, b), (b, a)):
                    for neighbour in neighbours[node]:
                        if neighbour not in (a, b):
                            before += length(result[node], result[neighbour])
                            after += length(result[other], result[neighbour])
                if after < before:
                    result[a], result[b] = result[b], result[a]
                    changed = True
        if not changed:
            break
    return tuple(result)


class _Drawing:
    """Presentation geometry only; neither placement nor crossings add machine states."""

    def __init__(self, diagram: Diagram, evaluation: Evaluation) -> None:
        self.evaluation = evaluation
        degree = [0] * len(diagram.states)
        for edge in diagram.edges:
            evaluation.consume(operations=1)
            degree[edge.source] += 1
            degree[edge.target] += 1
        self.box = max(9, len(str(len(diagram.states) - 1)) + 5, max(degree) + 3) | 1
        gap = max(10, max(degree) + 6, len(str(len(diagram.edges))) + 8)
        self.positions = _positions(diagram, self.box, gap, evaluation)
        self.width = max(x for x, _ in self.positions) + self.box + gap
        self.height = max(y for _, y in self.positions) + 3 + gap
        evaluation.consume(operations=self.width * self.height, bytes=16 * self.width * self.height)
        self.canvas = [[" " for _ in range(self.width)] for _ in range(self.height)]
        self.blocked: set[_Point] = set()
        self.reserved: set[_Point] = set()
        self.masks: dict[_Point, int] = {}
        self.ports: list[list[_Port]] = []
        self.used: set[_Port] = set()
        self.connections: list[tuple[int, _Port, _Port]] = []
        for index, (x, y) in enumerate(self.positions):
            # Keep routing away from the box except for its own endpoint stubs.
            self.blocked.update((px, py) for px in range(x - 2, x + self.box + 2) for py in range(y - 2, y + 5))
            ports = [_Port((x + self.box - 1, y + 1), 1)]
            if index != diagram.initial:
                ports.append(_Port((x, y + 1), 3))
            offsets = sorted(range(2, self.box - 2, 2), key=lambda dx: (abs(dx - self.box // 2), dx))
            ports.extend(_Port((x + dx, y), 0) for dx in offsets)
            ports.extend(_Port((x + dx, y + 2), 2) for dx in offsets)
            self.ports.append(ports)
            for port in ports:
                self.reserved.update(port.stub())
        x, y = self.positions[diagram.initial]
        self.blocked.update((px, y + 1) for px in range(x - 4, x))

    def route(self, source: int, target: int) -> tuple[_Port, _Port, list[_Point]]:
        """Multi-source A*: forbid shared lanes, allow only perpendicular straight crossings."""

        def available(node: int) -> list[_Port]:
            return [p for p in self.ports[node] if p not in self.used]

        starts, ends = available(source), available(target)
        if source == target:
            # One endpoint suffices for a self-loop; the other must be a different port.
            starts = starts[:1]
            ends = [p for p in ends if p not in starts]
        goals = {p.stub()[-1]: p for p in ends}
        costs: dict[_Step, int] = {}
        parents: dict[_Step, _Step] = {}
        roots: dict[_Step, _Port] = {}
        pending: list[tuple[int, int, _Step]] = []

        def port_cost(port: _Port, node: int) -> int:
            return 2 * abs(port.point[0] - self.positions[node][0] - self.box // 2) if port.direction % 2 == 0 else 0

        def estimate(point: _Point) -> int:
            self.evaluation.consume(operations=len(goals))
            return min(10 * _distance(point, goal) + port_cost(port, target) for goal, port in goals.items())

        if not starts or not ends:
            raise ResourceLimit("Diagram routing has no free endpoint.")
        for port in starts:
            x, y = port.stub()[-1]
            step = (x, y, port.direction)
            self.evaluation.consume(bytes=160)
            cost = port_cost(port, source)
            costs[step], roots[step] = cost, port
            heappush(pending, (cost + estimate((x, y)), cost, step))
        while pending:
            self.evaluation.consume(operations=1)
            _, cost, step = heappop(pending)
            if costs[step] != cost:
                continue
            x, y, direction = step
            goal = goals.get((x, y))
            # The port's outer cell permits a bend into the endpoint stub, but no reversal.
            if goal is not None and direction != goal.direction:
                path = [(x, y)]
                cursor = step
                while cursor in parents:
                    self.evaluation.consume(operations=1, bytes=16)
                    cursor = parents[cursor]
                    path.append((cursor[0], cursor[1]))
                start = roots[step]
                return start, goal, [*start.stub()[:-1], *reversed(path), *reversed(goal.stub()[:-1])]
            occupied = self.masks.get((x, y), 0)
            for next_direction, (dx, dy) in enumerate(_DIRECTIONS):
                self.evaluation.consume(operations=1)
                if next_direction == (direction + 2) % 4 or (occupied and next_direction != direction):
                    continue
                nx, ny = x + dx, y + dy
                point = nx, ny
                if not 0 <= nx < self.width or not 0 <= ny < self.height:
                    continue
                if point in self.blocked:
                    continue
                if point in self.reserved:
                    endpoint = goals.get(point)
                    if endpoint is None or next_direction == endpoint.direction:
                        continue
                mask = self.masks.get(point, 0)
                # Crossing a corner, arrow or another crossing would obscure connectivity.
                if mask and mask != (10 if next_direction % 2 == 0 else 5):
                    continue
                updated = cost + 10 + (6 if next_direction != direction else 0) + (40 if mask else 0)
                neighbour = nx, ny, next_direction
                if updated < costs.get(neighbour, updated + 1):
                    self.evaluation.consume(bytes=160)
                    costs[neighbour] = updated
                    parents[neighbour], roots[neighbour] = step, roots[step]
                    heappush(pending, (updated + estimate(point), updated, neighbour))
        raise ResourceLimit("Diagram routing could not separate all transitions within its drawing area.")

    def connect(self, index: int, edge: Edge) -> None:
        start, end, path = self.route(edge.source, edge.target)
        self.used.update((start, end))
        self.connections.append((index, start, end))
        for a, b in zip(path, path[1:]):
            self.evaluation.consume(operations=1, bytes=32)
            direction = _DIRECTIONS.index((b[0] - a[0], b[1] - a[1]))
            self.masks[a] = self.masks.get(a, 0) | (1 << direction)
            self.masks[b] = self.masks.get(b, 0) | (1 << ((direction + 2) % 4))
        # End stubs and labels must not later become a crossing or another edge's lane.
        self.blocked.update(start.stub())
        self.blocked.update(end.stub())
        self.label(f"e{index}", path)

    def label(self, text: str, path: list[_Point]) -> None:
        middle = len(path) // 2
        # Beside the middle of a line, with a blank cell separating text and line.
        for i in sorted(range(3, len(path) - 3), key=lambda i: abs(i - middle)):
            x, y = path[i]
            candidates = ((x - len(text) // 2, y - 1), (x + 2, y), (x - len(text) - 1, y), (x, y + 1))
            for left, top in candidates:
                self.evaluation.consume(operations=len(text))
                # Reserve one blank column on each side, so IDs never read as e0e1.
                cells = [(left + offset, top) for offset in range(-1, len(text) + 1)]
                if all(
                    0 <= px < self.width
                    and 0 <= py < self.height
                    and p not in self.blocked
                    and p not in self.reserved
                    and p not in self.masks
                    for p in cells
                    for px, py in (p,)
                ):
                    self.evaluation.consume(bytes=16 * len(cells))
                    self.canvas[top][left : left + len(text)] = text
                    self.blocked.update(cells)
                    return
        raise ResourceLimit("Diagram routing could not place a transition label without obscuring another element.")

    def finish(self, diagram: Diagram) -> list[str]:
        for (x, y), bits in self.masks.items():
            self.canvas[y][x] = _LINES[bits]
        for index, ((x, y), state) in enumerate(zip(self.positions, diagram.states, strict=True)):
            upper, lower, side, line = ("╔╗", "╚╝", "║", "═") if state.accepting else ("╭╮", "╰╯", "│", "─")
            rows = (
                upper[0] + line * (self.box - 2) + upper[1],
                side + f"q{index}".center(self.box - 2) + side,
                lower[0] + line * (self.box - 2) + lower[1],
            )
            for offset, row in enumerate(rows):
                self.canvas[y + offset][x : x + self.box] = row
            if index == diagram.initial:
                self.canvas[y + 1][x - 3 : x] = "──▶"
        for index, start, end in self.connections:
            edge = diagram.edges[index]
            for node, port in ((edge.source, start), (edge.target, end)):
                x, y = port.point
                self.canvas[y][x] = ("╧╟╤╢" if diagram.states[node].accepting else "┴├┬┤")[port.direction]
            x, y = end.stub()[1]
            self.canvas[y][x] = "▼◀▲▶"[end.direction]
        # Route with clearance, then compact only featureless strips. State boxes,
        # edge IDs, arrowheads, bends and both sides of a crossing remain intact.
        crossings = [point for point, bits in self.masks.items() if bits == 15]
        rows = _compact(
            self.canvas,
            sorted({y for _, y in self.positions}),
            3,
            "│",
            {y + offset for _, y in crossings for offset in (-1, 0, 1)},
            self.evaluation,
        )
        self.evaluation.consume(bytes=8 * self.width * len(rows))
        columns = _compact(
            [list(column) for column in zip(*rows, strict=True)],
            sorted({x for x, _ in self.positions}),
            self.box,
            "─",
            {x + offset for x, _ in crossings for offset in (-1, 0, 1)}
            | set(range(self.positions[diagram.initial][0] - 3, self.positions[diagram.initial][0])),
            self.evaluation,
        )
        lines = ["".join(row).rstrip() for row in zip(*columns, strict=True)]
        while lines and not lines[-1]:
            lines.pop()
        while lines and not lines[0]:
            lines.pop(0)
        left = min((len(line) - len(line.lstrip()) for line in lines if line), default=0)
        return [line[left:] for line in lines]


_LEGEND = (
    "──▶ initial   ╔═╗ accepting/terminal   ε empty word",
    "Crossings interrupt vertical lines; eN identifies one transition.",
)
_DECORATION = re.compile(r"q\d+|e\d+|[▶◀▲▼]|[╔╗╚╝═║╧╤╢╟]+")


def _picture(diagram: Diagram, evaluation: Evaluation, *, color: bool = False) -> tuple[str, ...]:
    diagram.validate(evaluation)
    drawing = _Drawing(diagram, evaluation)
    order = sorted(
        range(len(diagram.edges)),
        key=lambda i: _distance(drawing.positions[diagram.edges[i].source], drawing.positions[diagram.edges[i].target]),
    )
    for index in order:
        drawing.connect(index, diagram.edges[index])

    def decorate(match: re.Match[str]) -> str:
        text = match[0]
        style = (
            Style.TITLE
            if text.startswith("q")
            else Style.ORIGINAL
            if text.startswith("e")
            else Style.NOTICE
            if text in "▶◀▲▼"
            else Style.ACCEPTING
        )
        return paint(text, style, color)

    return tuple(_DECORATION.sub(decorate, line) if color else line for line in drawing.finish(diagram))


def _annotations(diagram: Diagram, color: bool = False) -> tuple[str, ...]:
    lines = [paint("Transitions", Style.TITLE, color)]
    lines.extend(
        f"  e{i}  q{edge.source} ── {safe(edge.label)} ──▶ q{edge.target}" for i, edge in enumerate(diagram.edges)
    )
    if not diagram.edges:
        lines.append("  (none)")
    terminals = [(i, state.terminal) for i, state in enumerate(diagram.states) if state.terminal]
    if terminals:
        lines.extend(("", paint("Terminal outputs", Style.TITLE, color)))
        lines.extend(f"  q{i} / {safe(terminal)}" for i, terminal in terminals)
    return tuple(lines)


def render(diagram: Diagram, evaluation: Evaluation) -> tuple[str, ...]:
    """Standalone plain diagram, legend and exact transition observations."""
    return (*_picture(diagram, evaluation), "", *_LEGEND, "", *_annotations(diagram))


def _same_diagram(left: Diagram, right: Diagram, evaluation: Evaluation) -> bool:
    """Ignore a DFA's numbering and row order, without performing semantic equivalence analysis."""
    evaluation.consume(operations=1)
    if len(left.states) != len(right.states) or len(left.edges) != len(right.edges):
        return False
    evaluation.consume(operations=len(left.states) + len(left.edges))
    if left.initial == right.initial and left.states == right.states and left.edges == right.edges:
        return True
    evaluation.consume(bytes=96 * len(left.states) + 32 * len(left.edges))
    rows: list[list[list[Edge]]] = []
    for diagram in (left, right):
        table: list[list[Edge]] = [[] for _ in diagram.states]
        for edge in diagram.edges:
            evaluation.consume(operations=1)
            table[edge.source].append(edge)
        for row in table:
            evaluation.consume(operations=len(row) * max(1, len(row).bit_length()))
            row.sort(key=lambda edge: edge.label)
            if any(a.label == b.label for a, b in zip(row, row[1:])):
                # Ambiguous display labels cannot establish an unchanged rooted graph.
                return False
        rows.append(table)
    forward, backward = {left.initial: right.initial}, {right.initial: left.initial}
    pending = deque(((left.initial, right.initial),))
    while pending:
        a, b = pending.popleft()
        evaluation.consume(operations=1)
        if left.states[a] != right.states[b] or len(rows[0][a]) != len(rows[1][b]):
            return False
        for lhs, rhs in zip(rows[0][a], rows[1][b], strict=True):
            evaluation.consume(operations=1)
            if lhs.label != rhs.label:
                return False
            if lhs.target in forward:
                if forward[lhs.target] != rhs.target:
                    return False
            elif rhs.target in backward:
                return False
            else:
                forward[lhs.target], backward[rhs.target] = rhs.target, lhs.target
                pending.append((lhs.target, rhs.target))
    # A minimized result is reachable; do not infer identity for an unvisited component.
    return len(forward) == len(left.states)


def _contents(diagram: Diagram, evaluation: Evaluation, color: bool) -> tuple[str, ...]:
    coverage = "all configurations" if diagram.scope is Scope.ALL_CONFIGS else "reachable configurations"
    return (
        f"{len(diagram.states)} states · {len(diagram.edges)} transitions",
        paint(coverage, Style.MUTED, color),
        "",
        *_picture(diagram, evaluation, color=color),
        "",
        *_annotations(diagram, color),
    )


def _frame(
    title: str, contents: tuple[str, ...], height: int, style: Style, evaluation: Evaluation, color: bool
) -> tuple[str, ...]:
    width = max(cell_width(title) + 2, *(cell_width(line) for line in contents))
    evaluation.consume(operations=(width + 4) * (height + 2), bytes=4 * (width + 4) * (height + 2))
    top = paint("╭─ " + title + " " + "─" * (width - cell_width(title) - 1) + "╮", style, color)
    side = paint("│", style, color)
    lines = [top]
    for index in range(height):
        line = contents[index] if index < len(contents) else ""
        lines.append(side + " " + line + " " * (width - cell_width(line)) + " " + side)
    lines.append(paint("╰" + "─" * (width + 2) + "╯", style, color))
    return tuple(lines)


def _properties(
    value: object, source: MachineIR, checks: Checkers, evaluation: Evaluation, color: bool
) -> tuple[str, ...]:
    lines = [paint("Properties of the original machine (✓ Proven · ✗ Refuted · ? Unknown)", Style.TITLE, color)]
    claims: tuple[Property[object], ...] = (
        FiniteAlphabet,
        FiniteControl,
        FiniteConfigurations,
        FiniteConfigurations.within(Scope.REACHABLE),
        Enumerable,
        Deterministic,
        EpsilonFree,
        Complete,
        Accessible,
        Coaccessible,
        Acyclic,
        Terminating,
    )
    if source.observation is not None and source.observation.meaning != LANGUAGE:
        claims = (*claims, Functional, Unambiguous, Sequential)
    declaration: object = getattr(value, "__model__", None)
    extra: set[Property[object]] = set()
    if isinstance(declaration, Declaration):
        extra.update(declaration.requirements)
    if isinstance(value, EvidenceSource):
        extra.update(proof.property for proof in value.proofs)
    claims = tuple(dict.fromkeys((*claims, *sorted(extra, key=lambda p: (str(p.definition), p.scope.value)))))
    for claim in claims:
        with evaluation.allowance(ResourceBudget(max_operations=50_000, max_bytes=4 * 1024 * 1024)):
            result = checks.evaluate(source, claim, evaluation)
        scope = "all" if claim.scope is Scope.ALL_CONFIGS else "reachable"
        status, style = (
            ("✓", Style.SUCCESS)
            if isinstance(result, Proven)
            else ("✗", Style.FAILURE)
            if isinstance(result, Refuted)
            else ("?", Style.NOTICE)
        )
        reason = "" if isinstance(result, Proven) else " — " + safe(result.reason)
        name = claim.definition.name if claim.definition.namespace == "naughtynodes" else str(claim.definition)
        lines.append(f"  {paint(status, style, color)} {safe(name)} [{scope}]{reason}")
    return tuple(lines)


def inspect_model(value: object, title: str, evaluation: Evaluation, *, color: bool = False) -> tuple[str, ...]:
    if not isinstance(value, IRFacade) or not isinstance(value.ir, MachineIR):
        raise ContractError("show expects an acceptor/recognizer or transducer model with a MachineIR.")
    source = value.ir
    if source.observation is None or source.observation.meaning not in (LANGUAGE, WORD_FUNCTION, WEIGHTED_WORDS):
        raise ContractError("show supports finite-word recognition and word-output transducers.")
    runtime: object = getattr(value, "runtime", None)
    if runtime is None:
        planner, checks = configure(meaning=source.observation.meaning)
    elif isinstance(runtime, Execution):
        planner, checks = runtime.planner, runtime.checkers
    else:
        raise ContractError("The model runtime must supply its Execution registry.")
    if isinstance(value, EvidenceSource):
        for proof in value.proofs:
            checks.adopt(source, proof, evaluation)
    capability = planner.providers.extend(STAGE, DIAGRAM)
    target = source
    if capability.resolve(evaluation.snapshot(source)) is None:
        required: Capability[object, object] = capability
        if source.observation.meaning == LANGUAGE:
            required = FINITE_TABLE
        elif source.observation.meaning == WORD_FUNCTION:
            required = SUBSEQUENTIAL
        target = prepare_finite(source, required, planner, checks, evaluation, PlanCache())
    diagram = capability.prepare(evaluation.snapshot(target), evaluation, lambda provider, e: provider.read(e))
    contents = _contents(diagram, evaluation, color)
    properties = _properties(value, source, checks, evaluation, color)
    # Complete the original display first. Optional minimization may use only the
    # remaining request budget; failed work never hides the usable original panel.
    panels = _frame("Original", contents, len(contents), Style.ORIGINAL, evaluation, color)
    status = "Minimization: unavailable for this observation."
    if source.observation.meaning == LANGUAGE:
        try:
            minimized = minimize(target, planner=planner, checkers=checks)
            result = capability.prepare(
                evaluation.snapshot(minimized), evaluation, lambda provider, e: provider.read(e)
            )
            result.validate(evaluation)
            if _same_diagram(diagram, result, evaluation):
                status = "Minimization: unchanged."
            else:
                right = _contents(result, evaluation, color)
                height = max(len(contents), len(right))
                lhs = (
                    panels
                    if height == len(contents)
                    else _frame("Original", contents, height, Style.ORIGINAL, evaluation, color)
                )
                rhs = _frame("Minimized", right, height, Style.MINIMIZED, evaluation, color)
                evaluation.consume(
                    operations=len(lhs), bytes=sum(len(a) + len(b) + 2 for a, b in zip(lhs, rhs, strict=True))
                )
                panels = tuple(a + "  " + b for a, b in zip(lhs, rhs, strict=True))
                status = ""
        except (MissingImplementation, PreconditionError, ResourceLimit) as error:
            error.raise_if_cleanup_failed()
            status = "Minimization not shown: " + safe(str(error)[:240])
    lines = [paint(safe(title), Style.TITLE, color)]
    if target is not source:
        lines.append("Prepared finite representation; properties below refer to the original machine.")
    lines.extend(("", *panels, "", *(paint(line, Style.MUTED, color) for line in _LEGEND)))
    if status:
        lines.extend(("", paint(status, Style.MUTED, color)))
    lines.extend(("", *properties))
    return tuple(lines)
