"""Finite word-relation analyses over algorithm views, independent of any IR stage."""

from dataclasses import dataclass

from naughtynodes.foundation import Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.properties import Assessment, Verdict


@dataclass(frozen=True, slots=True)
class OutputArc:
    label: int
    output: tuple[int, ...]
    target: int


@dataclass(frozen=True, slots=True)
class OutputGraph:
    """Positive-support paths with explicit terminal choices; multiplicity is structural."""

    domain: Type[object]
    output_domain: Type[object]
    initial: int
    rows: tuple[tuple[OutputArc, ...], ...]
    finals: tuple[tuple[tuple[int, ...], ...], ...]

    def __post_init__(self) -> None:
        width = self.domain.context.domain_size(self.domain)
        outputs = self.output_domain.context.domain_size(self.output_domain)
        if (
            width is None
            or outputs is None
            or self.domain.context is not self.output_domain.context
            or type(self.initial) is not int
            or not 0 <= self.initial < len(self.rows)
            or type(self.rows) is not tuple
            or type(self.finals) is not tuple
            or len(self.rows) != len(self.finals)
        ):
            raise ContractError("Output analysis requires matching finite control and symbol domains.")
        for row, finals in zip(self.rows, self.finals, strict=True):
            if type(row) is not tuple or type(finals) is not tuple:
                raise ContractError("Output analysis graphs must be immutable.")
            for arc in row:
                if (
                    type(arc.label) is not int
                    or not 0 <= arc.label < width
                    or type(arc.target) is not int
                    or not 0 <= arc.target < len(self.rows)
                ):
                    raise ContractError("Invalid output analysis edge.")
            for word in (*finals, *(arc.output for arc in row)):
                if type(word) is not tuple or any(type(v) is not int or not 0 <= v < outputs for v in word):
                    raise ContractError("Output analysis words must use the declared output domain.")


@dataclass(frozen=True, slots=True)
class OutputAnalysis:
    functional: Assessment
    unambiguous: Assessment
    visited: int


def sequential(graph: OutputGraph, evaluation: Evaluation) -> Assessment:
    """Construct a finite subsequential realization by merging identical choices.

    Conflicting transitions may still admit another realization. Failure of
    this sufficient construction is Unknown, never a proof of nonsequentiality.
    The caller must bind a word observation without discarding path weights.
    """
    evaluation.consume(states=1, bytes=96)
    pending, seen = [graph.initial], {graph.initial}
    while pending:
        state = pending.pop()
        evaluation.consume(operations=1, bytes=64)
        row: dict[int, OutputArc] = {}
        finals = graph.finals[state]
        for index, word in enumerate(finals):
            evaluation.consume(operations=1 + len(word))
            if index and word != finals[0]:
                return Assessment(Verdict.UNKNOWN, "Terminal choices require a different subsequential construction.")
        for arc in graph.rows[state]:
            evaluation.consume(operations=1 + len(arc.output))
            previous = row.get(arc.label)
            if previous is not None and previous != arc:
                return Assessment(Verdict.UNKNOWN, "Conflicting word transitions require another construction.")
            if previous is None:
                evaluation.consume(bytes=48)
                row[arc.label] = arc
            if arc.target not in seen:
                evaluation.consume(states=1, bytes=40)
                seen.add(arc.target)
                pending.append(arc.target)
    return Assessment(Verdict.PROVEN)


type Pair = tuple[int, int, bool]
type Edge = tuple[int, int, int, OutputArc, OutputArc, int, int]
type Delay = tuple[tuple[int, ...], tuple[int, ...], bool]


@dataclass(frozen=True, slots=True)
class WordWitness:
    """Two finite runs, bound to their immutable graph and nominal symbol domains.

    Path discovery and output equality use indices. Decoding is a separate,
    optional observation; it cannot change the established verdict.
    """

    graph: OutputGraph
    input: tuple[int, ...]
    left_path: tuple[tuple[int, int], ...]
    right_path: tuple[tuple[int, int], ...]
    left_terminal: tuple[int, int]
    right_terminal: tuple[int, int]

    def outputs(self, evaluation: Evaluation) -> tuple[tuple[int, ...], tuple[int, ...]]:
        def replay(path: tuple[tuple[int, int], ...], terminal: tuple[int, int]) -> tuple[int, ...]:
            if len(path) != len(self.input):
                raise ContractError("A witness path must consume its entire input.")
            state = self.graph.initial
            output: list[int] = []
            for symbol, (location, edge) in zip(self.input, path, strict=True):
                evaluation.consume(operations=1)
                if location != state or not 0 <= edge < len(self.graph.rows[state]):
                    raise ContractError("Witness edge does not continue the run.")
                arc = self.graph.rows[state][edge]
                if arc.label != symbol:
                    raise ContractError("Witness paths do not consume the same input.")
                evaluation.consume(operations=len(arc.output), bytes=8 * len(arc.output))
                output.extend(arc.output)
                state = arc.target
            location, choice = terminal
            if location != state or not 0 <= choice < len(self.graph.finals[state]):
                raise ContractError("Witness terminal does not complete the run.")
            suffix = self.graph.finals[state][choice]
            evaluation.consume(operations=len(suffix), bytes=8 * (len(output) + 2 * len(suffix)))
            return (*output, *suffix)

        return replay(self.left_path, self.left_terminal), replay(self.right_path, self.right_terminal)

    def decode(self, evaluation: Evaluation) -> dict[str, object]:
        """Present semantic values without restricting them to IR attribute types."""

        def symbols(domain: Type[object], indices: tuple[int, ...]) -> tuple[object, ...]:
            values = domain.context.domain_values(domain)
            if values is None:
                raise MissingImplementation("No semantic symbol decoder is bound to this witness domain.")
            evaluation.consume(operations=len(indices), bytes=8 * len(indices))
            return tuple(values[index] for index in indices)

        left, right = self.outputs(evaluation)
        evaluation.consume(bytes=96 + 8 * (len(self.left_path) + len(self.right_path) + 2))
        return {
            "input": symbols(self.graph.domain, self.input),
            "left_output": symbols(self.graph.output_domain, left),
            "right_output": symbols(self.graph.output_domain, right),
            "left_path": (*self.left_path, (self.left_terminal[0], "terminal", self.left_terminal[1])),
            "right_path": (*self.right_path, (self.right_terminal[0], "terminal", self.right_terminal[1])),
        }


@dataclass(frozen=True, slots=True)
class PairedRuns:
    """Finite paired control, independent of output delay or its boundedness."""

    graph: OutputGraph
    nodes: tuple[Pair, ...]
    previous: tuple[Edge | None, ...]
    edges: tuple[tuple[Edge, ...], ...]
    completion: tuple[Edge | None, ...]
    useful: frozenset[int]

    def prefix(self, node: int, evaluation: Evaluation) -> list[Edge]:
        path: list[Edge] = []
        while (edge := self.previous[node]) is not None:
            evaluation.consume(operations=1, bytes=8)
            path.append(edge)
            node = edge[0]
        path.reverse()
        return path

    def finish(self, node: int, evaluation: Evaluation) -> tuple[list[Edge], int]:
        path: list[Edge] = []
        while (edge := self.completion[node]) is not None:
            evaluation.consume(operations=1, bytes=8)
            path.append(edge)
            node = edge[1]
        return path, node

    def witness(self, path: list[Edge], end: int, ai: int, bi: int, evaluation: Evaluation) -> WordWitness:
        word: list[int] = []
        a_path: list[tuple[int, int]] = []
        b_path: list[tuple[int, int]] = []
        for before, _after, label, _a, _b, a_index, b_index in path:
            evaluation.consume(operations=1, bytes=72)
            word.append(label)
            a_path.append((self.nodes[before][0], a_index))
            b_path.append((self.nodes[before][1], b_index))
        left_state, right_state, _ = self.nodes[end]
        evaluation.consume(bytes=64 + 24 * len(path))
        return WordWitness(self.graph, tuple(word), tuple(a_path), tuple(b_path), (left_state, ai), (right_state, bi))


def paired_runs(graph: OutputGraph, evaluation: Evaluation) -> PairedRuns:
    rows: list[dict[int, list[tuple[int, OutputArc]]]] = []
    evaluation.consume(bytes=64 * len(graph.rows), operations=len(graph.rows))
    for row in graph.rows:
        index: dict[int, list[tuple[int, OutputArc]]] = {}
        for i, arc in enumerate(row):
            evaluation.consume(operations=1, bytes=40)
            index.setdefault(arc.label, []).append((i, arc))
        rows.append(index)
    root: Pair = graph.initial, graph.initial, False
    evaluation.consume(states=1, bytes=112)
    nodes: list[Pair] = [root]
    indices: dict[Pair, int] = {root: 0}
    previous: list[Edge | None] = [None]
    edges: list[list[Edge]] = [[]]
    incoming: list[list[Edge]] = [[]]
    completion: list[Edge | None] = [None]
    useful: set[int] = set()
    for number, (a, b, diverged) in enumerate(nodes):
        evaluation.consume(operations=1, bytes=64)
        if graph.finals[a] and graph.finals[b]:
            useful.add(number)
        for label, arcs in rows[a].items():
            for ai, left in arcs:
                for bi, right in rows[b].get(label, ()):
                    evaluation.consume(operations=1, transitions=1, bytes=80)
                    following: Pair = left.target, right.target, diverged or (a, ai) != (b, bi)
                    fresh = following not in indices
                    target = len(nodes) if fresh else indices[following]
                    edge: Edge = number, target, label, left, right, ai, bi
                    if fresh:
                        evaluation.consume(states=1, bytes=112)
                        indices[following] = target
                        nodes.append(following)
                        previous.append(edge)
                        edges.append([])
                        incoming.append([])
                        completion.append(None)
                    edges[number].append(edge)
                    incoming[target].append(edge)
    # One finite common accepting suffix per useful pair; dead branches impose no output obligation.
    work = sorted(useful)
    evaluation.consume(bytes=8 * len(work))
    for node in work:
        for edge in incoming[node]:
            evaluation.consume(operations=1)
            before = edge[0]
            if before not in useful:
                evaluation.consume(bytes=32)
                useful.add(before)
                completion[before] = edge
                work.append(before)
    evaluation.consume(operations=len(nodes), bytes=40 * len(nodes) + 8 * sum(map(len, edges)))
    return PairedRuns(
        graph, tuple(nodes), tuple(previous), tuple(tuple(row) for row in edges), tuple(completion), frozenset(useful)
    )


def unambiguous(runs: PairedRuns, evaluation: Evaluation) -> Assessment:
    for index, node in enumerate(runs.nodes):
        evaluation.consume(operations=1)
        left, right = runs.graph.finals[node[0]], runs.graph.finals[node[1]]
        if left and right and (node[2] or len(left) > 1 or len(right) > 1):
            ai, bi = (0, 0) if node[2] else (0, 1)
            return Assessment(
                Verdict.REFUTED,
                "The same input has two accepting paths.",
                runs.witness(runs.prefix(index, evaluation), index, ai, bi, evaluation),
            )
    return Assessment(Verdict.PROVEN)


def functional(runs: PairedRuns, evaluation: Evaluation) -> Assessment:
    def concat(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
        evaluation.consume(operations=len(a) + len(b), bytes=8 * (len(a) + len(b)))
        return a + b

    def advance(delay: Delay, left: tuple[int, ...], right: tuple[int, ...]) -> Delay:
        if delay[2]:
            return (), (), True
        a, b = concat(delay[0], left), concat(delay[1], right)
        n = 0
        while n < min(len(a), len(b)):
            evaluation.consume(operations=1)
            if a[n] != b[n]:
                return (), (), True
            n += 1
        evaluation.consume(bytes=8 * (len(a) + len(b) - 2 * n))
        return a[n:], b[n:], False

    def refuted(witness: WordWitness) -> Assessment:
        return Assessment(Verdict.REFUTED, "The same input has two different outputs.", witness)

    # A common accepting suffix admits at most one reduced prefix delay: cancel
    # the common suffix of its two outputs. Thus one representative per useful
    # control pair suffices, including cycles; different delays yield a witness
    # by appending that same suffix to one of the two prefixes.
    delays: dict[int, Delay] = {}
    empty: Delay = (), (), False
    for node, edge in enumerate(runs.previous):
        if node not in runs.useful:
            continue
        evaluation.consume(operations=1, bytes=48)
        delays[node] = empty if edge is None else advance(delays[edge[0]], edge[3].output, edge[4].output)
    for node, delay in delays.items():
        a, b, _ = runs.nodes[node]
        for ai, left in enumerate(runs.graph.finals[a]):
            for bi, right in enumerate(runs.graph.finals[b]):
                evaluation.consume(operations=1)
                if advance(delay, left, right) != empty:
                    return refuted(runs.witness(runs.prefix(node, evaluation), node, ai, bi, evaluation))
        for edge in runs.edges[node]:
            evaluation.consume(operations=1)
            following = edge[1]
            if following not in delays:
                continue
            alternative = advance(delay, edge[3].output, edge[4].output)
            expected = delays[following]
            evaluation.consume(operations=1 + sum(map(len, alternative[:2])) + sum(map(len, expected[:2])))
            if alternative == expected:
                continue
            suffix, end = runs.finish(following, evaluation)
            for prefix in (runs.prefix(following, evaluation), [*runs.prefix(node, evaluation), edge]):
                witness = runs.witness([*prefix, *suffix], end, 0, 0, evaluation)
                left_output, right_output = witness.outputs(evaluation)
                if left_output != right_output:
                    return refuted(witness)
            raise ContractError("Distinct useful output delays must have a distinguishing accepting suffix.")
    return Assessment(Verdict.PROVEN)


def analyze(graph: OutputGraph, evaluation: Evaluation) -> OutputAnalysis:
    """Separate path uniqueness from word equality over the shared finite paired-run graph."""
    runs = paired_runs(graph, evaluation)
    paths = unambiguous(runs, evaluation)
    words = Assessment(Verdict.PROVEN) if paths.verdict is Verdict.PROVEN else functional(runs, evaluation)
    return OutputAnalysis(words, paths, len(runs.nodes))
