"""The viewer retains observation distinctions and uses the model's actual host registry."""

import re
import sys
from collections import Counter
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from nn_demo.symbolic import INTERVAL_ENUMERATION, SymbolicBuilder, execution

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.cli import load, main
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.labels import read_graph
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import (
    ExistentialAcceptor,
    FunctionalWordTransducer,
    LanguageRecognizer,
    RegisterTransducer,
    WeightedTransducer,
)
from naughtynodes.properties import Assessment, Checker, Checkers, Property, Verdict
from naughtynodes.standard import acceptance
from naughtynodes.terminal import Style, cell_width, color_enabled, crop, paint, safe, show, unstyle
from naughtynodes.visualization import DIAGRAM, Diagram, DiagramSource, Edge, State, inspect_model, render


def test_finite_recognition_keeps_epsilon_unreachable_states_and_original_checks() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, final, _unreachable = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=final)
        b.transition(source=final, input=b.symbol("b"), target=final)
        source = LanguageRecognizer[str].view(b.finish())
    lines = inspect_model(source, "test:recognizer", Evaluation())
    text = "\n".join(lines)
    assert "3 states · 2 transitions" in text and "all configurations" in text
    assert "q0 ── ε ──▶ q1" in text and "q2" in text
    assert "✗ accessible [all]" in text
    assert "✗ epsilon-free [all]" in text
    assert "✓ terminating [all]" in text
    assert "(✓ Proven · ✗ Refuted · ? Unknown)" in text
    assert not any(re.match(r"\s+[✓✗?] (Proven|Refuted|Unknown)\b", line) for line in lines)
    assert "Terminal outputs" not in text
    assert source.accepts(()) and source.accepts(("b",))


def test_word_outputs_empty_output_rejection_and_terminal_suffix_are_distinct() -> None:
    domain = FiniteSymbols[str](("a",))
    output = FiniteSymbols[str](("甲", "乙"), context=domain.context)
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=output) as b:
        start, empty, final = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(empty)
        b.set_final(final, output=b.word(("乙",)))
        b.transition(source=start, input=b.symbol("a"), output=b.word(()), target=empty)
        b.transition(source=empty, input=b.symbol("a"), output=b.word(("甲",)), target=final)
        source = b.finish()
    request = Evaluation()
    diagram = DIAGRAM.require(request.snapshot(source)).read(request)
    assert [s.terminal for s in diagram.states] == [None, "ε", "'乙'"]
    text = "\n".join(inspect_model(source, "test:word", request))
    assert "q0 ── 'a' / ε ──▶ q1" in text and "q1 ── 'a' / '甲' ──▶ q2" in text
    assert "q1 / ε" in text and "q2 / '乙'" in text and "q0 /" not in text
    assert "✓ functional [reachable]" in text


def test_weighted_display_retains_zero_weights_and_epsilon_structure() -> None:
    domain = FiniteSymbols[str](("a",))
    output = FiniteSymbols[str](("X",), context=domain.context)
    with WeightedTransducer.builder(input_domain=domain, output_domain=output) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final, output=b.word(("X",)), weight=7)
        b.transition(source=start, input=None, output=b.word(()), target=final, weight=0)
        b.transition(source=start, input=b.symbol("a"), output=b.word(("X",)), target=final, weight=2**200)
        source = b.finish()
    text = "\n".join(inspect_model(source, "weighted", Evaluation()))
    assert "ε / ε × 0" in text and str(2**200) in text and "q1 / 'X' × 7" in text


def test_zero_weight_terminal_and_large_integer_rendering() -> None:
    domain = FiniteSymbols[str](("a",))
    output = FiniteSymbols[str](("X",), context=domain.context)
    with WeightedTransducer.builder(input_domain=domain, output_domain=output) as b:
        start = b.state()
        b.set_initial(start)
        b.set_final(start, weight=0)
        b.transition(source=start, input=b.symbol("a"), output=b.word(()), target=start, weight=2**20_000)
        source = b.finish()
    request = Evaluation()
    diagram = DIAGRAM.require(request.snapshot(source)).read(request)
    assert not diagram.states[0].accepting and diagram.states[0].terminal == "ε × 0"
    assert hex(2**20_000) in "\n".join(render(diagram, request))


def test_lazy_product_is_enumerated_without_claiming_all_config_coverage(acceptor: ExistentialAcceptor[str]) -> None:
    product = automata.product(acceptor, acceptor)
    assert not product.ir.reference.cached
    lines = inspect_model(product, "product", Evaluation())
    assert "reachable configurations" in "\n".join(lines)
    assert "Properties of the original machine" in "\n".join(lines)


def test_finite_preparation_uses_semantic_capabilities_without_requiring_ui_registration() -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterTransducer.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q, target=q, guard=b.symbol("a"), updates={"n": b.field("n")}, output=b.emit(b.symbol_value("a"))
        )
        source = b.finish(accept=b.at_end())
    text = "\n".join(inspect_model(source, "register-output", Evaluation(ResourceBudget(max_operations=100_000))))
    assert "Prepared finite representation" in text
    assert "'a' / 'a'" in text and "q0 / ε" in text
    assert source.transduce(("a",)) == ("a",)


def test_empty_graph_and_failed_render_do_not_change_the_input() -> None:
    diagram = Diagram(0, (State(True),), ())
    text = "\n".join(render(diagram, Evaluation()))
    assert "╔" in text and "(none)" in text and "──▶" in text
    with pytest.raises(ResourceLimit):
        render(diagram, Evaluation(ResourceBudget(max_bytes=0)))
    assert diagram.states[0].accepting
    with pytest.raises(ContractError):
        render(replace(diagram, edges=(Edge(0, 9, "bad"),)), Evaluation())


def drawing_lines(diagram: Diagram) -> tuple[str, ...]:
    lines = render(diagram, Evaluation(ResourceBudget(max_operations=1_000_000, max_bytes=64 * 1024 * 1024)))
    return lines[: next(i for i, line in enumerate(lines) if line.startswith("──▶ initial")) - 1]


def test_showcase_keeps_only_the_label_and_arrow_between_q1_and_q2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    lines = inspect_model(load("examples.showcase:acceptor"), "showcase", Evaluation())
    top = next(i for i, line in enumerate(lines) if line.startswith("╭─ Original"))
    width = lines[top].index("╮") + 1
    bottom = next(i for i in range(top + 1, len(lines)) if lines[i].startswith("╰"))
    contents = tuple(line[2 : width - 2].rstrip() for line in lines[top + 1 : bottom])
    picture = contents[3 : contents.index("Transitions") - 1]
    positions = {int(m[1]): (m.start(), y) for y, line in enumerate(picture) for m in re.finditer(r"q(\d+)", line)}
    assert positions[1][0] == positions[2][0]
    assert positions[2][1] - positions[1][1] == 5  # Two intervening rows: the edge ID and arrowhead.
    assert len(picture) <= 12 and max(map(len, picture)) <= 32
    assert "──▶" in "\n".join(picture)
    assert Counter(re.findall(r"e\d+", "\n".join(picture))) == Counter(("e0", "e1", "e2"))


def test_changed_minimization_is_framed_to_the_right_and_keeps_original_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    lines = inspect_model(load("examples.showcase:acceptor"), "showcase", Evaluation())
    top = next(i for i, line in enumerate(lines) if line.startswith("╭─ Original"))
    bottom = next(i for i in range(top + 1, len(lines)) if lines[i].startswith("╰"))
    assert lines[top].index("Minimized") > lines[top].index("Original")
    assert "3 states · 3 transitions" in lines[top + 1] and "2 states · 2 transitions" in lines[top + 1]
    assert len({cell_width(line) for line in lines[top : bottom + 1]}) == 1
    text = "\n".join(lines)
    assert "q0 ── ε ──▶ q1" in text and "q0 ── 'a' ──▶ q0" in text
    assert "✗ deterministic [all] — Epsilon transition." in text
    assert "✓ deterministic [all]" not in text


def test_already_minimal_machine_does_not_add_a_panel_just_for_renumbering() -> None:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols(("a",))) as b:
        final, middle, start = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.symbol("a"), target=middle)
        b.transition(source=middle, input=b.symbol("a"), target=final)
        machine = b.finish()
    text = "\n".join(inspect_model(machine, "renumbered", Evaluation()))
    assert "Minimization: unchanged." in text
    assert "╭─ Minimized" not in text
    assert "3 states · 2 transitions" in text


def test_minimization_budget_exhaustion_retains_original_and_accounts_for_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    request = Evaluation(ResourceBudget(max_states=3))
    text = "\n".join(inspect_model(load("examples.showcase:acceptor"), "limited", request))
    assert "╭─ Original" in text and "╭─ Minimized" not in text
    assert "Minimization not shown: Resource budget exceeded" in text
    assert "q0 ── ε ──▶ q1" in text
    assert request.usage.operations > 0 and request.usage.states == 3


def test_transducer_observations_do_not_use_language_minimization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    text = "\n".join(inspect_model(load("examples.showcase:transducer"), "words", Evaluation()))
    assert "Minimization: unavailable for this observation." in text and "╭─ Minimized" not in text
    assert "'a' / '甲'" in text and "q1 / '乙'" in text


def test_decorated_panels_have_the_same_cell_geometry_as_plain_panels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    machine = load("examples.showcase:acceptor")
    plain = inspect_model(machine, "showcase", Evaluation())
    colored = inspect_model(machine, "showcase", Evaluation(), color=True)
    assert tuple(unstyle(line) for line in colored) == plain
    assert tuple(map(cell_width, colored)) == tuple(map(cell_width, plain))
    assert "\x1b[36m" in "\n".join(colored) and "\x1b[35m" in "\n".join(colored)
    assert "\x1b[1;32m" in "\n".join(colored)


def test_states_are_evenly_spaced_on_multiple_rows_with_stable_ids() -> None:
    diagram = Diagram(0, tuple(State(q == 8) for q in range(9)), tuple(Edge(q, (q + 1) % 9, "x") for q in range(9)))
    lines = drawing_lines(diagram)
    positions = {int(m[1]): (m.start(), y) for y, line in enumerate(lines) for m in re.finditer(r"q(\d+)", line)}
    assert len(positions) == 9
    xs, ys = sorted({x for x, _ in positions.values()}), sorted({y for _, y in positions.values()})
    assert len(xs) == len(ys) == 3
    assert xs[1] - xs[0] == xs[2] - xs[1]
    assert ys[1] - ys[0] == ys[2] - ys[1]
    assert positions[0] == (xs[0], ys[0])
    assert drawing_lines(diagram) == lines


def test_placement_avoids_unnecessary_crossings_for_a_branch_and_join() -> None:
    diagram = Diagram(
        0, (State(), State(), State(), State(True)), tuple(Edge(a, b, "x") for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)))
    )
    lines = drawing_lines(diagram)
    positions = {int(m[1]): (m.start(), y) for y, line in enumerate(lines) for m in re.finditer(r"q(\d+)", line)}
    # The four edges fit on a rectangle; an arbitrary snake ordering creates diagonals.
    assert all(
        positions[e.source][0] == positions[e.target][0] or positions[e.source][1] == positions[e.target][1]
        for e in diagram.edges
    )


def test_unavoidable_crossings_interrupt_vertical_lines_without_junctions() -> None:
    # K3,3 cannot be drawn in the plane without a crossing.
    diagram = Diagram(
        0, tuple(State() for _ in range(6)), tuple(Edge(a, b, "x") for a in range(3) for b in range(3, 6))
    )
    lines = drawing_lines(diagram)
    width = max(map(len, lines))
    grid = [line.ljust(width) for line in lines]
    crossings = [
        (x, y)
        for y in range(1, len(grid) - 1)
        for x in range(1, width - 1)
        if grid[y][x] == "─"
        and grid[y - 1][x] == grid[y + 1][x] == "│"
        and grid[y][x - 1] in "─┌└"
        and grid[y][x + 1] in "─┐┘"
    ]
    assert crossings
    assert "┼" not in "\n".join(lines)


def test_parallel_reverse_and_loop_edges_keep_independent_labels_and_arrowheads() -> None:
    edges = tuple(
        Edge(a, b, label)
        for a, b, label in ((0, 1, "a"), (0, 1, "b"), (1, 0, "c"), (1, 0, "d"), (0, 0, "e"), (1, 1, "f"))
    )
    diagram = Diagram(0, (State(), State(True), State()), edges)
    text = "\n".join(drawing_lines(diagram))
    assert Counter(re.findall(r"e\d+", text)) == Counter(f"e{i}" for i in range(len(edges)))
    assert sum(text.count(head) for head in "▶◀▲▼") == len(edges) + 1  # Includes the initial arrow.
    assert not re.search(r"e\d+e\d+", text)
    assert set(re.findall(r"q\d+", text)) == {"q0", "q1", "q2"}  # Isolated states remain visible.


def test_layout_search_uses_the_request_budget_and_does_not_publish_a_partial_diagram() -> None:
    diagram = Diagram(0, (State(), State(True)), (Edge(0, 1, "x"), Edge(1, 0, "y")))
    complete = Evaluation()
    render(diagram, complete)
    limited = Evaluation(ResourceBudget(max_operations=complete.usage.operations - 1))
    with pytest.raises(ResourceLimit):
        render(diagram, limited)
    assert limited.usage.operations > 0 and limited.usage.bytes > 0
    assert drawing_lines(diagram)  # A failed request did not mutate the diagram.


def test_dense_routes_can_turn_into_endpoints_without_obscuring_labels() -> None:
    # A labelled bypass above q6 obstructs a straight approach, but a bend still fits.
    pairs = (
        (4, 1),
        (5, 6),
        (6, 11),
        (7, 6),
        (5, 2),
        (7, 11),
        (7, 5),
        (8, 4),
        (1, 11),
        (6, 1),
        (6, 9),
        (2, 8),
        (4, 5),
        (1, 1),
        (5, 10),
        (4, 4),
        (7, 9),
        (11, 6),
        (2, 11),
        (7, 5),
        (7, 0),
    )
    diagram = Diagram(0, tuple(State(q == 11) for q in range(12)), tuple(Edge(a, b, "x") for a, b in pairs))
    text = "\n".join(drawing_lines(diagram))
    assert Counter(re.findall(r"e\d+", text)) == Counter(f"e{i}" for i in range(len(pairs)))
    assert sum(text.count(head) for head in "▶◀▲▼") == len(pairs) + 1


def test_external_viewer_provider_and_checker_registry_are_retained() -> None:
    runtime = execution(checkers=Checkers())  # The extension's analyses are deliberately untrusted.
    with SymbolicBuilder(Context(), runtime=runtime) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.guard(-10, 11), target=final)
        source = b.finish()

    def resolve(snapshot: Snapshot[object]) -> DiagramSource | None:
        provider = INTERVAL_ENUMERATION.resolve(snapshot)
        if provider is None:
            return None

        def read(request: Evaluation) -> Diagram:
            graph, finals = read_graph(provider, request)
            edges = tuple(
                Edge(q, target, str(predicate.ranges)) for q, row in enumerate(graph.rows) for predicate, target in row
            )
            return Diagram(
                graph.initial,
                tuple(State(q in finals) for q in range(len(graph.rows))),
                edges,
                graph.scope,
            )

        return DiagramSource(read)

    runtime.planner.providers.register(STAGE, DIAGRAM, Capability(DefinitionKey("tests", "interval-diagram"), resolve))
    text = "\n".join(inspect_model(source, "external", Evaluation()))
    assert "(-10, 11)" in text and "? deterministic [all]" in text
    assert "✓ deterministic" not in text  # Rendering does not confer proof authority.


def test_custom_runtime_does_not_get_silently_replaced(acceptor: ExistentialAcceptor[str]) -> None:
    runtime = acceptance(checkers=Checkers())
    # A fresh deliberately empty registry remains empty even though a standard provider can draw the machine.
    runtime.checkers = Checkers()
    source = ExistentialAcceptor(acceptor.input_domain, acceptor.ir, runtime=runtime)
    text = "\n".join(inspect_model(source, "custom", Evaluation()))
    assert "? deterministic [all]" in text


@pytest.mark.parametrize("name", ("my-property", "my-\x1b[8mproperty"))
def test_declared_custom_property_and_view_proof_are_listed(acceptor: ExistentialAcceptor[str], name: str) -> None:
    class Tag:
        pass

    claim = Property(DefinitionKey("tests", name), Tag)

    class Tagged(ExistentialAcceptor[str], requires=(claim,)):
        pass

    runtime = acceptance(checkers=Checkers())
    runtime.checkers.register(
        Checker(DefinitionKey("tests", "prove-tag"), claim, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)),
        trusted=True,
    )
    source = Tagged.check(ExistentialAcceptor(acceptor.input_domain, acceptor.ir, runtime=runtime)).require()
    text = "\n".join(inspect_model(source, "tagged", Evaluation(), color=True))
    assert f"✓ tests.{safe(name)} [all]" in unstyle(text)
    assert "\x1b[8m" not in text


def test_module_loading_and_cli_diagnostics(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    assert isinstance(load("examples.showcase:acceptor"), ExistentialAcceptor)
    assert main(["show", "examples.showcase:transducer", "--no-pager"]) == 0
    assert "'甲'" in capsys.readouterr().out
    for reference in ("examples.showcase", "examples.showcase:missing", "examples.showcase:acceptor()", "builtins:int"):
        assert main(["show", reference, "--no-pager"]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and "naughtynodes:" in captured.err
    assert main(["show", "examples.showcase:acceptor", "--max-bytes", "1"]) == 2
    assert "budget exceeded" in capsys.readouterr().err.lower()


def test_non_tty_output_never_waits_for_keys_and_preserves_all_columns() -> None:
    output = StringIO()
    show(("a" * 300, "甲乙"), input_=StringIO(), output=output)
    assert output.getvalue() == "a" * 300 + "\n甲乙\n"
    assert "\x1b" not in output.getvalue()


def test_terminal_cell_slicing_and_control_sanitization() -> None:
    assert cell_width("a甲e\u0301乙") == 6
    assert crop("a甲e\u0301乙", 1, 3) == "甲e\u0301"
    assert crop("a甲e\u0301乙", 2, 3) == " e\u0301 "
    assert crop("a甲", 0, 2) == "a "
    assert safe("\x1b[2J\n\u202e") == "\\u001b[2J\\u000a\\u202e"
    diagram = Diagram(0, (State(True, "\x1b[31m"),), (Edge(0, 0, "\x1b[2J\n"),))
    assert "\x1b" not in "\n".join(render(diagram, Evaluation()))


def test_sgr_slicing_preserves_wide_and_combining_cells_and_restores_style() -> None:
    decorated = paint("a甲", Style.ACCEPTING) + paint("e\u0301乙", Style.ORIGINAL) + "z"
    plain = unstyle(decorated)
    assert cell_width(decorated) == cell_width(plain) == 7
    for left in range(9):
        for width in range(9):
            sliced = crop(decorated, left, width)
            assert unstyle(sliced) == crop(plain, left, width)
            assert cell_width(sliced) <= width
            if "\x1b" in sliced:
                assert sliced.endswith("\x1b[0m")
    assert crop(decorated, 1, 2) == "\x1b[1;32m甲\x1b[0m"
    assert crop(decorated, 3, 1) == "\x1b[36me\u0301\x1b[0m"
    # Zero RGB components are not resets of the preceding bold attribute.
    prefix = "\x1b[1m\x1b[38;2;0;255;0m"
    assert crop(prefix + "abc", 1, 1) == prefix + "b\x1b[0m"


def test_color_policy_respects_tty_no_color_and_explicit_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tty(StringIO):
        def isatty(self) -> bool:
            return True

    terminal = Tty()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert color_enabled(output=terminal)
    assert not color_enabled(output=StringIO())
    assert not color_enabled("never", terminal)
    monkeypatch.setenv("NO_COLOR", "")
    assert not color_enabled(output=terminal)
    assert color_enabled("always", terminal)
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("TERM", "dumb")
    assert not color_enabled(output=terminal)


def test_cli_can_explicitly_enable_or_disable_sgr_without_pager_controls(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", [str(Path.cwd()), *sys.path])
    for choice in ("auto", "always", "never"):
        assert main(["show", "examples.showcase:acceptor", "--no-pager", "--color", choice]) == 0
        output = capsys.readouterr().out
        assert ("\x1b[36m" in output) == (choice == "always")
        assert "\x1b[?1049h" not in output
        assert "Minimized" in unstyle(output)
