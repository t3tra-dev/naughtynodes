"""REIR lives entirely outside the core, and uses the same compiler drivers."""

import os
import re
import subprocess
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import cast

import pytest
from nn_reir import IR, Builder, analyze, canonicalize, emit
from nn_reir.compiler import INPUT, MANIFEST, NORMALIZE, install, recipe
from nn_reir.derivative import Derivatives, lower_boolean
from nn_reir.factoring import factor
from nn_reir.ir import kind

from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.pipeline import InputCodec, Invocation, Recipe, Reproducer, StepOptions, TracePolicy


def test_reir_pipeline_replays_in_a_fresh_process(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root / "examples/reir_extension/src"))
    archive = tmp_path / "reir.json"
    command = [sys.executable, str(root / "examples/reir_compiler.py")]
    saved = subprocess.run(
        [*command, "--save", str(archive)], env=env, capture_output=True, text=True, check=True, timeout=30
    )
    restored = subprocess.run(
        [*command, "--replay", str(archive)], env=env, capture_output=True, text=True, check=True, timeout=30
    )
    assert saved.stdout == restored.stdout and "source:" in saved.stdout


def words(alphabet: bytes, maximum: int) -> tuple[bytes, ...]:
    return tuple(bytes(chars) for length in range(maximum + 1) for chars in product(alphabet, repeat=length))


def test_pure_nary_canonicalization_and_analysis_preserve_language() -> None:
    evaluation, builder = Evaluation(), Builder()
    a, b, c = (builder.literal(bytes((x,))) for x in b"abc")
    raw = builder.raw("pure.concat", builder.epsilon(), builder.raw("pure.alternate", a, b, a), builder.repeat(c, 0, 2))
    source = builder.finish(raw)
    result = canonicalize(source, evaluation)
    facts = analyze(result, evaluation)
    assert (facts.minimum, facts.maximum, facts.first, facts.last) == (
        1,
        3,
        (1 << 97) | (1 << 98),
        sum(1 << x for x in b"abc"),
    )
    assert not facts.nullable and facts.marker_minimum == facts.marker_maximum == 0
    before, after = (
        re.compile(emit(source, evaluation).pattern.encode()),
        re.compile(emit(result, evaluation).pattern.encode()),
    )
    for word in words(b"abc", 4):
        expected = bool(word) and word[:1] in (b"a", b"b") and word[1:] in (b"", b"c", b"cc")
        assert (before.fullmatch(word) is not None) == (after.fullmatch(word) is not None) == expected


def test_tagged_order_and_repeated_capture_occurrences_are_observable() -> None:
    builder, evaluation = Builder(), Evaluation()
    first = builder.concat(builder.literal(b"a"), builder.tag(9))
    second = builder.concat(builder.literal(b"a"), builder.tag(2))
    root = builder.alternate(first, second, first)
    ir = canonicalize(builder.finish(root), evaluation)
    source = emit(ir, evaluation)
    assert source.capture_ranks == (9, 2, 9) and not source.boundary_groups
    match = re.fullmatch(source.pattern.encode(), b"a")
    assert match is not None and match.lastindex == 1
    assert source.capture_ranks[match.lastindex - 1] == 9
    body = evaluation.snapshot(ir).body
    assert kind(body.root) == "tagged"
    assert body.region.operations[-1].operands[0] == body.region.operations[-1].operands[2]


def test_lookup_trie_outputs_exact_ranks_for_prefix_keys() -> None:
    pairs = ((b"", 0), (b"a", 1), (b"ab", 3), (b"abc", 5), (b"b", 7))
    builder = Builder()
    source = emit(builder.finish(builder.trie(pairs)), Evaluation())
    regex = re.compile(source.pattern.encode())
    for word in words(b"abc", 4):
        match = regex.fullmatch(word)
        expected = dict(pairs).get(word)
        if expected is None:
            assert match is None
        else:
            assert match is not None and match.lastindex is not None
            assert source.capture_ranks[match.lastindex - 1] == expected


def test_marked_language_counts_symbols_then_assigns_occurrence_captures() -> None:
    builder, evaluation = Builder(), Evaluation()
    marker = builder.boundary()
    root = builder.alternate(
        builder.concat(builder.literal(b"a"), marker, builder.literal(b"b")),
        builder.concat(builder.literal(b"ab"), marker),
    )
    ir = builder.finish(root)
    facts, source = analyze(ir, evaluation), emit(ir, evaluation)
    assert (facts.marker_minimum, facts.marker_maximum) == (1, 1)
    assert len(source.boundary_groups) == 2
    match = re.fullmatch(source.pattern.encode(), b"ab")
    assert match is not None
    assert tuple(match.start(group) for group in source.boundary_groups if match.start(group) >= 0) == (1,)


@pytest.mark.parametrize("count", [0, 2])
def test_marked_source_requires_exactly_one_boundary_per_accepted_path(count: int) -> None:
    builder = Builder()
    root = builder.lift(builder.literal(b"a"), "marked")
    for _ in range(count):
        root = builder.concat(root, builder.boundary())
    with pytest.raises(ContractError, match="exactly one"):
        emit(builder.finish(root), Evaluation())


def test_tagged_and_marked_observations_cannot_be_mixed_or_repeated() -> None:
    builder = Builder()
    with pytest.raises(ContractError):
        builder.concat(builder.tag(1), builder.boundary())
    with pytest.raises(ContractError):
        builder.repeat(builder.tag(1))
    with pytest.raises(ContractError):
        builder.complement(builder.boundary())
    with pytest.raises(ContractError):
        builder.repeat(builder.literal(b"a"), 3, 2)
    other = Builder(builder.context)
    with pytest.raises(ContractError):
        builder.concat(builder.literal(b"a"), other.literal(b"b"))


def test_variable_width_prefix_cannot_hide_ordered_output_ambiguity() -> None:
    builder = Builder()
    prefix = builder.alternate(builder.literal(b"a"), builder.literal(b"ab"))
    tail = builder.alternate(builder.concat(builder.literal(b"b"), builder.tag(1)), builder.tag(2))
    with pytest.raises(ContractError, match="fixed-width"):
        builder.finish(builder.concat(prefix, tail))
    # A variable-width language followed by one constant rank is well-defined.
    builder = Builder()
    ir = builder.finish(builder.concat(builder.repeat(builder.literal(b"a")), builder.tag(7)))
    source = emit(canonicalize(ir, Evaluation()), Evaluation())
    assert source.capture_ranks == (7,) and re.fullmatch(source.pattern.encode(), b"aaa")


@pytest.mark.parametrize("minimum,maximum", [(0, 0), (0, 2), (1, 3), (2, 4), (2, None)])
def test_derivatives_handle_nullable_bounded_and_unbounded_repetition(minimum: int, maximum: int | None) -> None:
    builder, evaluation = Builder(), Evaluation()
    nullable = builder.alternate(builder.epsilon(), builder.literal(b"a"), builder.literal(b"ab"))
    root = builder.repeat(nullable, minimum, maximum)
    machine = Derivatives(builder).dfa(root)
    regex = re.compile(emit(builder.snapshot(root), evaluation).pattern.encode())
    for word in words(b"ab", 5):
        assert (machine.run(word, evaluation) is True) == (regex.fullmatch(word) is not None)


def test_boolean_complement_is_language_complement_not_a_character_class() -> None:
    builder, evaluation = Builder(), Evaluation()
    root = builder.complement(builder.charset(1 << ord("a")))
    source = builder.finish(root)
    with pytest.raises(MissingImplementation):
        emit(source, evaluation)
    lowered = lower_boolean(source, evaluation)
    regex = re.compile(emit(lowered, evaluation).pattern.encode())
    for word in words(b"ab", 4):
        assert (regex.fullmatch(word) is not None) == (word != b"a")


def test_boolean_lowering_inside_tagged_and_marked_expressions_preserves_effects() -> None:
    for marked in (False, True):
        builder, evaluation = Builder(), Evaluation()
        language = builder.intersect(
            builder.repeat(builder.charset((1 << 97) | (1 << 98))), builder.complement(builder.literal(b"ab"))
        )
        tail = builder.boundary() if marked else builder.tag(13)
        result = lower_boolean(builder.finish(builder.concat(language, tail)), evaluation)
        source = emit(result, evaluation)
        assert source.boundary_groups == ((1,) if marked else ())
        assert source.capture_ranks == (() if marked else (13,))
        regex = re.compile(source.pattern.encode())
        for word in words(b"ab", 4):
            assert (regex.fullmatch(word) is not None) == (word != b"ab")


def test_derivative_materialization_and_source_expansion_stop_before_large_allocations() -> None:
    builder, evaluation = Builder(), Evaluation()
    with pytest.raises(ResourceLimit):
        Derivatives(builder).dfa(builder.literal(b"abcd"), max_states=2)
    root = builder.literal(b"a")
    for _ in range(25):
        root = builder.raw("pure.concat", root, root)
    source = builder.finish(root)
    facts = analyze(source, evaluation)
    assert facts.literal_bytes == 1 << 25 and len(evaluation.snapshot(source).body.region.operations) < 30
    with pytest.raises(ResourceLimit):
        emit(source, evaluation, max_source_bytes=1000)
    with pytest.raises(ResourceLimit):
        analyze(source, Evaluation(ResourceBudget(max_operations=0)))


def test_factoring_uses_actual_objective_and_can_retain_original() -> None:
    builder, evaluation = Builder(), Evaluation()
    source = builder.finish(builder.alternate(builder.literal(b"abcXYZ"), builder.literal(b"abcUVW")))
    chosen = factor(source, evaluation, measure=lambda src: (len(src.pattern),))
    assert len(emit(chosen, evaluation).pattern) < len(emit(source, evaluation).pattern)
    regex = re.compile(emit(chosen, evaluation).pattern.encode())
    assert regex.fullmatch(b"abcXYZ") and regex.fullmatch(b"abcUVW") and not regex.fullmatch(b"abcXUVW")
    # The candidate producer cannot force an artifact that the objective dislikes.
    assert factor(source, evaluation, measure=lambda src: (-len(src.pattern),)) is source


def test_pipeline_replay_checks_metadata_and_can_retain_only_metrics() -> None:
    evaluation, host = Evaluation(), install().host
    builder = Builder(host.context, evaluation)
    root = builder.raw("pure.concat", builder.epsilon(), builder.literal(b"hello"))
    source = builder.finish(root)
    codec = cast(InputCodec[IR], host.codecs.require(INPUT))
    captured = Reproducer.capture(source, recipe(), codec, evaluation, metadata=MANIFEST)
    restored = Reproducer.loads(captured.dumps(evaluation), evaluation)
    fresh = install().host
    runner = fresh.runner(TracePolicy("none"))
    result = restored.replay(runner, fresh.codecs, expected_metadata=MANIFEST)
    assert isinstance(result, IR) and result.context is fresh.context
    assert emit(result, evaluation).pattern == r"\x68\x65\x6c\x6c\x6f"
    assert runner.trace[0].before is runner.trace[0].after is None
    assert dict(runner.trace[0].before_metrics)["allocated_operations"] == 3
    assert dict(runner.trace[0].after_metrics)["allocated_operations"] == 1
    with pytest.raises(ContractError, match="metadata"):
        restored.replay(runner, fresh.codecs, expected_metadata=(("extension", "unknown"),))
    assert replace(restored, metadata=()).metadata == ()


def test_failure_trace_retains_boundary_and_host_registry_is_actually_used() -> None:
    host, evaluation = install().host, Evaluation()
    builder = Builder(host.context, evaluation)
    source = builder.finish(builder.raw("pure.concat", builder.epsilon(), builder.literal(b"a")))
    runner = host.runner(TracePolicy("failures"))
    with pytest.raises(ContractError, match="fixed point"):
        runner.run(source, Recipe((Invocation(NORMALIZE.definition, StepOptions((("max_rewrites", 0),))),)), evaluation)
    assert runner.trace[0].before is not None and runner.trace[0].failure == "ContractError"
    assert runner.trace[0].after is None
    result = runner.run(source, recipe(), evaluation)
    assert isinstance(result, IR)
    assert any(d.code == "applied-rewrite" for d in runner.trace[0].diagnostics)
    assert runner.trace[0].before is runner.trace[0].after is None


def test_full_byte_alphabet_and_whitespace_are_exact() -> None:
    builder = Builder()
    source = emit(builder.finish(builder.charset((1 << 256) - 1)), Evaluation())
    regex = re.compile(source.pattern.encode())
    assert all(regex.fullmatch(bytes((byte,))) is not None for byte in range(256))
    assert not regex.fullmatch(b"") and not regex.fullmatch(b"aa")
