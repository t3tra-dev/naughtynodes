"""Differential workload check. Run where bpe2regex and nn-reir are installed.

The BPE merge/adjacency algorithms and runtime remain client code. All regex
construction, source emission, quotienting and elimination below use naughtynodes
and its external nn_reir extension. No bpe2regex source files are modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
from dataclasses import dataclass
from itertools import product

from bpe2regex.boundary_program import BoundaryRegexBPE
from bpe2regex.encoding import Encoding
from bpe2regex.rank_codec import encode_rank_pair, rank_code_width
from bpe2regex.regex_program import RegexBPE
from bpe2regex.reir import CanonicalAdjacencyCompiler, CanonicalLazyQuotientCompiler, CanonicalRegularEquationCompiler
from bpe2regex.reir.automata.canonical import CanonicalTokenDFACompiler
from bpe2regex.reir.emitter.python import RegexSources
from bpe2regex.tagged_fst import TaggedFST
from bpe2regex.vocabulary import load_vocabulary, recover_merge_parents, reference_bpe_ids
from nn_reir import Builder, emit
from nn_reir.automata import bitsets, language_algebra
from nn_reir.bpe import from_canonical_quotient
from nn_reir.bridge import import_expression
from nn_reir.equations import Interpreter, import_module, input_codec

from naughtynodes.foundation import Context, Evaluation
from naughtynodes.machine.elimination import eliminate_all, prepare
from naughtynodes.machine.labels import LabelGraph
from naughtynodes.machine.quotient import minimize_outputs

TOY = (b"a", b"b", b"c", b"aa", b"bc", b"ab", b"aab", b"bcbc", b"abc", b"aaab")


def lookup(pairs, *, legacy=False):
    evaluation, context = Evaluation(), Context()
    if legacy:
        ir = import_expression(TaggedFST.from_pairs(pairs).to_regex(), context, evaluation)
    else:
        builder = Builder(context, evaluation)
        ir = builder.finish(builder.trie(pairs))
    return emit(ir, evaluation)


def ranked_program(tokens, parents, base, *, legacy=False):
    width = rank_code_width(len(tokens))
    byte = lookup(((value, rank) for rank, value in enumerate(tokens[:base])), legacy=legacy)
    merge = lookup(
        (
            (encode_rank_pair(int(parents[rank][0]), int(parents[rank][1]), width), rank)
            for rank in range(base, len(tokens))
            if tokens[rank] is not None
        ),
        legacy=legacy,
    )
    return RegexBPE(
        RegexSources(
            byte.pattern,
            byte.capture_ranks,
            merge.pattern,
            merge.capture_ranks,
            len(tokens),
            base,
            width,
            tuple(rank for rank, value in enumerate(tokens) if value is None),
        )
    )


@dataclass(frozen=True)
class BoundarySource:
    boundary_pattern: str
    boundary_capture_count: int
    token_to_rank: str
    token_capture_ranks: tuple[int, ...]
    token_count: int


def boundary_program(tokens, parents, base):
    dfa = CanonicalTokenDFACompiler(tokens, parents, base_token_count=base).compile().automaton
    context, evaluation = Context(), Evaluation()
    rows = tuple(
        tuple((sum(1 << symbol for symbol in arc.symbols), arc.target) for arc in dfa.effective_transitions(state))
        for state in range(dfa.state_count)
    )
    graph = LabelGraph(bitsets(context, len(tokens)), dfa.start, rows, ((),) * len(rows))
    quotient = minimize_outputs(graph, dfa.outputs, evaluation)
    graph = quotient.graph
    builder = Builder(context, evaluation)
    algebra, star = language_algebra(builder, "marked")

    def label(bits):
        return builder.lift(
            builder.alternate(
                *(
                    builder.literal(value)
                    for rank, value in enumerate(tokens)
                    if value is not None and bits & (1 << rank)
                )
            ),
            "marked",
        )

    start = len(graph.rows)
    arcs = [(state, target, label(bits)) for state, row in enumerate(graph.rows) for bits, target in row]
    arcs.extend(
        (start, target, builder.concat(label(bits), builder.boundary())) for bits, target in graph.rows[graph.initial]
    )
    prepared = prepare(
        start + 1,
        start,
        tuple(i for i, output in enumerate(quotient.outputs) if output is not None),
        arcs,
        algebra,
        evaluation,
        max_edges=100_000,
    )
    eliminated = eliminate_all(prepared, algebra, star, evaluation, max_edges=100_000)
    boundary = emit(builder.snapshot(eliminated.expression(algebra)), evaluation)
    ranks = lookup((value, rank) for rank, value in enumerate(tokens) if value is not None)
    return BoundaryRegexBPE(
        BoundarySource(boundary.pattern, len(boundary.boundary_groups), ranks.pattern, ranks.capture_ranks, len(tokens))
    )


def equations(tokens, parents, base):
    adjacency = CanonicalAdjacencyCompiler(tokens, parents, base_token_count=base).compile().adjacency
    quotient = CanonicalLazyQuotientCompiler().compile(adjacency)
    evaluation = Evaluation()
    module = from_canonical_quotient(quotient, tokens, Context(), evaluation)
    if len(tokens) < 1000:
        legacy = CanonicalRegularEquationCompiler().compile(quotient, tokens).ir
        bridged = import_module(legacy, Context(), evaluation)
        assert evaluation.snapshot(module).body.selectors == evaluation.snapshot(bridged).body.selectors
    codec = input_codec(module.context)
    restored = input_codec(Context()).decode(codec.encode(module, evaluation), evaluation)
    body = evaluation.snapshot(restored).body
    print(
        json.dumps(
            {
                "equations": len(body.equations),
                "selectors": len(body.selectors.roots),
                "unique_cones": len(body.selectors.cones),
                "cone_occurrences": sum(len(r) for r in body.selectors.roots if r),
                "dense_cells_avoided": quotient.state_count * len(quotient.active_tokens),
            }
        ),
        flush=True,
    )
    return Interpreter(restored, evaluation)


def check(tokens, base, inputs, *, boundary=False, legacy_bridge=False):
    ranks = {value: rank for rank, value in enumerate(tokens) if value is not None}
    parents = recover_merge_parents(tokens, ranks, base_token_count=base)
    programs = [ranked_program(tokens, parents, base, legacy=legacy_bridge)]
    if boundary:
        programs.append(boundary_program(tokens, parents, base))
    interpreter = equations(tokens, parents, base)
    for value in inputs:
        expected = tuple(reference_bpe_ids(value, tokens, ranks))
        assert interpreter.tokenize(value) == expected, ("equations", value)
        for program in programs:
            result = program.fullmatch(value)
            assert result is not None and tuple(result.token_ids) == expected, (type(program).__name__, value)
            position, spans = 0, []
            for rank in expected:
                end = position + len(tokens[rank])
                spans.append((position, end))
                position = end
            assert result.spans() == spans, ("spans", value)
    print(
        json.dumps(
            {
                "tokens": len(tokens),
                "cases": len(inputs),
                "boundary": boundary,
                "legacy_bridge": legacy_bridge,
                "rank_and_span_checks": "passed",
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-r50k", action="store_true", help="Also check all 50,000 merges and shared selectors.")
    arguments = parser.parse_args()
    toy_cases = [bytes(chars) for length in range(8) for chars in product(b"abc", repeat=length)]
    check(TOY, 3, toy_cases, boundary=True, legacy_bridge=True)
    vocabulary = load_vocabulary(Encoding.R50K)
    samples = [b"", b"hello world", b"  a", b"aaaaabcbc", "日本語のテスト".encode(), bytes(range(256))]
    randomizer = random.Random(41)
    samples.extend(
        bytes(randomizer.choices(b" abcdefghijklmnopqrstuvwxyz\n", k=randomizer.randrange(1, 65))) for _ in range(200)
    )
    check(vocabulary.tokens[:266], 256, samples, boundary=True)
    if arguments.full_r50k:
        check(vocabulary.tokens, 256, samples)


if __name__ == "__main__":
    main()
    gc.collect()
