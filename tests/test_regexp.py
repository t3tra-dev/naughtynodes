"""Target legalization is checked against an actual ECMAScript engine, including Unicode and anchors."""

import json
import shutil
import subprocess
from itertools import product
from typing import cast

import pytest

from naughtynodes import automata, compiler
from naughtynodes._native import AcceptorDraft
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import RegionBuilder
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.targets.regexp import ECMAScriptRegex
from naughtynodes.targets.regexp.operations import RegexBuilder
from naughtynodes.targets.regexp.repr import STAGE as REGEXP_STAGE


def ecmascript_matches(pattern: str, words: list[str]) -> list[bool]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("ECMAScript differential checks require Node.js.")
    script = (
        "const fs = require('node:fs');"
        "const {pattern, words} = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const re = new RegExp(pattern);"
        "process.stdout.write(JSON.stringify(words.map(word => re.test(word))));"
    )
    result = subprocess.run(
        [node, "-e", script],
        input=json.dumps({"pattern": pattern, "words": words}),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return cast(list[bool], json.loads(result.stdout))


def test_full_pipeline_product_to_ecmascript_matches_the_machine(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.concat(b.star(b.union(b.symbol("0"), b.symbol("1"))), b.symbol("0")))
    lhs = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.concat(b.symbol("1"), b.star(b.union(b.symbol("0"), b.symbol("1")))))
    rhs = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    intersection = automata.product(lhs, rhs)
    # The shared elimination engine also accounts for intermediate graph scans/copies.
    pattern = compiler.compile(intersection, target=ECMAScriptRegex(), budget=ResourceBudget(max_operations=150_000))
    words = ["".join(word) for size in range(6) for word in product(alphabet.symbols, repeat=size)]
    expected = [word.startswith("1") and word.endswith("0") for word in words]
    assert ecmascript_matches(pattern, words) == expected

    assert [intersection.accepts(tuple(word)) for word in words] == expected
    minimal = automata.minimize(automata.determinize(intersection))
    pattern = compiler.compile(minimal, target=ECMAScriptRegex(), budget=ResourceBudget(max_operations=100_000))
    assert ecmascript_matches(pattern, words) == expected


def test_predicate_product_uses_an_explicit_materialization_preparation() -> None:
    from naughtynodes.machine.labels import FINITE_BUILDER, FINITE_SOURCE, install_product
    from naughtynodes.machine.operations import product as machine_product
    from naughtynodes.machine.operations import product_kernels
    from naughtynodes.machine.opt import MATERIALIZE_TABLE
    from naughtynodes.machine.predicate_product import LabelProduct

    domain = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, end = b.state(), b.state()
        b.set_initial(q)
        b.set_final(end)
        b.transition(source=q, input=b.symbol("a"), target=end)
        b.transition(source=end, input=b.symbol("b"), target=end)
        leaf = b.finish()
    registry = product_kernels()
    install_product(registry, FINITE_SOURCE, builder=FINITE_BUILDER, priority=10)
    view = machine_product(leaf.ir, leaf.ir, kernels=registry)
    source = ExistentialAcceptor(domain, machine_product(view, machine_product(leaf.ir, leaf.ir)))
    request = Evaluation()
    pattern = compiler.compile(source, target=ECMAScriptRegex(), evaluation=request)
    assert isinstance(request.snapshot(source).body.relation, LabelProduct)
    assert any(
        d.code == "selected-preparation" and d.message == str(MATERIALIZE_TABLE.definition) for d in request.diagnostics
    )
    samples = ["", "a", "b", "ab", "abb", "aab", "aba"]
    assert ecmascript_matches(pattern, samples) == [source.accepts(tuple(word)) for word in samples]


def test_unicode_scalars_metacharacters_and_exact_end_of_input() -> None:
    symbols = [".", "*", "\\", "\n", "\r", "😀", "é", "\x00", "\u2028"]
    alphabet = FiniteSymbols(symbols)
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        for symbol in symbols:
            b.transition(source=q, input=b.symbol(symbol), target=q)
        source = b.finish()
    pattern = compiler.compile(source, target=ECMAScriptRegex())
    words = ["".join(word) for length in range(3) for word in product(symbols, repeat=length)]
    assert all(ecmascript_matches(pattern, words))
    assert ecmascript_matches(pattern, ["x", "😀x", "\ud83d", "\ude00"]) == [False] * 4

    alphabet = FiniteSymbols(["a"])
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.symbol("a"))
    pattern = compiler.compile(expression, target=ECMAScriptRegex())
    assert ecmascript_matches(pattern, ["a", "a\n", "a\r\n", "a\u2028", "\na", "aa"]) == [True] + [False] * 5


def test_search_has_explicit_observation_semantics() -> None:
    alphabet = FiniteSymbols(["😀", "."])
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.concat(b.symbol("😀"), b.symbol(".")))
    pattern = compiler.compile(expression, target=ECMAScriptRegex(mode="search"))
    words = ["😀.", "prefix😀.suffix", "😀x", "😀", "\n😀.\n", ".😀", ""]
    assert ecmascript_matches(pattern, words) == ["😀." in word for word in words]


@pytest.mark.parametrize("accepts_empty", [False, True])
def test_empty_language_and_empty_word_over_an_empty_alphabet(accepts_empty: bool) -> None:
    alphabet = FiniteSymbols[str]([])
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.epsilon() if accepts_empty else b.empty())
    full = compiler.compile(expression, target=ECMAScriptRegex())
    search = compiler.compile(expression, target=ECMAScriptRegex(mode="search"))
    assert ecmascript_matches(full, ["", "a", "\n"]) == [accepts_empty, False, False]
    assert ecmascript_matches(search, ["", "a", "\n"]) == [accepts_empty] * 3


@pytest.mark.parametrize("symbols", [("ab",), ("\ud800",), (42,)])
def test_backend_rejects_symbols_without_scalar_semantics(symbols: tuple[str | int, ...]) -> None:
    alphabet = FiniteSymbols(symbols)
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        b.set_initial(b.state())
        source = b.finish()
    with pytest.raises(ContractError, match="single Unicode scalars"):
        compiler.compile(source, target=ECMAScriptRegex())


def test_missing_mapping_and_reverse_lowering_are_not_guessed(acceptor: ExistentialAcceptor[str]) -> None:
    context = Context()
    domain = context.domain_type(1, str)
    draft = AcceptorDraft(context.native, domain.identity)
    draft.set_initial(draft.state())
    source = MachineIR.from_storage(domain, draft.finish())
    with pytest.raises(MissingImplementation, match="symbol mapping"):
        compiler.compile(source, target=ECMAScriptRegex())
    encoded = compiler.lower(acceptor, to=EncodedIR)
    with pytest.raises(MissingImplementation, match="No lowering route"):
        compiler.compile(encoded, target=ECMAScriptRegex())


def test_target_operations_remain_in_the_target_stage_and_budget_failures_are_retryable(
    acceptor: ExistentialAcceptor[str],
) -> None:
    builder = RegionBuilder(acceptor.context, REGEXP_STAGE)
    with pytest.raises(ContractError, match="IR stage"):
        builder.emit(language_ops(acceptor.input_domain.type).empty)
    backend = ECMAScriptRegex()
    pending = backend.lower(acceptor.ir, Evaluation())
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=0)).snapshot(pending)
    snapshot = Evaluation().snapshot(pending)
    assert snapshot.stage == REGEXP_STAGE
    with pytest.raises(ResourceLimit):
        backend.emit(pending, Evaluation(ResourceBudget(max_operations=1)))
    pattern = backend.emit(pending, Evaluation())
    assert all(ecmascript_matches(pattern, ["", "0", "1", "0101"]))
    assert Evaluation().snapshot(pending) is snapshot


def test_expanded_output_is_bounded_before_allocation() -> None:
    builder = RegexBuilder(Context(), "fullmatch", Evaluation())
    root = builder.literal("a")
    for _ in range(64):
        root = builder.sequence(root, root)
    target = builder.finish(root)
    with pytest.raises(ConstructionError, match="closed"):
        builder.literal("a")
    with pytest.raises(ResourceLimit, match="operations"):
        ECMAScriptRegex().emit(target, Evaluation(ResourceBudget(max_operations=10_000)))
