from random import Random

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded.ranked import kernels
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import RankedRewriter
from naughtynodes.semantics.acceptance import LANGUAGE


def test_global_priority_leftmost_ties_and_new_adjacencies() -> None:
    vocabulary = FiniteSymbols[str](("a", "b", "c", "d", "X", "Y", "Z"))
    global_priority = RankedRewriter.from_rules(vocabulary=vocabulary, rules=(("b", "c", "X", 0), ("a", "b", "Y", 1)))
    assert global_priority.rewrite("abc") == ("a", "X")
    tied = RankedRewriter.from_rules(vocabulary=vocabulary, rules=(("b", "c", "X", 0), ("a", "b", "Y", 0)))
    assert tied.rewrite("abc") == ("Y", "c")
    revisited = RankedRewriter.from_rules(
        vocabulary=vocabulary, rules=(("a", "b", "X", 2**100), ("X", "c", "Z", 0), ("c", "d", "Y", 2**200))
    )
    assert revisited.rewrite("abcd") == ("Z", "d")
    for model in (global_priority, tied, revisited):
        for word in ("", "a", "abc", "abcd", "abcbcd", "abcabcabc"):
            assert model.rewrite(word) == model.reference_rewrite(word)
    with pytest.raises(MissingImplementation):
        Compiler().lower(global_priority, to=MachineIR)
    assert global_priority.ir.observation is not None
    with pytest.raises(ContractError):
        SemanticMapping.preserve(LANGUAGE).bind(global_priority.ir.observation, global_priority.ir.observation)


def test_ranked_native_matches_independent_rescanning_with_overlaps() -> None:
    random = Random(418)
    vocabulary = FiniteSymbols[str](("a", "b", "X", "Y"))
    symbols = vocabulary.symbols
    for _ in range(20):
        rules = tuple(
            (left, right, random.choice(symbols), random.randrange(3))
            for left in symbols
            for right in symbols
            if random.random() < 0.65
        )
        model = RankedRewriter.from_rules(vocabulary=vocabulary, rules=rules)
        for _ in range(30):
            word = tuple(random.choice(symbols) for _ in range(random.randrange(18)))
            assert model.rewrite(word) == model.reference_rewrite(word)


def test_invalid_ranked_programs_and_failure_accounting() -> None:
    vocabulary = FiniteSymbols[str](("a", "X"))
    with pytest.raises(ContractError, match="unique"):
        RankedRewriter.from_rules(vocabulary=vocabulary, rules=(("a", "a", "X", 0), ("a", "a", "a", 1)))
    with pytest.raises(ContractError, match="ranks"):
        RankedRewriter.from_rules(vocabulary=vocabulary, rules=(("a", "a", "X", -1),))
    model = RankedRewriter.from_rules(vocabulary=vocabulary, rules=(("a", "a", "X", 0), ("X", "a", "X", 0)))
    encoded = Compiler().lower(model, to=EncodedIR)
    assert not encoded.reference.cached
    assert model.rewrite("a" * 1000) == ("X",)
    failed = Evaluation()
    with pytest.raises(ContractError, match="outside"):
        kernels().run(encoded, (0,) * 100 + (7,), failed)
    assert failed.usage.operations > 100
    limited = Evaluation(ResourceBudget(max_operations=200))
    with pytest.raises(ResourceLimit):
        kernels().run(encoded, (0,) * 1000, limited)
    assert limited.usage.operations > 0
