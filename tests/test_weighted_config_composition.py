import json
import subprocess
import sys
from itertools import product
from pathlib import Path
from random import Random

import pytest
from tests.test_weighted_output import word_weights

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.serialization import dumps, loads, save
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.machine.weighted_output import (
    WeightedComposition,
    coalesce,
    install_output_checkers,
    materialize,
    table_multiplicities,
)
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import Checkers, Functional, Proven


def cycle(domain: FiniteSymbols[str], size: int) -> WeightedTransducer[str, str]:
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        states = [b.state() for _ in range(size)]
        b.set_initial(states[0])
        for index, q in enumerate(states):
            b.set_final(q)
            b.transition(source=q, target=states[(index + 1) % size], input=b.symbol("a"), output=b.word(("a",)))
        return b.finish()


def test_small_query_does_not_materialize_reachable_product_and_failures_leave_view_valid() -> None:
    domain = FiniteSymbols[str](("a",))
    combined = cycle(domain, 23).compose(cycle(domain, 29))
    request = Evaluation(ResourceBudget(max_states=100))
    assert combined.transduce((), evaluation=request) == word_weights(domain, {(): 1})
    assert request.usage.states < 100
    snapshot = request.snapshot(combined)
    assert isinstance(snapshot.body.relation, WeightedComposition)
    for _ in range(2):
        limited = Evaluation(ResourceBudget(max_states=100))
        with pytest.raises(ResourceLimit):
            materialize(snapshot, limited)
        assert 52 < limited.usage.states <= 100
        assert combined.transduce((), budget=ResourceBudget(max_states=100)) == word_weights(domain, {(): 1})
    table = materialize(snapshot, Evaluation())
    assert len(table.rows) == 667
    assert combined.transduce(("a",) * 3) == word_weights(domain, {("a",) * 3: 1})
    failed = Evaluation()
    with pytest.raises(ContractError):
        combined.transduce(("a",) * 100 + ("missing",), evaluation=failed)
    assert failed.usage.operations >= 101


def test_deep_weighted_composition_opens_occurrences_iteratively() -> None:
    domain = FiniteSymbols[str](("a",))
    leaf = cycle(domain, 1)
    combined = leaf
    for _ in range(400):
        combined = combined.compose(leaf)
    assert combined.transduce(("a",)) == word_weights(domain, {("a",): 1})
    relation = Evaluation().snapshot(combined).body.relation
    assert isinstance(relation, WeightedComposition) and len(relation.factors) == 2


def test_shared_weighted_definitions_and_evidence_do_not_expand_occurrences() -> None:
    source = cycle(FiniteSymbols[str](("a",)), 1)
    for _ in range(64):
        source = source.compose(source)
    request = Evaluation(ResourceBudget(max_operations=20_000, max_bytes=200_000))
    relation = request.snapshot(source).body.relation
    assert isinstance(relation, WeightedComposition)
    assert relation.factors[0] is relation.factors[1]
    counts = table_multiplicities(relation, request)
    assert counts is not None and len(counts) == 1 and counts[0][1] == 2**64
    checks = Checkers(cache_size=0)
    install_output_checkers(checks)
    assert isinstance(checks.evaluate(source, Functional, request), Proven)
    # Mutable occurrences still require their own space, and bounded opening fails cleanly.
    limited = Evaluation()
    limited.snapshot(source)
    with limited.allowance(ResourceBudget(max_bytes=1000)):
        with pytest.raises(ResourceLimit):
            relation.open(limited)
    assert isinstance(checks.evaluate(source, Functional, Evaluation()), Proven)


def test_shared_weighted_factor_occurrences_keep_independent_configurations() -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        first, second = b.state(), b.state()
        b.set_initial(first)
        b.set_final(first, weight=2)
        b.set_final(second, weight=3)
        b.transition(source=first, target=second, input=b.symbol("a"), output=b.word(("a",)), weight=2)
        b.transition(source=second, target=first, input=b.symbol("a"), output=b.word(("a", "a")), weight=3)
        leaf = b.finish()
    shared = leaf.compose(leaf)
    source = shared.compose(shared)
    for count in range(5):
        word = ("a",) * count
        assert source.transduce(word) == source.reference_transduce(word)


def test_terminal_distributions_survive_composition_native_coalescing_and_artifacts(tmp_path: Path) -> None:
    inputs = FiniteSymbols[str](("a",))
    middle = FiniteSymbols[str](("m",), context=inputs.context)
    outputs = FiniteSymbols[str](("x", "y", "!"), context=inputs.context)
    large = 2**200
    with WeightedTransducer.builder(input_domain=inputs, output_domain=middle) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("m",)))
        b.add_final(q, output=b.word(("m",)), weight=large)
        b.add_final(q, weight=5)
        first = b.finish()
    with WeightedTransducer.builder(input_domain=middle, output_domain=outputs) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.set_final(r)
        b.add_final(r, output=b.word(("!",)), weight=7)
        b.add_final(r, output=b.word(("!",)), weight=11)
        for result, weight in (("x", 2), ("y", 3)):
            b.transition(source=q, target=r, input=b.symbol("m"), output=b.word((result,)), weight=weight)
        second = b.finish()
    combined = first.compose(second)
    expected = {
        (): 5,
        ("x",): 2 * (large + 1),
        ("y",): 3 * (large + 1),
        ("x", "!"): 36 * (large + 1),
        ("y", "!"): 54 * (large + 1),
    }
    assert combined.transduce(()) == combined.reference_transduce(()) == word_weights(outputs, expected)
    assert combined.transduce(("a",)) == {}
    optimized = WeightedTransducer(inputs, outputs, coalesce(combined.ir))
    assert optimized.transduce(()) == word_weights(outputs, expected)
    encoded = lower(combined, to=EncodedIR)
    serialized = dumps(encoded)
    restored = loads(serialized)
    result = kernels().run(restored, (), Evaluation())
    assert {tuple(outputs.symbols[i] for i in word): weight for word, weight in result.entries} == expected
    assert dumps(restored) == serialized
    path = tmp_path / "terminal-distribution.json"
    save(encoded, path)
    code = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation
result = kernels().run(load(sys.argv[1]), (), Evaluation())
print(json.dumps([[word, hex(weight)] for word, weight in result.entries]))
"""
    external = subprocess.run([sys.executable, "-c", code, str(path)], check=True, text=True, capture_output=True)
    assert json.loads(external.stdout) == [[list(word), hex(weight)] for word, weight in result.entries]


def test_branched_word_composition_matches_independent_reference_and_native_tables() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    random = Random(53)

    def make() -> WeightedTransducer[str, str]:
        with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
            states = (b.state(), b.state())
            b.set_initial(states[0])
            for q in states:
                for _ in range(random.randrange(3)):
                    b.add_final(
                        q,
                        output=b.word(random.choices(domain.symbols, k=random.randrange(2))),
                        weight=random.randrange(4),
                    )
                for symbol in domain.symbols:
                    for _ in range(random.randrange(3)):
                        b.transition(
                            source=q,
                            target=random.choice(states),
                            input=b.symbol(symbol),
                            output=b.word(random.choices(domain.symbols, k=random.randrange(3))),
                            weight=random.randrange(4),
                        )
            return b.finish()

    for _ in range(8):
        first, second = make(), make()
        combined = first.compose(second)
        encoded = lower(combined, to=EncodedIR)
        for size in range(3):
            for word in product(domain.symbols, repeat=size):
                expected: dict[Word[str], int] = {}
                for intermediate, a in first.reference_transduce(word).items():
                    for output, b in second.reference_transduce(intermediate).items():
                        expected[output] = expected.get(output, 0) + a * b
                assert combined.transduce(word) == expected
                result = kernels().run(encoded, tuple(domain.index(symbol) for symbol in word), Evaluation())
                assert {Word(domain.type, output): weight for output, weight in result.entries} == expected
