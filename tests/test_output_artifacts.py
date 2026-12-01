"""Native output layouts reconstruct observations, aliases and immutable storage in a fresh process."""

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest
from tests.test_artifacts import root_record

from naughtynodes._native import RankedTable, WeightedOutputTable
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.ranked import kernels as ranked_kernels
from naughtynodes.encoded.serialization import Codecs, dumps, loads, save
from naughtynodes.encoded.weighted_output import kernels as weighted_kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.models import RankedRewriter, WeightedTransducer


def weighted() -> WeightedTransducer[int, str]:
    inputs = FiniteSymbols[int]((10, 20, 30))
    outputs = FiniteSymbols[str](("X", "!"), context=inputs.context)
    with WeightedTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
        start, final, empty = (b.state() for _ in range(3))
        b.set_initial(start)
        b.set_final(start, weight=2)
        b.set_final(final, output=b.word(("!",)), weight=7)
        b.set_final(empty, weight=3)
        for weight in (2**20000, 5):
            b.transition(source=start, input=b.symbol(10), target=final, output=b.word(("X",)), weight=weight)
        b.transition(source=start, input=b.symbol(20), target=empty, output=b.word(()), weight=11)
        return b.finish()


def ranked() -> RankedRewriter[str]:
    domain = FiniteSymbols[str](("a", "b", "c", "X", "Y", "Z"))
    return RankedRewriter.from_rules(
        vocabulary=domain,
        rules=(
            ("b", "c", "X", 2**200),
            ("a", "b", "Y", 2**300),
            ("a", "X", "Z", 2**200),
            ("Y", "c", "Z", 2**200),
        ),
    )


def test_weighted_output_artifact_roundtrip_and_independent_process(tmp_path: Path) -> None:
    source = weighted()
    encoded = lower(source, to=EncodedIR)
    data = dumps(encoded)
    restored = loads(data)
    assert restored.context is not source.context and dumps(restored) == data
    body = Evaluation().snapshot(restored).body
    assert body.output_symbols is not None
    assert restored.context.domain_values(restored.schema.input) == (10, 20, 30)
    assert restored.context.domain_values(body.output_symbols) == ("X", "!")
    for indices in ((), (0,), (1,), (2,), (0, 0)):
        value = weighted_kernels().run(restored, indices, Evaluation())
        actual = {tuple(("X", "!")[i] for i in word): weight for word, weight in value.entries}
        expected = source.reference_transduce(tuple((10, 20, 30)[i] for i in indices))
        assert actual == {word.symbols: weight for word, weight in expected.items()}
    path = tmp_path / "weighted.json"
    save(encoded, path)
    code = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.weighted_output import kernels
from naughtynodes.foundation import Evaluation
ir = load(sys.argv[1])
print(json.dumps([[[list(word), hex(weight)] for word, weight in kernels().run(ir, x, Evaluation()).entries]
                  for x in ((), (0,), (1,), (2,))]))
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [[[[], "0x2"]], [[[0, 1], hex(7 * (2**20000 + 5))]], [[[], "0x21"]], []]


def test_ranked_artifact_preserves_shared_domain_and_rank_ties(tmp_path: Path) -> None:
    source = ranked()
    encoded = lower(source, to=EncodedIR)
    data = dumps(encoded)
    restored = loads(data)
    body = Evaluation().snapshot(restored).body
    assert body.output_symbols == restored.schema.input
    assert dumps(restored) == data
    for word in ((), (0, 1, 2), (0, 1), (1, 2), (0, 1, 2, 0, 1, 2)):
        result = ranked_kernels().run(restored, word, Evaluation())
        assert tuple(source.vocabulary.symbols[i] for i in result) == source.reference_rewrite(
            tuple(source.vocabulary.symbols[i] for i in word)
        )
    table = body.data
    assert isinstance(table, RankedTable)
    assert sorted(rule.rank for rule in table.rules) == [0, 0, 0, 1]
    rules = table.rules
    rules.clear()
    assert table.rule_count == 4
    with pytest.raises(AttributeError):
        setattr(table.rules[0], "rank", 99)
    path = tmp_path / "ranked.json"
    save(encoded, path)
    code = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.ranked import kernels
from naughtynodes.foundation import Evaluation
ir = load(sys.argv[1])
print(json.dumps(kernels().run(ir, (0, 1, 2), Evaluation())))
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [5]


def test_weighted_export_is_readonly_and_shared_alphabets_are_not_duplicated() -> None:
    domain = FiniteSymbols[str](("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("a"), target=q, output=b.word(("a",)))
        source = b.finish()
    ir = loads(dumps(lower(source, to=EncodedIR)))
    body = Evaluation().snapshot(ir).body
    assert body.output_symbols == ir.schema.input
    table = body.data
    assert isinstance(table, WeightedOutputTable)
    rows = table.rows
    rows[0][0].output.clear()
    rows.clear()
    with pytest.raises(AttributeError):
        setattr(table.rows[0][0], "target", 100)
    assert weighted_kernels().run(ir, (0,), Evaluation()).entries == (((0,), 1),)


@pytest.mark.parametrize("kind", ("ranked", "weighted"))
def test_output_codecs_reject_missing_definitions_and_account_for_failed_loading(kind: str) -> None:
    data = dumps(lower(ranked() if kind == "ranked" else weighted(), to=EncodedIR))
    with pytest.raises(MissingImplementation, match="codec"):
        loads(data, codecs=Codecs())
    record = cast(dict[str, object], json.loads(data))
    root_record(record)["definitions"] = []
    with pytest.raises(MissingImplementation, match="semantic definitions"):
        loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    model = cast(dict[str, object], root_record(record)["model"])
    model["selection" if kind == "ranked" else "weights"] = "different-semantics"
    with pytest.raises(ContractError):
        loads(json.dumps(record).encode())
    record = cast(dict[str, object], json.loads(data))
    table = cast(dict[str, object], root_record(record)["table"])
    if kind == "ranked":
        rules = cast(list[list[object]], table["rules"])
        rules.append(rules[0])  # duplicate pair is invalid regardless of priority
    else:
        rows = cast(list[list[list[object]]], table["rows"])
        rows[0][0][3] = "-0x1"
    damaged = json.dumps(record).encode()
    request = Evaluation()
    with pytest.raises(ContractError):
        loads(damaged, evaluation=request)
    assert request.usage.operations > len(damaged) and request.usage.bytes >= len(damaged)
    limited = Evaluation(ResourceBudget(max_bytes=len(data) + 128))
    with pytest.raises(ResourceLimit):
        loads(data, evaluation=limited)
    assert len(data) <= limited.usage.bytes <= len(data) + 128
