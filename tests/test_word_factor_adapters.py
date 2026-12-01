"""Factor lowering may change internal configs and explicitly adapt symbol representations."""

import json
import subprocess
import sys
from dataclasses import replace
from functools import partial
from itertools import product
from pathlib import Path

import pytest
from tests.test_word_configs import finite_identity

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine, from_words, reindex_transducer
from naughtynodes.encoded.operations import transduce, transduction_kernels
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.encoded.transducer import RELABELLED_STORAGE, RelabelledTable
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.semantics import Pending
from naughtynodes.machine import unfold
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.machine.repr import SUBSEQUENTIAL
from naughtynodes.machine.words import compose
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers
from naughtynodes.standard import install_checkers


def test_finite_expansion_can_change_factor_configs_without_changing_word_observation() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with RegisterTransducer.builder(input_domain=domain, fields=("held",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"held": b.integer(0)},
            output=b.emit(b.input_value(at_end="a")),
        )
        registers = b.finish(accept=b.boolean(True))
    source = registers.compose(finite_identity(domain))
    checks, planner = Checkers(), Planner()
    install_checkers(checks)
    planner.register_preparation(
        unfold.OUTPUT_CONTRACT,
        partial(unfold.unfold_output, checkers=checks),
        establishes=unfold.ESTABLISHES,
        provides=(SUBSEQUENTIAL,),
        requires=(FINITE_REACHABLE,),
        supports=unfold.supports_output,
    )
    planner.register(from_machine.CONTRACT, from_machine.lower, supports=from_machine.supports)
    encoded = from_words.lower(source.ir, planner=planner, checkers=checks)
    request = Evaluation()
    body = request.snapshot(encoded).body
    assert isinstance(body.data, WordPipeline)
    assert body.data.factors[0].body.schema.config != registers.ir.schema.config
    assert encoded.schema.config != source.ir.schema.config
    assert encoded.observation == source.ir.observation
    assert any(d.code == "selected-preparation" for d in request.diagnostics)
    for target in (encoded, loads(dumps(encoded))):
        assert transduce(target, ()) == ()
        assert transduce(target, (0, 1, 0)) == (0, 1, 0)


def terminal_factor(domain: FiniteSymbols[str], final: tuple[str, ...]) -> FunctionalWordTransducer[str, str]:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(final))
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("b",)))
        b.transition(source=q, target=q, input=b.symbol("b"), output=b.word(()))
        return b.finish()


@pytest.mark.parametrize("terminal", ((), ("a",)))
def test_explicit_step_reindexing_preserves_chunks_terminal_words_and_roundtrip(
    terminal: tuple[str, ...], tmp_path: Path
) -> None:
    domain = FiniteSymbols[str](("a", "b", "c"))
    first, last = terminal_factor(domain, terminal), finite_identity(domain)
    source = FunctionalWordTransducer(domain, domain, compose(first.ir, last.ir))
    planner = Planner()
    planner.register(reindex_transducer.CONTRACT, reindex_transducer.lower)
    missing = from_words.lower(source.ir, planner=planner, checkers=Checkers())
    with pytest.raises(MissingImplementation, match="explicit adapter"):
        Evaluation().snapshot(missing)
    assert not missing.reference.cached
    planner.register(reindex_transducer.STEP_CONTRACT, reindex_transducer.lower_steps)
    encoded = from_words.lower(source.ir, planner=planner, checkers=Checkers())
    body = Evaluation().snapshot(encoded).body
    assert isinstance(body.data, WordPipeline)
    for snapshot in body.data.factors:
        factor = snapshot.body
        assert isinstance(factor.data, RelabelledTable)
        assert factor.data.inputs == factor.data.outputs == (2, 1, 0)
        assert factor.data.inner.schema.input != factor.schema.input
    data = dumps(encoded)
    restored = loads(data)
    assert dumps(restored) == data
    kernels = transduction_kernels()
    for length in range(3):
        for word in product(domain.symbols, repeat=length):
            expected = source.transduce(word)
            indices = tuple(domain.index(v) for v in word)
            result = None if expected is None else tuple(domain.index(v) for v in expected)
            for target in (encoded, restored):
                assert transduce(target, indices) == result
                stream = kernels.select_stream(target, Evaluation())()
                # A partial prefix may reject immediately. Otherwise EOF resolves the word.
                prefix = stream.feed(indices[:1])
                actual = stream.feed(indices[1:], final=True) if isinstance(prefix, Pending) else prefix
                assert actual == result and stream.closed and stream.pending_size == 0
    path = tmp_path / "relabelled.json"
    path.write_bytes(data)
    code = """
import json, sys
from naughtynodes.encoded.serialization import load
from naughtynodes.encoded.operations import transduce
source=load(sys.argv[1])
print(json.dumps([transduce(source,()),transduce(source,(0,1)),transduce(source,(2,))]))
"""
    done = subprocess.run([sys.executable, "-c", code, str(path)], check=True, capture_output=True, text=True)
    final_indices = [domain.index(v) for v in terminal]
    assert json.loads(done.stdout) == [final_indices, [1, *final_indices], None]


def test_step_adapter_validates_both_maps_and_closes_on_budget_failure() -> None:
    domain = FiniteSymbols[str](("a", "b", "c"))
    encoded = reindex_transducer.lower_steps(terminal_factor(domain, ("a",)).ir)
    body = Evaluation().snapshot(encoded).body
    assert isinstance(body.data, RelabelledTable)
    for payload in (
        replace(body.data, inputs=(0,)),
        replace(body.data, outputs=(0, 1)),
        replace(body.data, inputs=(0, 1, 3)),
        replace(body.data, outputs=(-1, 1, 2)),
    ):
        with pytest.raises(ContractError, match="every symbol"):
            RELABELLED_STORAGE.publish(body.storage.binding, payload)
    # Maps are declared independently; a many-to-one input map has no inferred inverse.
    many = EncodedIR.from_body(
        replace(body, storage=RELABELLED_STORAGE.publish(body.storage.binding, replace(body.data, inputs=(2, 2, 2))))
    )
    assert transduce(many, (0, 1, 2)) == (1, 1, 1, 0)
    request = Evaluation()
    stream = transduction_kernels().select_stream(encoded, request)()
    with pytest.raises(ResourceLimit):
        with request.allowance(ResourceBudget(max_bytes=0)):
            stream.feed((0,), final=True)
    assert stream.closed and stream.pending_size == 0 and request.usage.operations > 0
