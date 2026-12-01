"""Batch memoization and incremental rejection are candidates for the same observation."""

import pytest
from tests.test_word_configs import finite_identity

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.operations import transduce
from naughtynodes.machine.words import kernels
from naughtynodes.models import FunctionalWordTransducer


def expanding_then_partial() -> FunctionalWordTransducer[str, str]:
    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("b",)))
        for event in domain.symbols:
            b.transition(source=q, target=q, input=b.symbol(event), output=b.word((event,) * 100))
        first = b.finish()
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, input=b.symbol("b"), output=b.word(()))
        second = b.finish()
    return automata.compose(first, second)


def test_partial_downstream_selects_steps_and_stops_before_upstream_full_output() -> None:
    source = expanding_then_partial()
    request = Evaluation(ResourceBudget(max_operations=10_000))
    assert source.transduce(("a",) * 1000, evaluation=request) is None
    assert any(d.code == "selected-execution" and d.message.endswith("word-steps") for d in request.diagnostics)
    assert request.usage.operations < 10_000
    batch = Evaluation()
    batch.snapshot(source)
    with batch.allowance(ResourceBudget(max_operations=10_000)):
        with pytest.raises(ResourceLimit):
            transduce(source.ir, (0,) * 1000, batch)
    assert any(d.code == "word-cost" and ("expected_prefix", "2") in d.details for d in request.diagnostics)
    # The coverage estimate is advisory: inputs that succeed still execute exactly.
    assert isinstance(source.input_domain, FiniteSymbols)
    for word in ((), ("a",), ("b",), ("b",) * 20):
        expected = transduce(source.ir, tuple(source.input_domain.index(x) for x in word), Evaluation())
        assert source.transduce(word) == expected  # Successful results are empty words here.


def test_shared_identity_keeps_whole_word_memoization_instead_of_opening_all_occurrences() -> None:
    source = finite_identity(FiniteSymbols[str](("a",)))
    for _ in range(70):
        source = automata.compose(source, source)
    # Resolve the definition DAG first, to isolate selection and query costs.
    request = Evaluation()
    request.snapshot(source)
    with request.allowance(ResourceBudget(max_operations=2000)):
        assert source.transduce(("a",), evaluation=request) == ("a",)
    assert any(d.code == "selected-execution" and d.message.endswith("machine-transduce") for d in request.diagnostics)
    limited = Evaluation()
    limited.snapshot(source)
    with limited.allowance(ResourceBudget(max_bytes=4096)):
        with pytest.raises(ResourceLimit):
            kernels().run(source.ir, (0,), limited)
