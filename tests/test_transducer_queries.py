"""Finite word-function queries visit complete configs on demand and account for their workspace."""

from typing import Literal

import pytest

from naughtynodes import automata
from naughtynodes._native import Limits, TransducerStorage, equivalent_transducers, resource_usage
from naughtynodes._native import ResourceLimit as NativeResourceLimit
from naughtynodes._native import materialize_transducer as native_materialize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.analysis import output_equivalence_kernels
from naughtynodes.machine.operations import materialize_transducer
from naughtynodes.machine.repr import SUBSEQUENTIAL, MachineIR
from naughtynodes.models import FunctionalWordTransducer


def cycle(domain: FiniteSymbols[str], count: int, final: tuple[str, ...] | None) -> FunctionalWordTransducer[str, str]:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        states = [b.state() for _ in range(count)]
        b.set_initial(states[0])
        for i, state in enumerate(states):
            if final is not None:
                b.set_final(state, output=b.word(final))
            b.transition(source=state, target=states[(i + 1) % count], input=b.symbol("a"), output=b.word(("a",)))
        return b.finish()


@pytest.mark.parametrize("terminal", (None, (), ("y",)))
def test_initial_terminal_difference_does_not_expand_a_composition(terminal: tuple[str, ...] | None) -> None:
    domain = FiniteSymbols[str](("a", "x", "y"))
    composed = automata.compose(cycle(domain, 23, ()), cycle(domain, 29, ("x",)))
    other = cycle(domain, 1, terminal)
    request = Evaluation(ResourceBudget(max_states=100))
    result = automata.equivalent(composed, other, evaluation=request)
    assert isinstance(result, automata.OutputInequivalent)
    decoded = result.decode(request)
    assert decoded.counterexample == () and decoded.left_output == ("x",) and decoded.right_output == terminal
    # Only the immutable inputs' edges are observed. No successor rows are requested.
    assert request.usage.transitions == 23 + 29 + 1
    assert request.usage.states < 100


@pytest.mark.parametrize("operation", ("materialize", "compare"))
def test_native_query_allocation_budget_includes_partial_work(operation: Literal["materialize", "compare"]) -> None:
    domain = FiniteSymbols[str](("a", "x"))
    source = automata.compose(cycle(domain, 23, ()), cycle(domain, 29, ("x",)))
    storage = SUBSEQUENTIAL.require(Evaluation().snapshot(source)).storage
    explicit = SUBSEQUENTIAL.require(Evaluation().snapshot(cycle(domain, 1000, ("x",)))).storage
    for limit in (0, 2048):
        with pytest.raises(NativeResourceLimit, match="bytes") as failure:
            if operation == "materialize":
                native_materialize(storage, Limits(bytes=limit))
            else:
                equivalent_transducers(explicit, explicit, Limits(bytes=limit))
        usage = resource_usage(failure.value)
        assert 0 <= usage.bytes <= limit
        if limit:
            assert usage.operations > 0 and usage.bytes > 0 and usage.states > 0
    if operation == "materialize":
        result = native_materialize(storage)
        assert result.storage.state_count == 23 * 29
        assert result.usage.bytes >= sum(resident.bytes for resident in result.storage.residents())
        assert result.storage.run((0,)).output == [0, 1]
    else:
        comparison = equivalent_transducers(explicit, explicit)
        assert comparison.counterexample is None and comparison.usage.bytes > 1000


def test_materialization_failure_and_publication_keep_request_accounting() -> None:
    domain = FiniteSymbols[str](("a", "x"))
    source = automata.compose(cycle(domain, 23, ()), cycle(domain, 29, ("x",)))
    request = Evaluation()
    request.snapshot(source)
    before = request.usage
    with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit, match="bytes"):
        materialize_transducer(source.ir, request)
    assert request.usage.bytes == before.bytes
    with request.allowance(ResourceBudget(max_bytes=2048)), pytest.raises(ResourceLimit, match="bytes") as failure:
        materialize_transducer(source.ir, request)
    assert request.usage.bytes > before.bytes and request.usage.operations > before.operations
    assert int(dict(failure.value.diagnostic.details)["bytes"]) > 0
    result = materialize_transducer(source.ir, request)
    assert isinstance(result.storage, TransducerStorage) and result.storage.state_count == 667
    completed = request.usage
    published = MachineIR.from_relation(result)
    request.snapshot(published)
    # The new Python snapshot has scheduling records; its shared native residents are already paid.
    assert 0 < request.usage.bytes - completed.bytes < 1024 and request.usage.states == completed.states
    assert request.usage.transitions == completed.transitions
    usage = request.usage
    request.snapshot(published)
    assert request.usage == usage
    # An explicit table needs no native allocation; publication only adds Python scheduling records.
    native = native_materialize(result.storage, Limits(bytes=0, states=0, transitions=0))
    assert native.usage.bytes == native.usage.states == native.usage.transitions == 0
    with request.allowance(ResourceBudget(max_bytes=1024, max_states=0, max_transitions=0)):
        again = materialize_transducer(published, request)
    assert again.storage.identity == result.storage.identity


def test_comparison_native_failure_charges_the_request_and_can_retry() -> None:
    domain = FiniteSymbols[str](("a",))
    source = cycle(domain, 1000, ())
    request = Evaluation()
    snapshot = request.snapshot(source)
    kernels = output_equivalence_kernels()
    before = request.usage
    with (
        request.allowance(ResourceBudget(max_bytes=2048)),
        pytest.raises(ResourceLimit, match="native bytes") as failure,
    ):
        kernels.run(source.ir, snapshot, request)
    usage = dict(failure.value.diagnostic.details)
    assert request.usage.bytes - before.bytes == int(usage["bytes"]) > 0
    assert request.usage.operations > before.operations and request.usage.states > before.states
    assert isinstance(kernels.run(source.ir, snapshot, request), automata.Equivalent)


def test_same_definition_occurrences_keep_distinct_configs_and_forward_terminal_words() -> None:
    domain = FiniteSymbols[str](("a", "x", "y"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        first, second = b.state(), b.state()
        b.set_initial(first)
        b.set_final(first, output=b.word(("a",)))
        b.set_final(second, output=b.word(("x", "y")))
        b.transition(source=first, target=second, input=b.symbol("a"), output=b.word(("a", "a")))
        b.transition(source=second, target=first, input=b.symbol("a"), output=b.word(()))
        for q in (first, second):
            for letter in ("x", "y"):
                b.transition(source=q, target=q, input=b.symbol(letter), output=b.word((letter,)))
        source = b.finish()
    composed = automata.compose(source, source)
    materialized = materialize_transducer(composed.ir, Evaluation())
    explicit = FunctionalWordTransducer(domain, domain, MachineIR.from_relation(materialized))
    for length in range(12):
        word = ("a",) * length
        intermediate = source.transduce(word)
        assert intermediate is not None
        expected = source.transduce(intermediate)
        assert composed.transduce(word) == explicit.transduce(word) == expected
    assert isinstance(automata.equivalent(composed, explicit), automata.Equivalent)


def test_query_traversal_shares_definition_dags_and_does_not_recurse() -> None:
    domain = FiniteSymbols[str](("a",))
    identity = cycle(domain, 1, ())
    combined = identity
    for _ in range(70):
        combined = automata.compose(combined, combined)
    for _ in range(400):
        combined = automata.compose(combined, identity)
    result = automata.equivalent(combined, identity, budget=ResourceBudget(max_states=1000, max_operations=50_000))
    assert isinstance(result, automata.Equivalent)
    materialized = materialize_transducer(combined.ir, Evaluation(ResourceBudget(max_states=1000)))
    assert isinstance(materialized.storage, TransducerStorage)
    assert materialized.storage.state_count == 1 and materialized.storage.run((0, 0)).output == [0, 0]
