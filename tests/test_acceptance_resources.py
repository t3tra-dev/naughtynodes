"""Native traversal owns its work budget independently of resident Machine/Encoded storage."""

from collections.abc import Callable

import pytest

from naughtynodes import automata
from naughtynodes._native import AcceptanceResult, ExpansionResult, Limits, ProductAcceptor, resource_usage
from naughtynodes._native import ResourceLimit as NativeResourceLimit
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.encoded.operations import acceptance_kernels as encoded_kernels
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.repr import FiniteRelation
from naughtynodes.models import ExistentialAcceptor


def epsilon_chain(size: int) -> ExistentialAcceptor[str]:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols[str](("a",))) as builder:
        states = [builder.state() for _ in range(size)]
        builder.set_initial(states[0])
        builder.set_final(states[-1])
        for start, end in zip(states, states[1:]):
            builder.transition(source=start, input=None, target=end)
        builder.transition(source=states[-1], input=None, target=states[0])
        return builder.finish()


@pytest.mark.parametrize("encoded", (False, True))
def test_epsilon_frontiers_charge_growth_and_preserve_interrupted_usage(encoded: bool) -> None:
    sizes: list[int] = []
    for count in (17, 1001):
        machine = epsilon_chain(count)
        request = Evaluation()
        # Resident storage and route selection are already paid; these limits
        # apply only to work performed by the selected execution.
        selected = (
            encoded_kernels().select(lower(machine.ir), (), request)
            if encoded
            else acceptance_kernels().select(machine, (), request)
        )
        for limit in (0, 256):
            before = request.usage
            with request.allowance(ResourceBudget(max_bytes=limit)), pytest.raises(ResourceLimit) as failure:
                selected()
            used = request.usage.bytes - before.bytes
            assert (used == 0) if limit == 0 else (0 < used <= limit)
            assert request.usage.operations > before.operations
            assert int(dict(failure.value.diagnostic.details)["bytes"]) == used
        before = request.usage
        assert selected()
        size = request.usage.bytes - before.bytes
        assert size >= count * 8
        sizes.append(size)
        # A failed traversal publishes no partial result, and each new run owns
        # a fresh closure, even within the same Evaluation.
        for _ in range(2):
            before = request.usage
            with request.allowance(ResourceBudget(max_bytes=size)):
                assert selected()
            assert request.usage.bytes - before.bytes == size
    assert sizes[1] > 10 * sizes[0]


def test_encoded_frontiers_share_duplicate_targets_but_charge_each_input_step() -> None:
    domain = FiniteSymbols[str](("a",))
    allocations: list[int] = []
    for edges in (1, 1000):
        with ExistentialAcceptor.builder(input_domain=domain) as builder:
            state = builder.state()
            builder.set_initial(state)
            builder.set_final(state)
            for _ in range(edges):
                builder.transition(source=state, input=builder.symbol("a"), target=state)
            machine = builder.finish()
        encoded = lower(machine.ir)
        request = Evaluation()
        empty = encoded_kernels().select(encoded, (), request)
        short = encoded_kernels().select(encoded, (0,), request)
        long = encoded_kernels().select(encoded, (0,) * 20, request)
        before = request.usage
        assert empty()
        initial = request.usage.bytes - before.bytes
        before = request.usage
        assert short()
        once = request.usage.bytes - before.bytes
        before = request.usage
        assert long()
        total = request.usage.bytes - before.bytes
        assert total > once > initial > 0
        allocations.append(total)
    # The traversal stores config handles, not one frontier record per edge.
    assert allocations[0] == allocations[1]


def test_machine_query_rows_and_final_caches_are_budgeted(acceptor: ExistentialAcceptor[str]) -> None:
    relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(relation, FiniteRelation)
    queries: tuple[Callable[[Limits], ExpansionResult | AcceptanceResult], ...] = (
        lambda limits: relation.storage.expand(0, limits),
        lambda limits: relation.storage.accepting(0, limits),
    )
    for query in queries:
        result = query(Limits())
        assert result.usage.bytes > 0
        with pytest.raises(NativeResourceLimit) as failed:
            query(Limits(bytes=result.usage.bytes - 1))
        assert 0 < resource_usage(failed.value).bytes < result.usage.bytes
        assert query(Limits(bytes=result.usage.bytes)).usage.bytes == result.usage.bytes


def test_product_identity_storage_is_charged_before_growth_and_observed_on_reuse() -> None:
    domain = FiniteSymbols[str](("a",))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        states = [builder.state() for _ in range(5)]
        builder.set_initial(states[0])
        for index, state in enumerate(states):
            builder.set_final(state)
            builder.transition(source=state, input=builder.symbol("a"), target=states[(index + 1) % 5])
        machine = builder.finish()
    source = automata.product(machine, machine)
    request = Evaluation()
    relation = request.snapshot(source).body.relation
    assert isinstance(relation, FiniteRelation) and isinstance(relation.storage, ProductAcceptor)
    storage = relation.storage
    before = sum(r.bytes for r in storage.residents())
    assert source.accepts(("a",) * 3, evaluation=request)
    after = sum(r.bytes for r in storage.residents())
    assert after > before
    assert request.usage.bytes >= after
    with pytest.raises(ResourceLimit, match="bytes"):
        Evaluation(ResourceBudget(max_bytes=before)).snapshot(source)
    repeated = Evaluation()
    assert source.accepts(("a",) * 3, evaluation=repeated)
    assert repeated.usage.bytes >= after
    assert sum(r.bytes for r in storage.residents()) == after
    assert storage.transition_count is None

    base = Evaluation().snapshot(machine).body.relation
    assert isinstance(base, FiniteRelation)
    required = ProductAcceptor(base.storage, base.storage).expand(0).usage.bytes
    growth: list[int] = []
    for limit in (0, required // 2, required - 1):
        fresh = ProductAcceptor(base.storage, base.storage)
        resident = sum(r.bytes for r in fresh.residents())
        with pytest.raises(NativeResourceLimit) as failure:
            fresh.expand(0, Limits(bytes=limit))
        allocated = sum(r.bytes for r in fresh.residents()) - resident
        assert 0 <= allocated <= resource_usage(failure.value).bytes <= limit
        growth.append(allocated)
        # Opaque handles may survive failure; incomplete rows never do.
        assert fresh.transition_count is None
        assert len(fresh.expand(0).transitions) == 1
    assert growth[0] == 0 < growth[-1]
