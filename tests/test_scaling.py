"""Sparse product identity, iterative native traversal, and all-state proofs."""

from concurrent.futures import ThreadPoolExecutor

from naughtynodes import automata
from naughtynodes._native import ProductAcceptor
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.machine.repr import FiniteRelation
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven, Refuted, check


def test_native_deep_product_and_release_are_iterative(acceptor: ExistentialAcceptor[str]) -> None:
    relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(relation, FiniteRelation)
    view = relation.storage
    for _ in range(12000):
        view = ProductAcceptor(view, relation.storage)
    residents = view.residents()
    assert len(residents) == 12001  # Views own metadata; their common finite table is reported once.
    assert sum(r.states for r in residents) == 1
    assert all(r.bytes > 0 for r in residents)
    assert view.run([0, 1]).accepted
    assert view.deterministic().deterministic
    del view


def test_sparse_product_proofs_survive_unrepresentable_cartesian_size(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q = b.state()
        b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, input=b.symbol("0"), target=q)
        leaf = b.finish()
    assert isinstance(check(leaf, Deterministic), Proven)
    source = leaf
    for _ in range(100):
        source = automata.product(source, leaf)
    # A linear-sized proof and its evaluation DAG fit; the Cartesian graph has 2**101 states.
    assert isinstance(check(source, Deterministic, budget=ResourceBudget(max_operations=2000)), Proven)
    assert automata.minimize(source).accepts(("0",))

    def run(_: int) -> bool:
        return source.accepts(("0", "0"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(run, range(20)))


def test_refuted_operand_does_not_refute_product(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.transition(source=q, input=b.symbol("0"), target=q)
        b.transition(source=q, input=b.symbol("0"), target=r)
        nondeterministic = b.finish()
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        b.set_initial(b.state())
        blocker = b.finish()
    assert isinstance(check(nondeterministic, Deterministic), Refuted)
    assert isinstance(check(automata.product(nondeterministic, blocker), Deterministic), Proven)


def test_indexed_rows_visit_only_outgoing_edges(alphabet: FiniteSymbols[str]) -> None:
    costs: list[tuple[int, int]] = []
    for size in (10, 1000):
        with ExistentialAcceptor.builder(input_domain=alphabet) as b:
            states = [b.state() for _ in range(size)]
            b.set_initial(states[0])
            for q in states:
                b.transition(source=q, input=b.symbol("0"), target=q)
            source = b.finish()
        relation = Evaluation().snapshot(source).body.relation
        assert isinstance(relation, FiniteRelation)
        expanded = relation.storage.expand(size // 2)
        assert len(expanded.transitions) == 1
        assert expanded.usage.operations > 0 and expanded.usage.bytes > 0
        costs.append((expanded.usage.operations, expanded.usage.bytes))
    # Lookup, row construction and the returned copy depend on outgoing degree,
    # independently of unrelated states and edges in the resident machine.
    assert costs[0] == costs[1]
