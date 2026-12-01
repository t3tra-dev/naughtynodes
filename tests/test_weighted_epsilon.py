from itertools import product
from random import Random

import pytest
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_epsilon import EpsilonAcyclic, eliminate, install
from nn_demo.counting_lowering import install as install_lowering
from nn_demo.counting_lowering import lower

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import weight
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import PreconditionError, ResourceLimit
from naughtynodes.machine.repr import MachineIR
from naughtynodes.properties import Checkers, EpsilonFree, Proven, Refuted, Unknown


def encode(source: MachineIR) -> EncodedIR:
    host = Compiler(checkers=Checkers())
    install_lowering(host)
    return host.lower(source, to=EncodedIR)


def test_epsilon_multiplicity_terminal_closure_and_native_pipeline() -> None:
    domain = FiniteSymbols[str](("a",))
    relation = CountingRelation(
        domain.type,
        0,
        (1, 3, 5),
        (
            (WeightedArc(None, 1, 2), WeightedArc(None, 1, 2), WeightedArc(0, 0, 7)),
            (WeightedArc(None, 2, 3), WeightedArc(0, 2, 11)),
            (),
        ),
    )
    source = MachineIR.from_relation(relation)
    reduced = eliminate(source)
    assert not reduced.reference.cached
    checkers = Checkers()
    install(checkers)
    assert isinstance(checkers.evaluate(source, EpsilonAcyclic, Evaluation()), Proven)
    assert isinstance(checkers.evaluate(source, EpsilonFree, Evaluation()), Refuted)
    assert isinstance(checkers.evaluate(reduced, EpsilonFree, Evaluation()), Proven)
    encoded = encode(source)
    assert weight(encoded, ()) == 73
    assert weight(encoded, (0,)) == 7 * 73 + 4 * 11 * 5
    for length in range(5):
        word = (0,) * length
        assert weight(encoded, word) == relation.weight(word, Evaluation())


def test_random_acyclic_epsilon_paths_preserve_all_sample_weights() -> None:
    random = Random(131)
    domain = FiniteSymbols[str](("a", "b"))
    for _ in range(20):
        rows = tuple(
            tuple(
                [WeightedArc(None, target, random.randrange(4)) for target in range(state + 1, 4)]
                + [
                    WeightedArc(random.randrange(2), random.randrange(4), random.choice((0, 1, 2, 1 << 80)))
                    for _ in range(3)
                ]
            )
            for state in range(4)
        )
        relation = CountingRelation(domain.type, 0, tuple(random.randrange(3) for _ in rows), rows)
        encoded = encode(MachineIR.from_relation(relation))
        for length in range(4):
            for word in product(range(2), repeat=length):
                assert weight(encoded, word) == relation.weight(word, Evaluation())


def test_cycles_are_inapplicable_and_budget_exhaustion_is_unknown() -> None:
    domain = FiniteSymbols[str](("a",))
    # Even a zero-weight or unreachable cycle is outside this conservative DAG contract.
    cyclic = CountingRelation(domain.type, 0, (1, 0), ((), (WeightedArc(None, 1, 0),)))
    source = MachineIR.from_relation(cyclic)
    checkers = Checkers(cache_size=0)
    install(checkers)
    assert isinstance(checkers.evaluate(source, EpsilonAcyclic, Evaluation()), Refuted)
    assert isinstance(checkers.evaluate(source, EpsilonFree, Evaluation()), Refuted)
    assert isinstance(checkers.evaluate(source, EpsilonAcyclic, Evaluation(ResourceBudget(max_operations=0))), Unknown)
    encoded = encode(source)
    with pytest.raises(PreconditionError):
        weight(encoded, ())
    assert not encoded.reference.cached
    with pytest.raises(PreconditionError):
        cyclic.weight((), Evaluation())
    acyclic = MachineIR.from_relation(CountingRelation(domain.type, 0, (0, 1), ((WeightedArc(None, 1),), ())))
    reduced = eliminate(acyclic, checkers=checkers)
    with pytest.raises((ResourceLimit, PreconditionError)):
        Evaluation(ResourceBudget(max_operations=1)).snapshot(reduced)
    assert not reduced.reference.cached
    assert weight(lower(reduced), ()) == 1
