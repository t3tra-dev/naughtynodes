"""Small semantic passes exercise multiple roots, aggregation laws and evidence invalidation."""

from itertools import product
from typing import cast

import pytest
from nn_demo.counting import CountingRelation, WeightedArc
from nn_demo.counting_lowering import lower as encode_weighted
from nn_demo.counting_opt import coalesce

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.semiring import IDEMPOTENT_ADD, NATURAL
from naughtynodes.compiler import lower
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts, weight
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.semantics import compare_observations
from naughtynodes.machine.config_opt import EXPRESSIONS, SIMPLIFY, simplify
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import CounterMachine
from naughtynodes.properties import Assessment, Checker, Checkers, FiniteControl, Property, Proven, Verdict
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT
from naughtynodes.transition import Consumption, Selection


def redundant(selection: Selection) -> CounterMachine[str]:
    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a", "b")), selection=selection) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        value = b.add(b.integer(1), b.subtract(b.integer(8), b.integer(7)))
        for _ in range(50):
            b.add(value, b.integer(100))  # Dead, but well typed.
        b.transition(source=q, target=q, guard=b.symbol("a"), update=b.add(b.counter, value))
        b.transition(
            source=q,
            target=q,
            guard=b.both(b.symbol("b"), b.less(b.integer(0), b.counter)),
            update=b.subtract(b.counter, value),
            consumption=Consumption.ONE,
        )
        return b.finish(accept=b.both(b.at_end(), b.equal(b.counter, b.integer(0))))


@pytest.mark.parametrize("selection", list(Selection))
def test_counter_pass_preserves_observations_and_prunes_dead_values(selection: Selection) -> None:
    source = redundant(selection)
    optimized = simplify(source.ir)
    assert not optimized.reference.cached
    encoded = lower(optimized, to=EncodedIR)
    mapping = SIMPLIFY.semantic_mapping
    assert mapping is not None and source.ir.observation is not None and encoded.observation is not None
    result = compare_observations(
        mapping.bind(source.ir.observation, encoded.observation),
        tuple(word for n in range(5) for word in product(range(2), repeat=n)),
        lambda word: source.reference_accepts(tuple("ab"[i] for i in cast(tuple[int, ...], word))),
        lambda word: accepts(encoded, cast(tuple[int, ...], word)),
        source_result=BOOLEAN_RESULT,
    )
    assert result.mismatch is None
    original = Evaluation().snapshot(source).body.relation
    rewritten = Evaluation().snapshot(optimized).body.relation
    assert isinstance(original, RegisterRelation) and isinstance(rewritten, RegisterRelation)
    assert len(rewritten.program.region.operations) < len(original.program.region.operations) // 4
    assert rewritten.program.region.owner != original.program.region.owner
    for rule in rewritten.program.rules:
        rewritten.program.region.require_value(rule.guard)
        for value in rule.updates:
            rewritten.program.region.require_value(value)


def test_counter_evidence_preserved_or_invalidated_and_failure_is_atomic() -> None:
    registry = Checkers()
    syntax = Property(DefinitionKey("tests", "counter-syntax"), bool, frozenset({EXPRESSIONS}))
    for property_ in (FiniteControl, syntax):
        registry.register(
            Checker(property_.definition, property_, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
        )
    source = redundant(Selection.EXISTENTIAL).ir
    old = Evaluation().snapshot(source)
    for property_ in (FiniteControl, syntax):
        assert isinstance(registry.evaluate(source, property_, Evaluation()), Proven)
    optimized = simplify(source, checkers=registry)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=1)).snapshot(optimized)
    assert not optimized.reference.cached
    assert Evaluation().snapshot(source) is old
    new = Evaluation().snapshot(optimized)
    assert registry.known(new, syntax) is None
    assert registry.known(new, FiniteControl) is not None
    old_proof = registry.known(old, syntax)
    assert old_proof is not None
    with pytest.raises(ContractError):
        old_proof.evidence.verify(new, syntax)


def test_natural_coalescing_adds_multiplicity_and_preserves_terminal_weights() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    relation = CountingRelation(
        domain.type,
        0,
        (3, 5),
        (
            (WeightedArc(0, 0, 1), WeightedArc(0, 0, 1), WeightedArc(1, 1, 7), WeightedArc(1, 1, 0)),
            (WeightedArc(0, 0, 2), WeightedArc(0, 0, 4)),
        ),
    )
    source = MachineIR.from_relation(relation)
    optimized = coalesce(source)
    assert not optimized.reference.cached
    body = Evaluation().snapshot(optimized).body
    assert isinstance(body, MachineBody) and isinstance(body.relation, CountingRelation)
    assert body.relation.rows[0][0].weight == 2 and len(body.relation.rows[0]) == 2
    encoded = encode_weighted(optimized)
    for n in range(6):
        for word in product(range(2), repeat=n):
            assert relation.weight(word, Evaluation()) == weight(encoded, word)
    assert weight(encoded, (0,)) == 6
    with pytest.raises(MissingImplementation, match="laws"):
        NATURAL.require(IDEMPOTENT_ADD)
