"""Cost search changes association and materialization without reordering semantic factors."""

from dataclasses import replace
from itertools import product

import pytest
from nn_demo.compiler_tools import costed_product, example_input, install

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.composition import Estimate, Factor, Strategy, plan_composition
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.cost import CostEstimate
from naughtynodes.foundation.diagnostics import MissingImplementation, ResourceLimit
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.standard import acceptance, transduction


def test_real_products_choose_lazy_or_materialized_execution_for_the_workload() -> None:
    host = install().host
    source = example_input(host)
    machine = ExistentialAcceptor(
        host.alphabet, host.compiler.lower(source, to=MachineIR), runtime=host.compiler.runtime(acceptance)
    )
    lazy = costed_product(host, (machine, machine, machine), queries=1)
    eager = costed_product(host, (machine, machine, machine), queries=1000)
    assert not any(step.materializes for step in lazy.explain())
    assert eager.explain()[-1].materializes
    left, right = lazy.build(Evaluation()), eager.build(Evaluation())
    assert isinstance(automata.equivalent(left, right), automata.Equivalent)
    for length in range(4):
        for word in product(host.alphabet.symbols, repeat=length):
            assert left.accepts(word) == right.accepts(word) == machine.accepts(word)


def test_reassociation_uses_ordered_factors_and_does_not_build_unselected_candidates() -> None:
    alphabet = FiniteSymbols[str](("a", "b", "c"))
    runtime = transduction()
    mappings = ((1, 0, 2), (0, 2, 1), (1, 2, 0))
    factors: list[FunctionalWordTransducer[str, str]] = []
    for mapping in mappings:
        with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=alphabet, runtime=runtime) as b:
            q = b.state()
            b.set_initial(q)
            b.set_final(q)
            for i, symbol in enumerate(alphabet.symbols):
                b.transition(source=q, input=b.symbol(symbol), output=b.word((alphabet.symbols[mapping[i]],)), target=q)
            factors.append(b.finish())
    built: list[bool] = []

    def combine(
        left: FunctionalWordTransducer[str, str], right: FunctionalWordTransducer[str, str], _e: Evaluation
    ) -> FunctionalWordTransducer[str, str]:
        built.append(True)
        return automata.compose(left, right)

    strategy = Strategy[FunctionalWordTransducer[str, str], tuple[int, int]](
        DefinitionKey("tests.cost", "compose"),
        lambda a, b, _e: Estimate((a[0], b[1]), CostEstimate(a[0] * a[1] * b[1], 0, 0)),
        combine,
    )
    described = tuple(
        Factor(source, shape) for source, shape in zip(factors, ((100, 10), (10, 100), (100, 5)), strict=True)
    )
    original = plan_composition(described, (strategy,), Evaluation())
    reordered = plan_composition(described, (strategy,), Evaluation(), associative=True)
    assert built == []
    assert original.explain()[-1].split == 2 and reordered.explain()[-1].split == 1
    result = reordered.build(Evaluation())
    assert len(built) == 2
    for word in product(alphabet.symbols, repeat=2):
        expected = word
        for factor in factors:
            output = factor.transduce(expected)
            assert output is not None
            expected = output
        assert result.transduce(word) == expected


def test_unknown_estimates_and_estimated_size_are_not_semantic_or_hard_resource_failures(
    acceptor: ExistentialAcceptor[str],
) -> None:
    strategy = Strategy[ExistentialAcceptor[str], int](
        DefinitionKey("tests.cost", "unknown"),
        lambda _a, _b, _e: Estimate(1, CostEstimate(None, None, 10**12)),
        lambda a, b, _e: automata.product(a, b),
    )
    factors = (Factor(acceptor, 1), Factor(acceptor, 1))
    result = plan_composition(factors, (strategy,), Evaluation(ResourceBudget(max_bytes=20_000)))
    assert result.cost.setup_operations is None and result.cost.additional_bytes == 10**12

    def expensive(_a: int, _b: int, _e: Evaluation) -> Estimate[int]:
        return Estimate(1, CostEstimate(1, 1, 30_000, minimum_bytes=30_000))

    def unavailable(_a: int, _b: int, _e: Evaluation) -> bool:
        return False

    hard = replace(strategy, estimate=expensive)
    with pytest.raises(ResourceLimit):
        plan_composition(factors, (hard,), Evaluation(ResourceBudget(max_bytes=20_000)))
    unsupported = replace(strategy, supports=unavailable)
    with pytest.raises(MissingImplementation):
        plan_composition(factors, (unsupported,), Evaluation())
    # Empty subproblems still consume search work; an unsupported family must not
    # bypass the request budget while walking its interval/split combinations.
    with pytest.raises(ResourceLimit):
        plan_composition(
            tuple(Factor(acceptor, 1) for _ in range(100)),
            (unsupported,),
            Evaluation(ResourceBudget(max_operations=500)),
            associative=True,
        )


def test_bounded_search_reports_its_cutoff_and_preserves_factor_order(acceptor: ExistentialAcceptor[str]) -> None:
    strategy = Strategy[ExistentialAcceptor[str], int](
        DefinitionKey("tests.cost", "product"),
        lambda a, b, _e: Estimate(a + b, CostEstimate(1, 1, 0)),
        lambda a, b, _e: automata.product(a, b),
    )
    request = Evaluation()
    plan = plan_composition(
        tuple(Factor(acceptor, 1) for _ in range(4)), (strategy,), request, associative=True, max_candidates=1
    )
    assert plan.bounded and any(d.code == "bounded-composition" for d in request.diagnostics)
    assert [step.start for step in plan.explain() if step.strategy is None] == [0, 1, 2, 3]
