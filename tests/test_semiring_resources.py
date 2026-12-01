import pytest
from nn_demo.counting import CountingRelation, WeightedArc

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.semiring import NATURAL
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import ResourceUsage
from naughtynodes.validation import check_failure


def test_natural_arithmetic_and_reference_aggregation_share_resource_accounting() -> None:
    usages: list[ResourceUsage] = []
    for bits in (8, 100_000):
        value = 1 << bits
        request = Evaluation()
        assert NATURAL.multiply(value, value, request) == 1 << (bits * 2)
        usages.append(request.usage)
        check_failure(
            lambda e: NATURAL.multiply(value, value, e), expected=ResourceLimit, budget=ResourceBudget(max_bytes=0)
        )
    assert usages[1].operations > usages[0].operations and usages[1].bytes > usages[0].bytes
    request = Evaluation(ResourceBudget(max_bytes=50))
    with pytest.raises(ResourceLimit):
        NATURAL.aggregate((1, 2, 3, 1 << 100_000), request)
    assert 0 < request.usage.bytes <= 50 and request.usage.operations > 3
    bad = Evaluation()
    with pytest.raises(ContractError):
        NATURAL.add(1, -1, bad)
    assert bad.usage.operations > 0

    domain = FiniteSymbols(("a",))
    value = 1 << 100_000
    relation = CountingRelation(domain.type, 0, (0, value), ((WeightedArc(0, 1, value),), ()))
    check_failure(lambda e: relation.weight((0,), e), expected=ResourceLimit, budget=ResourceBudget(max_bytes=0))
    request = Evaluation()
    assert relation.weight((0,), request) == value * value
    assert request.usage.bytes > 25_000 and request.usage.operations > 100_000
