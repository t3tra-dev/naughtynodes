"""An operation pins executable constraints and checks them within the construction request."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.context import Context
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit
from naughtynodes.foundation.ir import Attributes, OpSchema, Region, RegionBuilder, RegionRewriter, Stage
from naughtynodes.foundation.registry import DefinitionKey

STAGE = Stage(DefinitionKey("tests.constraints", "expressions"), Region)


def declaration(constraint: Callable[[Attributes, Evaluation], None]) -> OpSchema[int]:
    context = Context()
    integer = context.intern_type(DefinitionKey("tests.constraints", "integer"), int)
    return OpSchema(
        DefinitionKey("tests.constraints", "constant"),
        (),
        integer,
        stage=STAGE,
        attributes=(("value", int),),
        constraint=constraint,
    )


@dataclass(frozen=True)
class LowerBound:
    minimum: int = field(compare=False)

    def __call__(self, attributes: Attributes, evaluation: Evaluation) -> None:
        evaluation.consume(operations=1)
        value = attributes[0][1]
        if type(value) is not int or value < self.minimum:
            raise ContractError("Value is below the declared lower bound.")


def test_equal_constraint_objects_cannot_replace_a_published_definition() -> None:
    first, second = LowerBound(0), LowerBound(10)
    assert first == second and first is not second
    schema = declaration(first)
    replacement = replace(schema, constraint=second)
    assert schema != replacement
    assert len({schema, replacement}) == 2
    builder = RegionBuilder(schema.result.context, STAGE)
    root = builder.emit(schema, attributes=(("value", 1),))
    # Reject the declaration before invoking its stricter attribute constraint.
    with pytest.raises(ContractError, match="definition cannot change"):
        builder.emit(replacement, attributes=(("value", 1),))
    alias = replace(schema)
    assert alias == schema and hash(alias) == hash(schema)
    builder.emit(alias, attributes=(("value", 2),))
    source = builder.finish()
    assert source.schemas == (schema,) and source.schemas[0] is schema
    with RegionRewriter(source, Evaluation()) as rewrite:
        copied, value = rewrite.commit(root)
    assert copied.operations[value.index].attributes == (("value", 1),)
    # A distinct region can independently bind the same key to another implementation.
    other = RegionBuilder(schema.result.context, STAGE)
    other.emit(replacement, attributes=(("value", 10),))
    assert other.finish().schemas == (replacement,)


def test_standard_parameterized_constraints_reuse_their_executable_identity() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    first, second = language_ops(domain.type), language_ops(domain.type)
    assert first == second
    assert first.symbol.constraint is second.symbol.constraint
    assert first.symbol != language_ops(FiniteSymbols[str](("a", "b"), context=domain.context).type).symbol


def test_constraint_receives_the_request_and_invalid_attributes_publish_no_operation() -> None:
    requests: list[Evaluation] = []

    def check(attributes: Attributes, evaluation: Evaluation) -> None:
        requests.append(evaluation)
        evaluation.consume(operations=11, bytes=17)
        LowerBound(1)(attributes, evaluation)

    schema = declaration(check)
    request = Evaluation()
    builder = RegionBuilder(schema.result.context, STAGE, evaluation=request)
    with pytest.raises(ContractError, match="lower bound"):
        builder.emit(schema, attributes=(("value", 0),))
    spent = request.usage
    root = builder.emit(schema, attributes=(("value", 1),))
    source = builder.finish()
    assert requests == [request, request]
    assert root.index == 0 and len(source.operations) == 1
    assert spent.operations >= 12 and spent.bytes >= 17
    assert request.usage.operations > spent.operations and request.usage.bytes > spent.bytes


@pytest.mark.parametrize("resource", ("operations", "bytes"))
def test_constraint_budget_failure_discards_draft_and_retains_partial_usage(resource: str) -> None:
    completed: list[int] = []

    def check(_attributes: Attributes, evaluation: Evaluation) -> None:
        for index in range(10):
            evaluation.consume(operations=100, bytes=100)
            completed.append(index)

    schema = declaration(check)
    budget = ResourceBudget(max_operations=350) if resource == "operations" else ResourceBudget(max_bytes=550)
    request = Evaluation(budget)
    builder = RegionBuilder(schema.result.context, STAGE, evaluation=request)
    with pytest.raises(ResourceLimit):
        builder.emit(schema, attributes=(("value", 1),))
    assert 0 < len(completed) < 10
    assert request.usage.operations >= 100 * len(completed)
    assert request.usage.bytes >= 100 * len(completed)
    with pytest.raises(ConstructionError, match="closed"):
        builder.finish()


def test_rewriting_rechecks_constraints_under_its_own_request() -> None:
    requests: list[Evaluation] = []

    def check(_attributes: Attributes, evaluation: Evaluation) -> None:
        requests.append(evaluation)
        evaluation.consume(operations=1, bytes=10_000)

    schema = declaration(check)
    original = Evaluation()
    builder = RegionBuilder(schema.result.context, STAGE, evaluation=original)
    root = builder.emit(schema, attributes=(("value", 1),))
    source = builder.finish()
    original_usage = original.usage
    failed = Evaluation(ResourceBudget(max_bytes=5_000))
    with pytest.raises(ResourceLimit):
        RegionRewriter(source, failed)
    assert requests[-1] is failed and failed.usage.bytes > 0
    request = Evaluation()
    with RegionRewriter(source, request) as rewrite:
        copied, value = rewrite.commit(root)
    assert requests == [original, failed, request, request]
    assert original.usage == original_usage
    assert request.usage.bytes >= 20_000
    assert copied.operations[value.index].attributes == source.operations[root.index].attributes
