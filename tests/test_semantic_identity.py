"""Semantic identities keep parameter kinds and independent algebra roles intact."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from struct import pack, unpack

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic.builders import LanguageBuilder
from naughtynodes.algebraic.repr import AlgebraicIR, expression_type
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.ir import Attribute, Attributes, attribute_key
from naughtynodes.foundation.semantics import SemanticMapping, equal_values
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Analysis, Assessment, Checker, Checkers, Property, Proven, Refuted, Verdict
from naughtynodes.semantics.acceptance import acceptor_schema


@pytest.mark.parametrize("left,right", [(True, 1), (1, 1.0), ((True,), (1,)), (0.0, -0.0)])
def test_parameter_identity_constrains_observations_and_evidence(
    acceptor: ExistentialAcceptor[str], left: Attribute, right: Attribute
) -> None:
    observation = acceptor.ir.observation
    assert observation is not None
    first = replace(observation, parameters=(("mode", left),))
    second = replace(observation, parameters=(("mode", right),))
    assert first != second and len({first, second}) == 2
    with pytest.raises(ContractError, match="parameters"):
        SemanticMapping.preserve(first.meaning).bind(first, second)
    # An explicit change of observation does not authorize identity query execution.
    assert not SemanticMapping(frozenset({first.meaning}), target=second.meaning).bind(first, second).executable

    claim = Property(DefinitionKey("tests.identity", "claim"), bool, parameters=first.parameters)
    other = replace(claim, parameters=second.parameters)
    checks = Checkers()
    for name, property_, verdict in (("left", claim, Verdict.PROVEN), ("right", other, Verdict.REFUTED)):
        checks.register(
            Checker(
                DefinitionKey("tests.identity", name),
                property_,
                STAGE,
                lambda _s, _e, verdict=verdict: Assessment(verdict),
            ),
            trusted=True,
        )
    request = Evaluation()
    proof = checks.evaluate(acceptor, claim, request)
    assert isinstance(proof, Proven)
    assert isinstance(checks.evaluate(acceptor, other, request), Refuted)
    with pytest.raises(ContractError, match="does not apply"):
        proof.evidence.verify(request.snapshot(acceptor), other)


def test_analysis_keys_preserve_nested_types_in_request_and_registry_caches(acceptor: ExistentialAcceptor[str]) -> None:
    calls: list[str] = []

    def compute(_source: Snapshot[object], options: Attributes, _request: Evaluation) -> str:
        result = repr(options)
        calls.append(result)
        return result

    checks = Checkers()
    analysis = Analysis(DefinitionKey("tests.identity", "options"), STAGE, compute)
    snapshot = Evaluation().snapshot(acceptor)
    options: tuple[Attributes, ...] = tuple((("mode", (value,)),) for value in (True, 1, 1.0))
    for request in (Evaluation(), Evaluation()):
        for option in options:
            assert checks.analyze(analysis, snapshot, request, options=option) == repr(option)
    assert len(calls) == 3


def test_float_attribute_identity_is_stable_and_preserves_bits() -> None:
    value = float("nan")
    assert attribute_key(value) == attribute_key(unpack("!d", pack("!d", value))[0])
    assert attribute_key(0.0) != attribute_key(-0.0)


def test_attribute_identity_is_independent_of_sharing_and_preserves_positions() -> None:
    child: Attribute = (0, (1,))
    shared = (child, child, child)
    copied = tuple(tuple([0, tuple([1])]) for _ in range(3))
    assert copied[0] is not copied[1]
    assert attribute_key(shared) == attribute_key(copied)
    assert attribute_key((child, (2,))) != attribute_key(((2,), child))
    assert attribute_key((child, child)) != attribute_key(child)
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    observation = schema.observation
    assert observation is not None
    first = replace(observation, parameters=(("shared", shared),))
    second = replace(observation, parameters=(("shared", copied),))
    assert first == second and hash(first) == hash(second)
    assert expression_type(replace(schema, observation=first)) == expression_type(replace(schema, observation=second))


@pytest.mark.parametrize("depth", (16, 1200))
def test_shared_value_dags_keep_linear_identity_and_comparison_work(depth: int) -> None:
    left: Attribute = 0
    right: Attribute = 0
    different: Attribute = 1
    for _ in range(depth):
        left, right, different = (left, left), (right, right), (different, different)
    request = Evaluation(ResourceBudget(max_operations=10 * depth, max_bytes=512 * depth))
    key = attribute_key(left, request)
    assert len(key) <= 5 * depth
    assert key == attribute_key(right) and key != attribute_key(different)
    # Publication validation and comparison each traverse the shared DAG once.
    comparison = Evaluation(ResourceBudget(max_operations=16 * depth, max_bytes=256 * depth))
    assert equal_values(left, right, comparison)
    assert not equal_values(left, different, Evaluation())
    operations: tuple[Callable[[Evaluation], object], ...] = (
        lambda e: attribute_key(left, e),
        lambda e: equal_values(left, right, e),
    )
    for operation in operations:
        limited = Evaluation(ResourceBudget(max_operations=8))
        with pytest.raises(ResourceLimit):
            operation(limited)
        assert limited.usage.operations == 8 and limited.usage.bytes > 0
    assert attribute_key(left) == key


def test_record_dag_comparison_shares_pairs_without_accepting_cycles() -> None:
    @dataclass(frozen=True)
    class Record:
        value: object

    left: object = 0
    right: object = 0
    for _ in range(100):
        left, right = Record((left, left)), Record((right, right))
    request = Evaluation(ResourceBudget(max_operations=4000, max_bytes=50_000))
    assert equal_values(left, right, request)
    cycle = Record(None)
    object.__setattr__(cycle, "value", cycle)
    with pytest.raises(ContractError, match="cycle"):
        equal_values(cycle, cycle, Evaluation())


def test_expression_types_preserve_optional_semantic_roles() -> None:
    domain = FiniteSymbols(("a",))
    original = acceptor_schema(domain.type)
    changed = replace(original, aggregation=None, output_monoid=original.aggregation)
    assert original != changed and expression_type(original) != expression_type(changed)
    with LanguageBuilder(input_domain=domain) as builder:
        source = builder.finish(builder.symbol("a"))
    body = Evaluation().snapshot(source).body
    with pytest.raises(ContractError, match="declared semantics"):
        AlgebraicIR.from_region(body.region, body.root, changed)
    assert AlgebraicIR.from_region(body.region, body.root, original).schema == original


def test_expression_publication_binds_the_complete_observation() -> None:
    domain = FiniteSymbols(("a",))
    with LanguageBuilder(input_domain=domain) as builder:
        source = builder.finish(builder.symbol("a"))
    body = Evaluation().snapshot(source).body
    schema, observation = source.schema, source.observation
    assert observation is not None
    other_result = domain.context.intern_type(DefinitionKey("tests.identity", "other-result"), bool)
    alternatives = (
        None,
        replace(observation, meaning=DefinitionKey("tests.identity", "other-observation")),
        replace(observation, result=other_result),
        replace(observation, parameters=(("mode", True),)),
    )
    for alternative in alternatives:
        changed = replace(schema, observation=alternative)
        assert expression_type(schema) != expression_type(changed)
        with pytest.raises(ContractError, match="declared semantics"):
            AlgebraicIR.from_region(body.region, body.root, changed)
    same = replace(schema, observation=replace(observation))
    assert AlgebraicIR.from_region(body.region, body.root, same).schema == schema


def test_expression_observation_identity_preserves_all_attribute_kinds() -> None:
    schema = acceptor_schema(FiniteSymbols(("a",)).type)
    observation = schema.observation
    assert observation is not None
    deep: Attribute = 1 << 16_000
    for _ in range(1200):
        deep = (deep,)
    values: tuple[Attribute, ...] = (True, 1, 1.0, 0.0, -0.0, b"\x00", "00", deep)
    types = tuple(
        expression_type(replace(schema, observation=replace(observation, parameters=(("mode", value),))))
        for value in values
    )
    assert len(set(types)) == len(values)
    nan = float("nan")
    first, second = (replace(observation, parameters=(("mode", v),)) for v in (nan, unpack("!d", pack("!d", nan))[0]))
    assert expression_type(replace(schema, observation=first)) == expression_type(replace(schema, observation=second))


def test_derived_definition_keys_preserve_components_and_optional_roles() -> None:
    first, second = DefinitionKey("tests.a", "b"), DefinitionKey("tests", "a.b")
    base = DefinitionKey("tests", "composition")
    assert str(first) == str(second) and first != second
    variants = (base.derive(first), base.derive(second), base.derive(first, None), base.derive(None, first))
    assert len(set(variants)) == 4
    assert base.derive(first, second) != base.derive(second, first)


def test_output_checker_registration_does_not_use_display_names() -> None:
    from naughtynodes.foundation.capabilities import Capability
    from naughtynodes.machine.output_analysis import OutputSource, install
    from naughtynodes.machine.weighted_output import OUTPUT_SUPPORT
    from naughtynodes.models import WeightedTransducer
    from naughtynodes.properties import Functional, Unambiguous

    domain = FiniteSymbols(("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as builder:
        q = builder.state()
        builder.set_initial(q)
        builder.set_final(q)
        machine = builder.finish()
    absent = Capability[object, OutputSource](DefinitionKey("tests.a", "b"), lambda _: None)
    implemented = Capability(DefinitionKey("tests", "a.b"), OUTPUT_SUPPORT.resolve)
    for order in ((absent, implemented), (implemented, absent)):
        checks = Checkers()
        for capability in order:
            install(checks, capability, trusted=True)
        for property_ in (Functional, Unambiguous):
            assert isinstance(checks.evaluate(machine, property_, Evaluation()), Proven)
