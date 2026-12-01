"""Atomic typed rewrites, bounded analysis caching, and host-authorized evidence transfer."""

import gc
from dataclasses import replace
from typing import cast
from weakref import ref

import pytest

from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR, LanguageBuilder
from naughtynodes.algebraic.analysis import SYNTAX, ClosedExpression
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.opt import SIMPLIFY, simplify
from naughtynodes.algebraic.repr import STAGE, AlgebraicBody
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Evaluation, OptimizationContract, Ref, ResourceBudget
from naughtynodes.foundation.ir import RegionBuilder, RegionRewriter, Snapshot, Transaction, Value
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Passes,
    Property,
    Proven,
    Scope,
    Transformation,
    Unknown,
    Verdict,
    check,
)
from naughtynodes.semantics.acceptance import LANGUAGE


def test_simplification_is_deferred_and_preserves_language(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        symbol = b.symbol("0")
        expression = b.finish(b.concat(b.star(b.empty()), b.union(b.empty(), b.union(symbol, symbol))))
    before = Evaluation().snapshot(expression)
    simplified = simplify(expression)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_operations=0)).snapshot(simplified)
    after = Evaluation().snapshot(simplified)
    assert before.identity != after.identity and before.stage == after.stage
    assert len(before.body.region.operations) == 6
    assert len(after.body.region.operations) == 1
    left = ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR))
    right = ExistentialAcceptor(alphabet, compiler.lower(simplified, to=MachineIR))
    assert isinstance(automata.equivalent(left, right), automata.Equivalent)


def test_rewriter_rejects_type_scope_cycles_and_keeps_original(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        expression = b.finish(b.symbol("0"))
    source = Evaluation().snapshot(expression)
    body = source.body
    ops = language_ops(alphabet.type)
    foreign = RegionBuilder(alphabet.context, STAGE)
    foreign_value = foreign.emit(ops.epsilon)
    with RegionRewriter(body.region, Evaluation()) as rw:
        with pytest.raises(ConstructionError, match="another region"):
            rw.replace(body.root, foreign_value)
        other_type = alphabet.context.intern_type(DefinitionKey("tests", "integer"), int)
        from naughtynodes.foundation.ir import OpSchema

        wrong = rw.op(OpSchema(DefinitionKey("tests", "constant"), (), other_type, stage=STAGE))
        with pytest.raises(ContractError, match="type"):
            rw.replace(body.root, cast(Value[object], wrong))
        recursive = rw.op(ops.star, body.root)
        rw.replace(body.root, recursive)
        with pytest.raises(ConstructionError, match="Cyclic"):
            rw.commit(body.root)
        with pytest.raises(ConstructionError, match="closed"):
            rw.op(ops.empty)
    assert Evaluation().snapshot(expression) is source
    assert ExistentialAcceptor(alphabet, compiler.lower(expression, to=MachineIR)).accepts(("0",))


def test_deep_simplification_dag_is_iterative(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        root = b.symbol("0")
        for _ in range(1500):
            root = b.concat(b.epsilon(), root)
        expression = b.finish(root)
    assert len(Evaluation().snapshot(simplify(expression)).body.region.operations) == 1


def test_cached_analysis_and_trusted_simplification_reissue_evidence(alphabet: FiniteSymbols[str]) -> None:
    calls: list[int] = []
    registry = Checkers(cache_size=8)

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.PROVEN)

    registry.register(Checker(DefinitionKey("tests", "closed"), ClosedExpression, STAGE, inspect), trusted=True)
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.concat(b.epsilon(), b.symbol("0")))
    before = check(source, ClosedExpression, checkers=registry)
    assert isinstance(before, Proven)
    assert check(source, ClosedExpression, checkers=registry) is before
    result = simplify(source, checkers=registry)
    after = check(result, ClosedExpression, checkers=registry)
    assert isinstance(after, Proven) and len(calls) == 1
    assert after.evidence.subject != before.evidence.subject
    assert after.evidence.assumptions == (SIMPLIFY.definition,)
    with pytest.raises(ContractError, match="this snapshot"):
        before.evidence.verify(Evaluation().snapshot(result), ClosedExpression)


@pytest.mark.parametrize(
    "trusted,preserves,touches_syntax,expected",
    [
        (False, True, True, 2),
        (True, False, True, 2),
        (True, True, True, 1),
        (True, False, False, 1),
        (True, False, None, 2),
    ],
)
def test_only_host_trusted_preservation_transfers_proofs(
    alphabet: FiniteSymbols[str],
    trusted: bool,
    preserves: bool,
    touches_syntax: bool | None,
    expected: int,
) -> None:
    calls: list[int] = []
    analyses = Checkers()

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.PROVEN)

    analyses.register(Checker(DefinitionKey("tests", "counted"), ClosedExpression, STAGE, inspect), trusted=True)
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.epsilon())
    assert isinstance(check(source, ClosedExpression, checkers=analyses), Proven)

    def copy(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
        body = snapshot.body
        return evaluation.snapshot(AlgebraicIR.from_region(body.region, body.root, body.schema))

    contract = OptimizationContract(
        DefinitionKey("tests", "copy"),
        (STAGE,),
        STAGE,
        preserves=frozenset({ClosedExpression.definition}) if preserves else frozenset(),
        effects=None if touches_syntax is None else frozenset({SYNTAX}) if touches_syntax else frozenset(),
        unchanged=frozenset({SYNTAX}) if touches_syntax is False else frozenset(),
        semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    )
    passes = Passes[AlgebraicBody]()
    passes.register(Transformation(contract, copy), trusted=trusted)
    result = AlgebraicIR(passes.plan(source, contract.definition, lambda _: None, checkers=analyses), source.schema)
    assert isinstance(check(result, ClosedExpression, checkers=analyses), Proven)
    assert len(calls) == expected


@pytest.mark.parametrize(
    "dependencies,unchanged,expected",
    [
        (frozenset({SYNTAX}), frozenset[DefinitionKey](), 2),
        (frozenset({SYNTAX}), frozenset({SYNTAX}), 1),
        (frozenset({SYNTAX, DefinitionKey("tests", "extension-part")}), frozenset({SYNTAX}), 2),
        (None, frozenset({SYNTAX}), 2),
    ],
)
def test_dependency_transfer_requires_explicit_coverage(
    alphabet: FiniteSymbols[str],
    dependencies: frozenset[DefinitionKey] | None,
    unchanged: frozenset[DefinitionKey],
    expected: int,
) -> None:
    property_ = Property(DefinitionKey("tests", "component-fact"), bool, dependencies)
    calls: list[int] = []

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.PROVEN)

    registry = Checkers()
    registry.register(Checker(DefinitionKey("tests", "components"), property_, STAGE, inspect), trusted=True)
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.epsilon())
    assert isinstance(check(source, property_, checkers=registry), Proven)

    def copy(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
        body = snapshot.body
        return evaluation.snapshot(AlgebraicIR.from_region(body.region, body.root, body.schema))

    # An empty effects set is not a declaration about an extension's components.
    contract = replace(SIMPLIFY, preserves=frozenset(), effects=frozenset(), unchanged=unchanged)
    passes = Passes[AlgebraicBody]()
    passes.register(Transformation(contract, copy), trusted=True)
    result = AlgebraicIR(passes.plan(source, contract.definition, lambda _: None, checkers=registry), source.schema)
    assert isinstance(check(result, property_, checkers=registry), Proven)
    assert len(calls) == expected


def test_changed_and_unchanged_components_cannot_overlap() -> None:
    with pytest.raises(ContractError, match="same component"):
        replace(SIMPLIFY, unchanged=frozenset({SYNTAX}))


def test_unknown_is_not_cached_and_registry_trust_is_isolated(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.epsilon())
    calls: list[int] = []

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.UNKNOWN if len(calls) == 1 else Verdict.PROVEN)

    analyses = Checkers(cache_size=1)
    checker = Checker(DefinitionKey("tests", "sometimes"), ClosedExpression, STAGE, inspect)
    analyses.register(checker, trusted=True)
    assert isinstance(check(source, ClosedExpression, checkers=analyses), Unknown)
    assert isinstance(check(source, ClosedExpression, checkers=analyses), Proven)
    other = Checkers()
    other.register(checker)
    assert isinstance(check(source, ClosedExpression, checkers=other), Unknown)
    assert len(calls) == 3


def test_analysis_cache_evicts_by_snapshot(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        first = b.finish(b.epsilon())
    with LanguageBuilder(input_domain=alphabet) as b:
        second = b.finish(b.epsilon())
    calls: list[int] = []

    def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        calls.append(1)
        return Assessment(Verdict.PROVEN)

    analyses = Checkers(cache_size=1)
    analyses.register(Checker(DefinitionKey("tests", "bounded"), ClosedExpression, STAGE, inspect), trusted=True)
    for source in (first, first, second, second, first):
        assert isinstance(check(source, ClosedExpression, checkers=analyses), Proven)
    assert len(calls) == 3


@pytest.mark.parametrize("cache_size", (0, 1))
def test_preserved_facts_keep_exact_subject_scope_and_parameters(alphabet: FiniteSymbols[str], cache_size: int) -> None:
    with LanguageBuilder(input_domain=alphabet) as builder:
        source = builder.finish(builder.epsilon())
    property_ = Property(
        DefinitionKey("tests", "bounded-expression"),
        int,
        scope=Scope.REACHABLE,
        parameters=(("bound", 3),),
    )
    checks = Checkers(cache_size=cache_size)
    checks.register(
        Checker(
            DefinitionKey("tests", "bounded-inspect"),
            property_,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    contract = replace(SIMPLIFY, preserves=frozenset({property_.definition}), effects=None)

    def copy(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
        return Transaction[AlgebraicBody](snapshot.context, STAGE, lambda _: None).commit(
            snapshot.body, evaluation=evaluation
        )

    request = Evaluation()
    transformation = Transformation(contract, copy, requires=(property_,))
    after = checks.apply(transformation, source, request, lambda _: None, trusted=True)
    retained = AlgebraicIR(Ref.ready(after.context, STAGE, after, lambda _: None), source.schema)
    # Ordinary checking stays in the request/cache. Evict it before reuse, and
    # use a registry with no registered checker for the completed result.
    siblings = tuple(AlgebraicIR.from_region(after.body.region, after.body.root, after.body.schema) for _ in range(3))
    for sibling in siblings:
        assert isinstance(check(sibling, property_, checkers=checks), Proven)
    fresh = Checkers(cache_size=0)
    proof = fresh.evaluate(retained, property_, Evaluation())
    assert isinstance(proof, Proven)
    assert proof.evidence.subject == after.identity
    assert proof.evidence.premises == (request.snapshot(source).identity,)
    assert contract.definition in proof.evidence.assumptions
    assert fresh.known(after, property_.within(Scope.ALL_CONFIGS)) is None
    assert fresh.known(after, replace(property_, parameters=(("bound", 4),))) is None
    assert fresh.known(Evaluation().snapshot(siblings[-1]), property_) is None
    with pytest.raises(ContractError, match="this snapshot"):
        proof.evidence.verify(request.snapshot(source), property_)
    owner = ref(after)
    del after, retained, request
    gc.collect()
    assert owner() is None  # Retaining the proof does not retain its subject.


def test_preservation_records_publish_atomically_and_retry(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as builder:
        source = builder.finish(builder.epsilon())
    properties = (ClosedExpression, replace(ClosedExpression, parameters=(("variant", 1),)))
    checks = Checkers(cache_size=0)
    for index, property_ in enumerate(properties):
        checks.register(
            Checker(
                DefinitionKey("tests", f"atomic-inspect-{index}"),
                property_,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
            ),
            trusted=True,
        )
    request = Evaluation()
    before = request.snapshot(source)
    after = Transaction[AlgebraicBody](source.context, STAGE, lambda _: None).commit(before.body)
    for property_ in properties:
        assert isinstance(checks.evaluate(source, property_, request), Proven)
    transformation = Transformation(SIMPLIFY, lambda _s, _e: after)
    fresh = Checkers()
    with request.allowance(ResourceBudget(max_bytes=250)), pytest.raises(ResourceLimit, match="bytes"):
        checks.apply(transformation, source, request, lambda _: None, trusted=True)
    assert all(fresh.known(after, property_) is None for property_ in properties)
    partial = request.usage
    assert checks.apply(transformation, source, request, lambda _: None, trusted=True) is after
    assert request.usage.bytes > partial.bytes
    for property_ in properties:
        result = fresh.known(after, property_)
        assert isinstance(result, Proven) and result.evidence.premises == (before.identity,)


def test_identity_preservation_does_not_create_self_premises(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as builder:
        source = builder.finish(builder.epsilon())
    checks = Checkers(cache_size=0)
    checks.register(
        Checker(
            DefinitionKey("tests", "identity-inspect"),
            ClosedExpression,
            STAGE,
            lambda _s, _e: Assessment(Verdict.PROVEN),
        ),
        trusted=True,
    )
    request = Evaluation()
    result = checks.evaluate(source, ClosedExpression, request)
    assert isinstance(result, Proven)
    after = checks.apply(Transformation(SIMPLIFY, lambda s, _e: s), source, request, lambda _: None, trusted=True)
    preserved = Checkers().known(after, ClosedExpression)
    assert isinstance(preserved, Proven)
    assert preserved is result and not preserved.evidence.premises


def test_preservation_cost_does_not_include_unrelated_cached_subjects(alphabet: FiniteSymbols[str]) -> None:
    def transfer_cost(unrelated: int) -> tuple[int, int]:
        with LanguageBuilder(input_domain=alphabet) as builder:
            source = builder.finish(builder.epsilon())
        checks = Checkers(cache_size=256)
        checks.register(
            Checker(
                DefinitionKey("tests", "indexed-inspect"),
                ClosedExpression,
                STAGE,
                lambda _s, _e: Assessment(Verdict.PROVEN),
            ),
            trusted=True,
        )
        request = Evaluation()
        before = request.snapshot(source)
        for _ in range(unrelated):
            sibling = AlgebraicIR.from_region(before.body.region, before.body.root, before.body.schema)
            assert isinstance(checks.evaluate(sibling, ClosedExpression, request), Proven)
        assert isinstance(checks.evaluate(source, ClosedExpression, request), Proven)
        after = Transaction[AlgebraicBody](source.context, STAGE, lambda _: None).commit(before.body)
        usage = request.usage
        checks.apply(Transformation(SIMPLIFY, lambda _s, _e: after), source, request, lambda _: None, trusted=True)
        return request.usage.operations - usage.operations, request.usage.bytes - usage.bytes

    assert transfer_cost(64) == transfer_cost(0)


def test_trusted_pass_failure_is_not_cached_or_published(alphabet: FiniteSymbols[str]) -> None:
    from naughtynodes.foundation.context import Context
    from naughtynodes.foundation.ir import Transaction

    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.epsilon())
    original = Evaluation().snapshot(source)
    calls: list[int] = []

    def invalid(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
        calls.append(1)
        return Transaction[AlgebraicBody](Context(), STAGE, lambda _: None).commit(snapshot.body)

    passes = Passes[AlgebraicBody]()
    passes.register(Transformation(SIMPLIFY, invalid), trusted=True)
    plan = AlgebraicIR(passes.plan(source, SIMPLIFY.definition, lambda _: None), source.schema)
    for _ in range(2):
        with pytest.raises(ContractError, match="context"):
            Evaluation().snapshot(plan)
    assert calls == [1, 1]
    assert Evaluation().snapshot(source) is original
