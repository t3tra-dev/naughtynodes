"""Pattern iteration revisits generated expressions and never publishes a failed draft."""

from typing import cast

import pytest

from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR, LanguageBuilder
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import Expression
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.ir import Value
from naughtynodes.foundation.rewriting import Match, Patterns, RewritePattern, rewrite_region
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor


def test_patterns_revisit_generated_nodes_and_users_and_preserve_language(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.concat(b.star(b.empty()), b.symbol("0")))
    body = Evaluation().snapshot(source).body
    ops = language_ops(alphabet.type)
    rules = Patterns()

    def first_is(match: Match, operation: DefinitionKey) -> bool:
        definition = match.lookup(match.operands[0])
        return definition is not None and definition[0].definition == operation

    rules.register(
        RewritePattern(
            DefinitionKey("tests.rewrite", "empty-star"),
            ops.star,
            lambda match, _e: first_is(match, ops.empty.definition),
            lambda rw, _match, _e: rw.op(ops.epsilon),
        )
    )
    rules.register(
        RewritePattern(
            DefinitionKey("tests.rewrite", "empty-prefix"),
            ops.concat,
            lambda match, _e: first_is(match, ops.epsilon.definition),
            lambda _rw, match, _e: match.operands[1],
        )
    )
    request = Evaluation()
    result = rewrite_region(body.region, (body.root,), rules, request).require_convergence()
    assert len(result.applications) == 2 and len(result.region.operations) == 1
    assert len(body.region.operations) == 4
    transformed = AlgebraicIR.from_region(result.region, cast(Value[Expression], result.roots[0]), body.schema)
    left = ExistentialAcceptor(alphabet, compiler.lower(source, to=MachineIR))
    right = ExistentialAcceptor(alphabet, compiler.lower(transformed, to=MachineIR))
    assert isinstance(automata.equivalent(left, right), automata.Equivalent)
    assert sum(d.code == "applied-rewrite" for d in request.diagnostics) == 2


def test_frozen_patterns_and_benefit_order_are_explicit(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.union(b.symbol("0"), b.symbol("1")))
    body = Evaluation().snapshot(source).body
    rules = Patterns()
    ops = language_ops(alphabet.type)
    low = RewritePattern(
        DefinitionKey("tests.rewrite", "left"), ops.union, lambda _m, _e: True, lambda _rw, match, _e: match.operands[0]
    )
    rules.register(low)
    frozen = rules.freeze()
    rules.register(
        RewritePattern(
            DefinitionKey("tests.rewrite", "right"),
            ops.union,
            lambda _m, _e: True,
            lambda _rw, match, _e: match.operands[1],
            benefit=10,
        )
    )
    earlier = rewrite_region(body.region, (body.root,), frozen, Evaluation())
    later = rewrite_region(body.region, (body.root,), rules, Evaluation())
    assert earlier.region.operations[0].attributes == (("index", 0),)
    assert later.region.operations[0].attributes == (("index", 1),)
    with pytest.raises(ContractError, match="already registered"):
        rules.register(low)


def test_nonconvergence_and_resource_failure_are_distinct(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.star(b.symbol("0")))
    body = Evaluation().snapshot(source).body
    ops = language_ops(alphabet.type)
    rules = Patterns()
    rules.register(
        RewritePattern(
            DefinitionKey("tests.rewrite", "grow"),
            ops.star,
            lambda _m, _e: True,
            lambda rw, match, _e: rw.op(ops.star, rw.op(ops.star, match.operands[0])),
        )
    )
    request = Evaluation()
    result = rewrite_region(body.region, (body.root,), rules, request, max_rewrites=3)
    assert not result.converged and len(result.applications) == 3
    with pytest.raises(ContractError, match="fixed point"):
        result.require_convergence()
    assert any(d.code == "rewrite-cutoff" for d in request.diagnostics)
    with pytest.raises(ResourceLimit):
        rewrite_region(body.region, (body.root,), rules, Evaluation(ResourceBudget(max_operations=1)))
    assert Evaluation().snapshot(source).body is body and len(body.region.operations) == 2


def test_no_progress_is_rejected_and_match_only_never_edits(alphabet: FiniteSymbols[str]) -> None:
    with LanguageBuilder(input_domain=alphabet) as b:
        source = b.finish(b.symbol("0"))
    body = Evaluation().snapshot(source).body
    ops = language_ops(alphabet.type)
    rules = Patterns()
    rules.register(
        RewritePattern(
            DefinitionKey("tests.rewrite", "noop"), ops.symbol, lambda _m, _e: True, lambda _rw, match, _e: match.value
        )
    )
    with pytest.raises(ContractError, match="progress"):
        rewrite_region(body.region, (body.root,), rules, Evaluation())
    untouched = rewrite_region(body.region, (body.root,), (), Evaluation(), max_rewrites=0)
    assert untouched.converged and not untouched.applications
