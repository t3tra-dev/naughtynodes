"""Evidence dependencies share the request scheduler, including deep, shared and cyclic graphs."""

from dataclasses import dataclass

import pytest
from tests.test_word_configs import finite_identity

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.encoded.word_pipeline import STORAGE, WordPipeline, pipeline_schema
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot, Stage, Transaction
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import IRHandle, Ref
from naughtynodes.foundation.semantics import Observation
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Derivation,
    Derive,
    FiniteControl,
    Functional,
    Premise,
    Proven,
    Unknown,
    Verdict,
)
from naughtynodes.standard import install_checkers


def test_deep_encoded_pipeline_executes_and_derives_without_recursion() -> None:
    domain = FiniteSymbols[str](("a",))
    root = Compiler().lower(finite_identity(domain), to=EncodedIR)
    for _ in range(400):
        payload = WordPipeline((Evaluation().snapshot(root),))
        owner = STORAGE.publish((pipeline_schema(domain.type, domain.type), domain.type), payload)
        root = EncodedIR.from_body(EncodedBody(owner))
    assert transduce(root, (0,)) == (0,)
    registry = Checkers(cache_size=0)
    install_checkers(registry)
    for property_ in (Functional, FiniteControl):
        request = Evaluation()
        result = registry.evaluate(root, property_, request)
        assert isinstance(result, Proven)
        result.evidence.verify(request.snapshot(root), property_)
        assert request.usage.bytes > 0


@dataclass(frozen=True)
class Body:
    observation: Observation
    children: tuple[Snapshot[object], ...] = ()


STAGE = Stage(DefinitionKey("tests.analysis", "graph"), Body)
RULE = DefinitionKey("tests.analysis", "derive-control")


def subject(snapshot: Snapshot[object]) -> IRHandle[object]:
    return IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))


def test_shared_dependencies_cycles_and_failed_requests(acceptor: ExistentialAcceptor[str]) -> None:
    assert acceptor.ir.observation is not None
    context, observation = acceptor.context, acceptor.ir.observation
    registry = Checkers(cache_size=0)
    visited: list[Snapshot[object]] = []
    cyclic = False

    def inspect(snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment | Derive:
        visited.append(snapshot)
        assert isinstance(snapshot.body, Body)
        if cyclic:
            return Derive(RULE, (subject(snapshot),), subject(snapshot))
        if not snapshot.body.children:
            return Assessment(Verdict.PROVEN)
        return Derive(RULE, tuple(subject(child) for child in snapshot.body.children), subject(snapshot))

    registry.register_derivation(
        Derivation(
            RULE, FiniteControl, STAGE, (Premise(STAGE, (FiniteControl,)),), lambda _s, _t, _e: True, repeated=True
        ),
        trusted=True,
    )
    registry.register(Checker(RULE, FiniteControl, STAGE, inspect), trusted=True)
    leaf = Transaction[Body](context, STAGE, lambda _: None).commit(Body(observation))
    root = leaf
    for _ in range(100):
        root = Transaction[Body](context, STAGE, lambda _: None).commit(Body(observation, (root, root)))
    request = Evaluation()
    proof = registry.evaluate(subject(root), FiniteControl, request)
    assert isinstance(proof, Proven) and len(visited) == 101
    assert visited.count(leaf) == 1
    assert registry.evaluate(subject(root), FiniteControl, request) is proof
    assert len(visited) == 101

    request = Evaluation()
    request.snapshot(subject(root))
    with request.allowance(ResourceBudget(max_operations=1)):
        assert isinstance(registry.evaluate(subject(root), FiniteControl, request), Unknown)
    assert isinstance(registry.evaluate(subject(root), FiniteControl, request), Proven)

    cyclic = True
    request = Evaluation()
    with pytest.raises(ContractError, match="Cyclic"):
        registry.evaluate(subject(leaf), FiniteControl, request)
    assert registry.known(leaf, FiniteControl) is None
    cyclic = False
    assert isinstance(registry.evaluate(subject(leaf), FiniteControl, request), Proven)


def test_unknown_requests_retry_and_unimplemented_derivations_allow_fallback(
    acceptor: ExistentialAcceptor[str],
) -> None:
    assert acceptor.ir.observation is not None
    registry = Checkers(cache_size=0)
    available = False

    def inspect(_snapshot: Snapshot[object], _evaluation: Evaluation) -> Assessment:
        return Assessment(Verdict.PROVEN if available else Verdict.UNKNOWN)

    registry.register(Checker(RULE, FiniteControl, STAGE, inspect), trusted=True)
    leaf = Transaction[Body](acceptor.context, STAGE, lambda _: None).commit(Body(acceptor.ir.observation))
    request = Evaluation()
    assert isinstance(registry.evaluate(subject(leaf), FiniteControl, request), Unknown)
    available = True
    proof = registry.evaluate(subject(leaf), FiniteControl, request)
    assert isinstance(proof, Proven)

    def missing(_sources: tuple[Snapshot[object], ...], _target: Snapshot[object], _e: Evaluation) -> bool:
        raise MissingImplementation("No structural correspondence for this representation.")

    rule = DefinitionKey("tests.analysis", "optional-derivation")
    registry.register_derivation(
        Derivation(rule, FiniteControl, STAGE, (Premise(STAGE, (FiniteControl,)),), missing), trusted=True
    )
    registry.register(
        Checker(
            rule,
            FiniteControl,
            STAGE,
            lambda snapshot, _e: Derive(rule, (subject(leaf),), subject(snapshot)),
            supports=lambda snapshot: snapshot.identity != leaf.identity,
            priority=10,
        ),
        trusted=True,
    )
    parent = Transaction[Body](acceptor.context, STAGE, lambda _: None).commit(Body(acceptor.ir.observation, (leaf,)))
    assert isinstance(registry.evaluate(subject(parent), FiniteControl, request), Proven)
    duplicate = DefinitionKey("tests.analysis", "ambiguous-checker")
    registry.register(Checker(duplicate, FiniteControl, STAGE, inspect), trusted=True)
    # A previous request-local success cannot conceal a changed registry's ambiguity.
    with pytest.raises(ContractError, match="Ambiguous"):
        registry.evaluate(subject(leaf), FiniteControl, request)
