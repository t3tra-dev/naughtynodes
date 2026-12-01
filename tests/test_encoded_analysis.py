"""Encoded checks use layout semantics and explicit, snapshot-bound lowering derivations."""

from tests.test_counter import balanced
from tests.test_preparation import epsilon_machine

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_machine import lower
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.machine.opt import determinize
from naughtynodes.properties import (
    Checkers,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Proven,
    Refuted,
    Scope,
    Unknown,
)
from naughtynodes.standard import install_checkers


def test_builtin_layout_checks_without_source_evidence(alphabet: FiniteSymbols[str]) -> None:
    registry = Checkers()
    install_checkers(registry)
    source = epsilon_machine(alphabet)
    encoded = lower(source.ir, checkers=registry)
    assert isinstance(registry.evaluate(encoded, Deterministic, Evaluation()), Refuted)
    for property_ in (FiniteControl, FiniteConfigurations, FiniteConfigurations.within(Scope.REACHABLE)):
        assert isinstance(registry.evaluate(encoded, property_, Evaluation()), Proven)


def test_lowering_connects_preexisting_evidence_for_exact_snapshots(alphabet: FiniteSymbols[str]) -> None:
    registry = Checkers()
    install_checkers(registry)
    source = determinize(epsilon_machine(alphabet).ir, checkers=registry)
    for property_ in (Deterministic, FiniteControl, FiniteConfigurations):
        assert isinstance(registry.evaluate(source, property_, Evaluation()), Proven)
    encoded = lower(source, checkers=registry)
    for property_ in (Deterministic, FiniteControl, FiniteConfigurations):
        result = registry.evaluate(encoded, property_, Evaluation())
        assert isinstance(result, Proven)
        assert result.evidence.checker == DefinitionKey(
            "naughtynodes.encoded", f"from-machine.{property_.definition.name}.{property_.scope.name}"
        )
        assert result.evidence.premises == (Evaluation().snapshot(source).identity,)
        result.evidence.verify(Evaluation().snapshot(encoded), property_)


def test_counter_control_is_finite_but_config_space_is_not() -> None:
    pipeline = Compiler()
    encoded = pipeline.lower(balanced(), to=EncodedIR)
    assert isinstance(pipeline.checkers.evaluate(encoded, FiniteControl, Evaluation()), Proven)
    assert isinstance(pipeline.checkers.evaluate(encoded, FiniteConfigurations, Evaluation()), Refuted)
    assert isinstance(
        pipeline.checkers.evaluate(encoded, FiniteConfigurations.within(Scope.REACHABLE), Evaluation()), Unknown
    )


def test_derivation_rejects_a_different_machine_with_the_same_schema(alphabet: FiniteSymbols[str]) -> None:
    from naughtynodes.models import ExistentialAcceptor

    registry = Checkers()
    install_checkers(registry)
    first = determinize(epsilon_machine(alphabet).ir, checkers=registry)
    assert isinstance(registry.evaluate(first, Deterministic, Evaluation()), Proven)
    target = lower(first, checkers=registry)
    Evaluation().snapshot(target)
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        q = b.state()
        b.set_initial(q)
        other = b.finish().ir
    result = registry.derive(
        DefinitionKey("naughtynodes.encoded", "from-machine.deterministic.ALL_CONFIGS"), (other,), target, Evaluation()
    )
    assert isinstance(result, Unknown)
