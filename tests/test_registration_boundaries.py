"""Planning and execution consume host registrations; they do not grant themselves trust."""

import pytest
from tests.test_config_bounds import bounded

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering.from_weighted_output import lower_view
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import MissingImplementation, PreconditionError
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import (
    BOUNDS,
    BOUNDS_VERIFIER,
    FINITE_REACHABLE,
    ConfigBounds,
    verify_invariant,
)
from naughtynodes.machine.config_opt import simplify_reachable
from naughtynodes.machine.paths import EpsilonAcyclic
from naughtynodes.machine.repr import STAGE
from naughtynodes.machine.unfold import unfold
from naughtynodes.machine.weighted_output import eliminate_epsilon
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import Assessment, Certificate, Checker, Checkers, Proven, Unknown, Verdict
from naughtynodes.standard import install_checkers


def test_config_analysis_and_certificate_validation_require_explicit_host_installation() -> None:
    source = bounded(2)
    registry = Checkers()
    snapshot = Evaluation().snapshot(source)
    bounds = ConfigBounds(((Interval(0, 2),),))
    certificate = Certificate(snapshot.identity, FINITE_REACHABLE, source.ir.observation, bounds)
    with pytest.raises(MissingImplementation, match="host has not registered"):
        verify_invariant(snapshot, bounds, Evaluation(), checkers=registry)
    with pytest.raises(MissingImplementation, match="host has not registered"):
        unfold(source.ir, certificate=certificate, checkers=registry)
    unfolding = unfold(source.ir, checkers=registry)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(unfolding)
    simplified = simplify_reachable(source.ir, checkers=registry)
    with pytest.raises(MissingImplementation, match="host has not registered"):
        Evaluation().snapshot(simplified)
    assert not unfolding.reference.cached and not simplified.reference.cached
    assert registry.registered_analysis(BOUNDS) is None
    assert not registry.contains_verifier(BOUNDS_VERIFIER)
    assert isinstance(registry.evaluate(source, FINITE_REACHABLE, Evaluation()), Unknown)
    install_checkers(registry)
    assert isinstance(verify_invariant(snapshot, bounds, Evaluation(), checkers=registry), Proven)
    Evaluation().snapshot(unfold(source.ir, certificate=certificate, checkers=registry))


def test_weighted_preparation_preserves_empty_and_refusing_host_registries() -> None:
    domain = FiniteSymbols(("a",))
    with WeightedTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        b.transition(source=q, target=r, input=None, output=b.word(("a",)))
        source = b.finish()
    registry = Checkers()
    plans = (eliminate_epsilon(source.ir, checkers=registry), lower_view(source.ir, checkers=registry))
    definition = DefinitionKey("naughtynodes.weighted-output", "check-epsilon-acyclic")
    assert not registry.contains(definition)
    for plan in plans:
        with pytest.raises(PreconditionError):
            Evaluation().snapshot(plan)
        assert not plan.reference.cached
    assert not registry.contains(definition)
    assert isinstance(registry.evaluate(source, EpsilonAcyclic, Evaluation()), Unknown)
    install_checkers(registry)
    assert isinstance(registry.evaluate(source, EpsilonAcyclic, Evaluation()), Proven)
    Evaluation().snapshot(lower_view(source.ir, checkers=registry))

    refusing = Checkers()
    refusing.register(
        Checker(
            DefinitionKey("tests.host", "refuse-epsilon"),
            EpsilonAcyclic,
            STAGE,
            lambda _s, _e: Assessment(Verdict.REFUTED, "Host declined this transform."),
        ),
        trusted=True,
    )
    with pytest.raises(PreconditionError, match="Host declined"):
        Evaluation().snapshot(lower_view(source.ir, checkers=refusing))
    assert not refusing.contains(definition)
