from dataclasses import dataclass, replace

import pytest
from nn_demo.config import propose_bounds
from tests.test_config_bounds import bounded

from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import (
    BOUNDS_VERIFIER,
    FINITE_REACHABLE,
    ConfigBounds,
    install_bounds_verifier,
    validate_bounds,
    validate_invariant,
    verify_invariant,
)
from naughtynodes.machine.repr import STAGE
from naughtynodes.machine.unfold import unfold
from naughtynodes.models import CounterMachine, ExistentialAcceptor
from naughtynodes.properties import (
    Certificate,
    CertificateVerifier,
    Checkers,
    FiniteConfigurations,
    Property,
    Proven,
    Unknown,
    Verdict,
)


def test_certificate_cannot_override_property_scope_matching() -> None:
    @dataclass(frozen=True, slots=True, eq=False)
    class ClaimsAnyProperty[P](Property[P]):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

        def __hash__(self) -> int:
            return hash((self.definition, self.tag, self.dependencies, self.scope, self.parameters_key))

    source = bounded(2)  # Finite reachable part, but infinitely many possible configs.
    snapshot = Evaluation().snapshot(source)
    registry = Checkers(cache_size=0)
    install_bounds_verifier(registry)
    claimed = ClaimsAnyProperty(FiniteConfigurations.definition, FiniteConfigurations.tag)
    candidate = Certificate(snapshot.identity, claimed, source.ir.observation, ConfigBounds(((Interval(0, 2),),)))
    with pytest.raises(ContractError):
        registry.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation())
    assert registry.known(snapshot, FiniteConfigurations) is None


def test_certificate_cannot_supply_its_own_finiteness_decision() -> None:
    @dataclass(frozen=True, slots=True)
    class ClaimsFinite(ConfigBounds):
        @property
        def finite(self) -> bool:
            return True

    source = bounded(None)  # Reachable values are 0, 1, 2, ...
    snapshot = Evaluation().snapshot(source)
    registry = Checkers(cache_size=0)
    install_bounds_verifier(registry)
    proposed = ClaimsFinite(((Interval(0, None),),))
    candidate = Certificate(snapshot.identity, FINITE_REACHABLE, source.ir.observation, proposed)
    assert isinstance(registry.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)
    assert registry.known(snapshot, FINITE_REACHABLE) is None
    assert validate_bounds(snapshot, proposed, Evaluation()).verdict is Verdict.UNKNOWN
    with pytest.raises(ContractError, match="standard ConfigBounds and Interval"):
        verify_invariant(snapshot, proposed, Evaluation(), checkers=registry)

    # An unbounded interval can establish an invariant, without claiming finite reachability.
    plain = ConfigBounds(proposed.locations)
    assert isinstance(verify_invariant(snapshot, plain, Evaluation(), checkers=registry), Proven)
    assert validate_bounds(snapshot, plain, Evaluation()).verdict is Verdict.UNKNOWN


def test_certificate_cannot_override_initial_config_membership() -> None:
    from naughtynodes.algebra import FiniteSymbols

    @dataclass(frozen=True, slots=True)
    class ContainsEverything(Interval):
        def contains(self, value: int) -> bool:
            return True

    with CounterMachine.builder(input_domain=FiniteSymbols[str](("a",))) as b:
        q = b.state()
        b.set_initial(q, counter=1)
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.less(b.integer(0), b.counter),
            update=b.add(b.counter, b.integer(1)),
        )
        source = b.finish(accept=b.boolean(True))
    snapshot = Evaluation().snapshot(source)
    registry = Checkers(cache_size=0)
    install_bounds_verifier(registry)
    proposed = ConfigBounds(((ContainsEverything(0, 0),),))
    candidate = Certificate(snapshot.identity, FINITE_REACHABLE, source.ir.observation, proposed)
    assert isinstance(registry.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)
    assert registry.known(snapshot, FINITE_REACHABLE) is None
    assert validate_invariant(snapshot, proposed, Evaluation()).verdict is Verdict.UNKNOWN
    with pytest.raises(ContractError, match="standard ConfigBounds and Interval"):
        verify_invariant(snapshot, proposed, Evaluation(), checkers=registry)

    plain = ConfigBounds(((Interval(0, 0),),))
    assert isinstance(verify_invariant(snapshot, plain, Evaluation(), checkers=registry), Unknown)


def test_external_candidate_needs_independent_validation_before_evidence_and_finite_expansion() -> None:
    source = bounded(4)
    request = Evaluation()
    snapshot = request.snapshot(source)
    candidate = propose_bounds(snapshot, request)

    checkers = Checkers(cache_size=0)
    install_bounds_verifier(checkers)
    result = checkers.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, request)
    assert isinstance(result, Proven)
    result.evidence.verify(snapshot, FINITE_REACHABLE)
    with pytest.raises(ContractError):
        result.evidence.verify(snapshot, FiniteConfigurations)
    finite = unfold(source.ir, checkers=checkers, certificate=candidate)
    assert not finite.reference.cached
    model = ExistentialAcceptor(source.input_domain, finite)
    for size in range(8):
        word = ("a",) * size
        assert model.accepts(word) == source.accepts(word)
    assert finite.reference.cached
    # The explicit candidate remains verifiable with an empty analysis cache.
    again = checkers.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation())
    assert isinstance(again, Proven)


def test_invalid_unbound_or_untrusted_certificates_issue_no_evidence() -> None:
    source = bounded(4)
    snapshot = Evaluation().snapshot(source)
    proposed = Certificate(
        snapshot.identity, FINITE_REACHABLE, source.ir.observation, ConfigBounds(((Interval(0, 3),),))
    )
    checkers = Checkers()
    install_bounds_verifier(checkers)
    result = checkers.verify_certificate(BOUNDS_VERIFIER, snapshot, proposed, Evaluation())
    assert isinstance(result, Unknown) and checkers.known(snapshot, FINITE_REACHABLE) is None
    plan = unfold(source.ir, checkers=checkers, certificate=proposed)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(plan)
    assert not plan.reference.cached
    for wrong in (
        replace(proposed, subject=Evaluation().snapshot(bounded(4)).identity),
        replace(proposed, property=FiniteConfigurations),
        replace(proposed, observation=None),
    ):
        with pytest.raises(ContractError):
            checkers.verify_certificate(BOUNDS_VERIFIER, snapshot, wrong, Evaluation())
    untrusted = Checkers()
    untrusted.register_verifier(CertificateVerifier(BOUNDS_VERIFIER, FINITE_REACHABLE, STAGE, validate_bounds))
    valid = replace(proposed, payload=ConfigBounds(((Interval(0, 4),),)))
    assert isinstance(untrusted.verify_certificate(BOUNDS_VERIFIER, snapshot, valid, Evaluation()), Unknown)
    failed = Evaluation(ResourceBudget(max_operations=8))
    with pytest.raises(ResourceLimit):
        checkers.verify_certificate(BOUNDS_VERIFIER, snapshot, valid, failed)
    assert failed.usage.operations > 0 and checkers.known(snapshot, FINITE_REACHABLE) is None


def test_extension_transfer_rules_need_exact_host_grants_and_preserve_assumptions() -> None:
    from nn_demo.config import double_rule
    from tests.test_config_extension import machine

    from naughtynodes.algebra import FiniteSymbols
    from naughtynodes.machine.config_analysis import ConfigTrust, install

    domain = FiniteSymbols[str](("a",))
    honest = double_rule(domain.context)
    from naughtynodes.foundation.ir import Attributes
    from naughtynodes.machine.config import AbstractValue

    def incorrect(_args: tuple[AbstractValue, ...], _attrs: Attributes, _e: Evaluation) -> AbstractValue:
        return Interval(1, 1)

    dishonest = replace(honest, abstract=incorrect)
    source = machine(domain, dishonest)
    snapshot = Evaluation().snapshot(source)
    candidate = Certificate(
        snapshot.identity, FINITE_REACHABLE, source.ir.observation, ConfigBounds(((Interval(1, 1),),))
    )
    untrusted = Checkers()
    install(untrusted)
    install_bounds_verifier(untrusted)
    assert isinstance(untrusted.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)
    assert isinstance(untrusted.evaluate(source, FINITE_REACHABLE, Evaluation()), Unknown)
    assert untrusted.known(snapshot, FINITE_REACHABLE) is None
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(unfold(source.ir, checkers=untrusted, certificate=candidate))

    # Trust in the same Op name with a different implementation must not authorize this callback.
    different = Checkers()
    install_bounds_verifier(different, trust=ConfigTrust(abstract=(honest,)))
    assert isinstance(different.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)

    # The host can grant this exact expansion independently of its incorrect abstract rule.
    expanded = Checkers(cache_size=0)
    install_bounds_verifier(expanded, trust=ConfigTrust(normalize=(dishonest,)))
    assert isinstance(expanded.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)
    valid = replace(candidate, payload=ConfigBounds(((Interval(1, 4),),)))
    result = expanded.verify_certificate(BOUNDS_VERIFIER, snapshot, valid, Evaluation())
    assert isinstance(result, Proven)
    assert len(result.evidence.assumptions) == 1
    assert result.evidence.assumptions[0].namespace == "naughtynodes.config-trust.normalize"
    model = ExistentialAcceptor(domain, unfold(source.ir, checkers=expanded, certificate=valid))
    assert model.accepts(("a", "a"))

    from naughtynodes.foundation import DefinitionKey
    from naughtynodes.machine import MachineIR
    from naughtynodes.properties import Derivation, Premise

    retained = Checkers()
    install_bounds_verifier(retained, trust=ConfigTrust(normalize=(dishonest,)))
    retained.verify_certificate(BOUNDS_VERIFIER, snapshot, valid, Evaluation())
    definition = DefinitionKey("tests", "identical-config-copy")
    retained.register_derivation(
        Derivation(
            definition,
            FINITE_REACHABLE,
            STAGE,
            (Premise(STAGE, (FINITE_REACHABLE,)),),
            lambda before, after, _e: before[0].body == after.body,
        ),
        trusted=True,
    )
    copied = MachineIR.from_relation(snapshot.body.relation)
    derived = retained.derive(definition, (source,), copied, Evaluation())
    assert isinstance(derived, Proven)
    assert set(result.evidence.assumptions) < set(derived.evidence.assumptions)

    # The original false-Proven case has infinitely many reachable values: 1, 2, 4, ...
    from typing import cast

    from naughtynodes.foundation import OpSchema
    from naughtynodes.models import RegisterMachine

    with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(dishonest,)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        value = b.expression(cast(OpSchema[int], dishonest.schema), b.field("x"))
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": value})
        infinite = b.finish(accept=b.boolean(True))
    infinite_snapshot = Evaluation().snapshot(infinite)
    bad = replace(candidate, subject=infinite_snapshot.identity)
    assert isinstance(untrusted.verify_certificate(BOUNDS_VERIFIER, infinite_snapshot, bad, Evaluation()), Unknown)
    assert isinstance(untrusted.evaluate(infinite, FINITE_REACHABLE, Evaluation()), Unknown)
    assert isinstance(expanded.verify_certificate(BOUNDS_VERIFIER, infinite_snapshot, bad, Evaluation()), Unknown)


@pytest.mark.parametrize("output", (False, True))
def test_encoded_evidence_uses_the_actual_normalized_program(output: bool) -> None:
    from typing import cast

    from naughtynodes.algebra import FiniteSymbols
    from naughtynodes.encoded.lowering.from_register_output import lower as lower_output
    from naughtynodes.encoded.lowering.from_registers import lower
    from naughtynodes.foundation import DefinitionKey, OpSchema, Value
    from naughtynodes.foundation.ir import Attributes, RegionRewriter
    from naughtynodes.machine.config import ADD, INTEGER, AbstractValue, ConfigRule, expression_schemas
    from naughtynodes.machine.config_analysis import ConfigTrust, install
    from naughtynodes.models import RegisterMachine, RegisterTransducer

    domain = FiniteSymbols[str](("a",))
    schemas = expression_schemas(domain.context)
    add, literal = schemas[ADD], schemas[INTEGER]
    schema = OpSchema(DefinitionKey("tests", "identity"), (add.result,), add.result, stage=STAGE)

    def evaluate(args: tuple[object, ...], _attrs: Attributes, _e: Evaluation) -> int:
        return cast(int, args[0])

    def abstract(args: tuple[AbstractValue, ...], _attrs: Attributes, _e: Evaluation) -> AbstractValue:
        return args[0]

    def incorrect_normalization(
        rw: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, _e: Evaluation
    ) -> Value[object]:
        return rw.op(add, args[0], rw.op(literal, attributes=(("value", 1),)))

    rule = ConfigRule(schema, evaluate, abstract, incorrect_normalization)
    builder = RegisterTransducer.builder if output else RegisterMachine.builder
    with builder(input_domain=domain, fields=("x",), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        update = b.expression(cast(OpSchema[int], schema), b.field("x"))
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": update})
        source = b.finish(accept=b.boolean(True))
    registry = Checkers()
    install(registry, trust=ConfigTrust(abstract=(rule,)))
    before = registry.evaluate(source, FINITE_REACHABLE, Evaluation())
    assert isinstance(before, Proven) and before.evidence.assumptions
    # The native encoder must not transfer that proof across the unapproved expansion.
    from naughtynodes.standard import install_checkers

    install_checkers(registry)
    encoded = lower_output(source.ir) if output else lower(source.ir)
    assert isinstance(registry.evaluate(encoded, FINITE_REACHABLE, Evaluation()), Unknown)
