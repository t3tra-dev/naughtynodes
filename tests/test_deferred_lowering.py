"""Public lowering plans condition repairs and verifies each actual boundary before publication."""

from dataclasses import replace
from itertools import product

import pytest
from tests.test_alternation import both_letters
from tests.test_planning_search import ENTER, FINISH, MID, PREPARE, READY, Body, End, Middle, finish, middle, prepare

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.encoded.operations import accepts
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import Obligation, Ref, explain
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import DFA, ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    FiniteConfigurations,
    Property,
    Proven,
    Verdict,
    require,
)
from naughtynodes.semantics.acceptance import LANGUAGE


def test_standard_lowering_expands_alternation_without_eager_materialization() -> None:
    source = both_letters()
    assert isinstance(source.input_domain, FiniteSymbols)
    planning = Evaluation(ResourceBudget(max_states=0, max_transitions=0))
    target = Compiler().lower(source, to=EncodedIR, evaluation=planning)
    assert not target.reference.cached and planning.usage.operations > 0
    assert planning.usage.states == planning.usage.transitions == 0
    assert not any(d.code.startswith("verified-") for d in planning.diagnostics)
    assert any(step.definition is not None and step.definition.name == "expand-obligations" for step in explain(target))
    limited = Evaluation(ResourceBudget(max_states=0))
    with pytest.raises(ResourceLimit):
        limited.snapshot(target)
    assert not target.reference.cached
    request = Evaluation()
    request.snapshot(target)
    assert any(d.code == "verified-preparation" and "expand-obligations" in d.message for d in request.diagnostics)
    for size in range(4):
        for word in product(source.input_domain.symbols, repeat=size):
            encoded = tuple(source.input_domain.index(v) for v in word)
            assert accepts(target, encoded) == source.accepts(word)


@pytest.mark.parametrize("failure", ("prerequisite", "property", "capability", "budget", None))
def test_deferred_registration_conditions_gate_each_transformation(
    acceptor: ExistentialAcceptor[str], failure: str | None
) -> None:
    events: list[str] = []
    required = Property(DefinitionKey("tests.lower", "required"), bool)
    established = Property(DefinitionKey("tests.lower", "established"), bool)
    checks = Checkers(cache_size=0)

    def before(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert isinstance(snapshot.body, Body) and not snapshot.body.ready
        events.append("precondition")
        evaluation.consume(operations=5, bytes=32)
        return Assessment(Verdict.REFUTED if failure == "prerequisite" else Verdict.PROVEN)

    def after(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert isinstance(snapshot.body, Body) and snapshot.body.ready == (failure != "capability")
        events.append("postcondition")
        evaluation.consume(operations=7, bytes=100_000 if failure == "budget" else 32)
        return Assessment(Verdict.REFUTED if failure == "property" else Verdict.PROVEN)

    checks.register(Checker(required.definition, required, MID, before), trusted=True)
    checks.register(Checker(established.definition, established, MID, after), trusted=True)

    def repair(source: Middle) -> Middle:
        planned = prepare(source)
        call = planned.reference.plan
        assert call is not None and call.execute is not None
        run = call.execute

        def execute(evaluation: Evaluation) -> Snapshot[Body]:
            events.append("prepare")
            return evaluation.snapshot(source) if failure == "capability" else run(evaluation)

        return replace(planned, reference=Ref.deferred(replace(call, execute=execute)))

    def lower(source: Middle) -> End:
        planned = finish(source)
        call = planned.reference.plan
        assert call is not None and call.execute is not None
        run = call.execute

        def execute(evaluation: Evaluation) -> Snapshot[Body]:
            events.append("lower")
            return run(evaluation)

        return replace(planned, reference=Ref.deferred(replace(call, execute=execute)))

    planner = Planner()
    planner.register(ENTER, middle)
    planner.register_preparation(PREPARE, repair, requires=(required,), establishes=(established,), provides=(READY,))
    planner.register(FINISH, lower, supports=lambda s: s.ready)
    target = Compiler(planner=planner, checkers=checks).lower(acceptor, to=End)
    assert events == [] and not target.reference.cached
    request = Evaluation(ResourceBudget(max_bytes=10_000))
    if failure is None:
        assert request.snapshot(target).body.ready
        assert events == ["precondition", "prepare", "postcondition", "lower"]
    else:
        error = (
            ResourceLimit
            if failure == "budget"
            else MissingImplementation
            if failure == "capability"
            else PreconditionError
        )
        with pytest.raises(error):
            request.snapshot(target)
        assert events == (
            ["precondition"] if failure == "prerequisite" else ["precondition", "prepare", "postcondition"]
        )
        assert not target.reference.cached and request.usage.operations >= 5 and request.usage.bytes > 0
        assert not any(d.code == "verified-preparation" for d in request.diagnostics)


def test_lowering_uses_the_callers_checker_registry(acceptor: ExistentialAcceptor[str]) -> None:
    claim = Property(DefinitionKey("tests.lower", "not-installed"), bool)
    checks = Checkers()
    planner = Planner()
    planner.register(ENTER, middle)
    planner.register_preparation(PREPARE, prepare, requires=(claim,), provides=(READY,))
    planner.register(FINISH, finish, supports=lambda s: s.ready)
    target = Compiler(planner=planner, checkers=checks).lower(acceptor, to=End)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(target)
    assert not checks.can_evaluate(MID, claim) and not target.reference.cached


def test_retained_input_evidence_precedes_registration_preconditions(acceptor: ExistentialAcceptor[str]) -> None:
    source = middle(acceptor.ir)
    claim = Property(DefinitionKey("tests.lower", "retained"), bool)
    issuer = Checkers()
    issuer.register(Checker(claim.definition, claim, MID, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True)
    proof = issuer.evaluate(source, claim, Evaluation())
    assert isinstance(proof, Proven)
    checks = Checkers(cache_size=0)

    def repair(source: Middle) -> Middle:
        planned = prepare(source)
        call = planned.reference.plan
        assert call is not None

        def adopt(evaluation: Evaluation) -> None:
            checks.adopt(source, proof.evidence, evaluation)

        retained = replace(call, prerequisites=(adopt,))
        return replace(planned, reference=Ref.deferred(retained))

    planner = Planner()
    planner.register_preparation(PREPARE, repair, requires=(claim,), provides=(READY,))
    planner.register(FINISH, finish, supports=lambda s: s.ready)
    target = planner.lower(source, End, checkers=checks)
    assert not target.reference.cached and not checks.can_evaluate(MID, claim)
    assert Evaluation().snapshot(target).body.ready


@pytest.mark.parametrize("failure", ("condition", "implementation", "contract", "resource"))
@pytest.mark.parametrize("priority", (0, 100))
@pytest.mark.parametrize("reverse", (False, True))
def test_deferred_lowering_retries_only_recoverable_candidates(
    acceptor: ExistentialAcceptor[str], failure: str, priority: int, reverse: bool
) -> None:
    checks = Checkers(cache_size=0)
    claim = Property(DefinitionKey("tests.lower", "unproven"), bool)
    contract = replace(
        from_machine.CONTRACT,
        definition=DefinitionKey("tests.lower", "preferred"),
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({claim.definition})),
    )
    visited: list[str] = []

    def preferred(source: MachineIR) -> EncodedIR:
        planned = from_machine.lower(source)
        call = planned.reference.plan
        assert call is not None

        def obligation(request: Evaluation) -> None:
            request.consume(operations=17, bytes=48)
            visited.append(failure)
            if failure == "condition":
                require(source, claim, checks, request)
            if failure == "implementation":
                raise MissingImplementation("No implementation for this representation.")
            if failure == "contract":
                raise ContractError("Invalid implementation result.")
            if failure == "resource":
                request.consume(states=101)

        def validate(snapshot: Snapshot[object]) -> None:
            pytest.fail("An excluded candidate's result validator must not run on the selected alternative.")

        return replace(
            planned,
            reference=Ref.deferred(
                replace(
                    call,
                    contract=contract,
                    obligations=(Obligation(claim.definition, obligation),),
                    validate=validate,
                )
            ),
        )

    planner = Planner()
    if not reverse:
        planner.register(contract, preferred, priority=priority)
    planner.register(from_machine.CONTRACT, from_machine.lower)
    if reverse:
        planner.register(contract, preferred, priority=priority)
    planning = Evaluation(ResourceBudget(max_states=0))
    planned = Compiler(planner=planner, checkers=checks).lower(acceptor, to=EncodedIR, evaluation=planning)
    assert visited == [] and not planned.reference.cached
    request = Evaluation(ResourceBudget(max_states=100))
    if failure in ("contract", "resource"):
        with pytest.raises(ContractError if failure == "contract" else ResourceLimit):
            request.snapshot(planned)
        assert not planned.reference.cached
    else:
        request.snapshot(planned)
        assert accepts(planned, (0, 1)) == acceptor.accepts(("0", "1"))
        assert any(d.code == "excluded-lowering" for d in request.diagnostics)
    assert visited == [failure] and request.usage.operations >= 17 and request.usage.bytes >= 48


def test_equally_ranked_applicable_lowerings_are_ambiguous_only_at_evaluation(
    acceptor: ExistentialAcceptor[str],
) -> None:
    planner = Planner()
    alternative = replace(from_machine.CONTRACT, definition=DefinitionKey("tests.lower", "also-applicable"))

    def lower(source: MachineIR) -> EncodedIR:
        result = from_machine.lower(source)
        call = result.reference.plan
        assert call is not None
        return replace(result, reference=Ref.deferred(replace(call, contract=alternative)))

    planner.register(from_machine.CONTRACT, from_machine.lower)
    planner.register(alternative, lower)
    planning = Evaluation(ResourceBudget(max_states=0))
    result = planner.lower(acceptor.ir, EncodedIR, evaluation=planning)
    assert planning.usage.states == 0 and not result.reference.cached
    assert len(explain(result)[-1].candidates) == 2
    with pytest.raises(ContractError, match="Multiple verified"):
        Evaluation().snapshot(result)
    assert not result.reference.cached


@pytest.mark.parametrize("use_compiler", (False, True))
def test_lowering_retains_exact_view_proof_across_requests(
    acceptor: ExistentialAcceptor[str], use_compiler: bool
) -> None:
    from naughtynodes.properties import Deterministic, EpsilonFree, check

    deterministic, finite = check(acceptor, Deterministic), check(acceptor, FiniteConfigurations)
    assert isinstance(deterministic, Proven) and isinstance(finite, Proven)
    epsilon = check(acceptor, EpsilonFree)
    assert isinstance(epsilon, Proven)
    view = DFA[str].view(acceptor, proofs=(deterministic.evidence, finite.evidence, epsilon.evidence))
    checks = Checkers(cache_size=0)
    contract = replace(
        from_machine.CONTRACT,
        definition=DefinitionKey("tests.lower", "finite-view"),
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({FiniteConfigurations.definition})),
    )

    def lower(source: MachineIR) -> EncodedIR:
        planned = from_machine.lower(source)
        call = planned.reference.plan
        assert call is not None
        return replace(
            planned,
            reference=Ref.deferred(
                replace(
                    call,
                    contract=contract,
                    obligations=(
                        Obligation(
                            FiniteConfigurations.definition, lambda e: require(source, FiniteConfigurations, checks, e)
                        ),
                    ),
                )
            ),
        )

    planner = Planner()
    planner.register(contract, lower)
    target = (
        Compiler(planner=planner, checkers=checks).lower(view, to=EncodedIR)
        if use_compiler
        else planner.lower(view, EncodedIR, checkers=checks)
    )
    assert not target.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(target)
    request = Evaluation()
    after = request.snapshot(target)
    assert checks.known(request.snapshot(view), FiniteConfigurations, request) is not None
    assert checks.known(after, FiniteConfigurations, request) is None
    assert checks.known(request.snapshot(view), FiniteConfigurations, Evaluation()) is None
    assert Evaluation().snapshot(target) is after
    # The retained view is the source of this fact, not a global checker cache.
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(planner.lower(acceptor, EncodedIR, checkers=checks))
