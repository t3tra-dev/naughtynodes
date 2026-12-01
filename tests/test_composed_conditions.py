"""Conditional compositions retain the Calls that verify each exact intermediate subject."""

from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import (
    Call,
    IRHandle,
    Obligation,
    OptimizationContract,
    Ref,
    ResourceBudget,
    explain,
)
from naughtynodes.foundation.ir import Stage, Transaction
from naughtynodes.foundation.semantics import Observation, SemanticBinding, SemanticMapping, compose_bindings
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema


@dataclass(frozen=True)
class Body:
    observation: Observation
    value: int


STAGE = Stage(DefinitionKey("tests.conditions", "stage"), Body)
CONDITION = DefinitionKey("tests.conditions", "ready")
PRESERVE = SemanticMapping.preserve(LANGUAGE)
CONDITIONAL = replace(PRESERVE, requires=frozenset({CONDITION}))


def source() -> IRHandle[Body]:
    domain = FiniteSymbols(("a",))
    observation = acceptor_schema(domain.type).observation
    assert observation is not None
    snapshot = Transaction[Body](domain.context, STAGE, lambda _: None).commit(Body(observation, 0))
    return IRHandle(Ref.ready(domain.context, STAGE, snapshot, lambda _: None))


def step(
    before: IRHandle[Body],
    name: str,
    events: list[str],
    verify: Callable[[Snapshot[Body], Evaluation], None] | None = None,
) -> IRHandle[Body]:
    def execute(e: Evaluation) -> Snapshot[Body]:
        previous = e.snapshot(before)
        events.append(name)
        return Transaction[Body](before.context, STAGE, lambda _: None).commit(
            replace(previous.body, value=previous.body.value + 1), evaluation=e
        )

    def check(e: Evaluation) -> None:
        assert verify is not None
        verify(e.snapshot(before), e)

    contract = OptimizationContract(
        DefinitionKey("tests.conditions", name),
        (STAGE,),
        STAGE,
        semantic_mapping=PRESERVE if verify is None else CONDITIONAL,
    )
    return IRHandle(
        Ref.deferred(
            Call(
                before.context,
                contract,
                (before.reference,),
                execute,
                lambda _: None,
                obligations=() if verify is None else (Obligation(CONDITION, check),),
            )
        )
    )


def composition(
    before: IRHandle[Body], steps: tuple[IRHandle[Body], ...], *, mapping: SemanticMapping = PRESERVE
) -> Call[Snapshot[Body]]:
    assert before.observation is not None and steps[-1].observation is not None
    parts: list[SemanticBinding] = []
    for item in steps:
        assert item.reference.plan is not None and item.reference.plan.semantics is not None
        parts.append(item.reference.plan.semantics)
    binding = compose_bindings(mapping, before.observation, steps[-1].observation, tuple(parts), Evaluation())
    contract = OptimizationContract(
        DefinitionKey("tests.conditions", "composition"), (STAGE,), STAGE, semantic_mapping=mapping
    )
    return Call(
        before.context,
        contract,
        (before.reference,),
        None,
        lambda _: None,
        binding=binding,
        semantic_steps=tuple(s.reference for s in steps),
        obligations=tuple(Obligation(key, lambda _: None) for key in mapping.requires),
    )


def test_atomic_conditions_cannot_be_hidden_or_bound_to_unrelated_steps() -> None:
    start = source()
    events: list[str] = []
    first = step(start, "first", events)
    second = step(first, "second", events, lambda _s, _e: None)
    call = composition(start, (first, second))
    assert call.semantics is not None and call.semantics.conditional and not call.semantics.mapping.requires
    for obligations in ((), (Obligation(CONDITION, lambda _: None),)):
        with pytest.raises(ContractError, match="original semantic steps"):
            replace(call, semantic_steps=(), execute=second.inspect_snapshot, obligations=obligations)
    with pytest.raises(ContractError, match="another executor"):
        replace(call, execute=start.inspect_snapshot)
    with pytest.raises(ContractError, match="one original Call"):
        replace(call, semantic_steps=(first.reference,))
    with pytest.raises(ContractError, match="exact input"):
        replace(call, semantic_steps=(second.reference, first.reference))
    unrelated = step(start, "unrelated", events)
    with pytest.raises(ContractError, match="exact input"):
        replace(call, semantic_steps=(unrelated.reference, second.reference))
    assert not events and not first.reference.cached and not second.reference.cached


def test_conditions_use_each_intermediate_snapshot_and_gate_its_body() -> None:
    start = source()
    events: list[str] = []
    permitted = False

    def initial(snapshot: Snapshot[Body], e: Evaluation) -> None:
        e.consume(operations=1)
        assert snapshot.body.value == 0
        events.append("check0")

    def intermediate(snapshot: Snapshot[Body], e: Evaluation) -> None:
        e.consume(operations=1)
        assert snapshot.body.value == 1  # Checking the composite's input would be incorrect.
        events.append("check1")
        if not permitted:
            raise PreconditionError("Intermediate condition is not established.")

    first = step(start, "first", events, initial)
    second = step(first, "second", events, intermediate)
    call = composition(start, (first, second))
    combined = Ref.deferred(call)
    with pytest.raises(PreconditionError, match="Intermediate"):
        Evaluation().resolve(combined)
    assert events == ["check0", "first", "check1"]
    assert first.reference.cached and not second.reference.cached and not combined.cached
    permitted = True
    request = Evaluation()
    result = request.resolve(combined)
    assert result is request.snapshot(second) and result.body.value == 2
    assert events == ["check0", "first", "check1", "check1", "second"]
    # Reusing a completed immutable transformation also reuses its established prerequisites.
    assert Evaluation().resolve(combined) is result
    assert events[-2:] == ["check1", "second"]
    plan = explain(combined)
    assert plan[-1].preparations == (plan[-2].index,)
    assert [p.prerequisites for p in plan if p.prerequisites] == [(CONDITION,), (CONDITION,)]


def test_nested_composition_retains_its_own_condition_and_outer_obligations_run_first() -> None:
    start = source()
    events: list[str] = []
    first = step(start, "first", events)
    second = step(first, "second", events)

    def blocked(e: Evaluation) -> None:
        assert e.snapshot(start).body.value == 0
        events.append("inner-condition")
        raise PreconditionError("Nested composition condition failed.")

    inner = IRHandle(
        Ref.deferred(
            replace(
                composition(start, (first, second), mapping=CONDITIONAL), obligations=(Obligation(CONDITION, blocked),)
            )
        )
    )
    last = step(inner, "last", events)
    outer = composition(start, (inner, last))
    assert outer.binding is not None and outer.binding.parts[0].mapping.requires == {CONDITION}
    assert outer.binding.conditional  # Flattening parts must not discard the nested composite's condition.
    with pytest.raises(ContractError, match="original semantic steps"):
        replace(outer, semantic_steps=(), execute=last.inspect_snapshot)
    with pytest.raises(PreconditionError, match="Nested"):
        Evaluation().resolve(Ref.deferred(outer))
    assert events == ["inner-condition"]
    assert not first.reference.cached and not second.reference.cached and not last.reference.cached


def test_nested_semantic_steps_use_the_iterative_resource_bounded_evaluator() -> None:
    start = source()
    events: list[str] = []
    end = step(start, "only-body", events, lambda _s, e: e.consume(operations=1))
    original = end
    for _ in range(1100):
        end = IRHandle(Ref.deferred(composition(start, (end,))))
    assert end.reference.plan is not None and end.reference.plan.binding is not None
    assert end.reference.plan.binding.executable and end.reference.plan.binding.streamable
    request = Evaluation()
    with request.allowance(ResourceBudget(max_bytes=2048)), pytest.raises(ResourceLimit):
        request.snapshot(end)
    assert request.usage.bytes > 0 and not events and not end.reference.cached
    assert request.snapshot(end) is request.snapshot(original)
    assert events == ["only-body"]
