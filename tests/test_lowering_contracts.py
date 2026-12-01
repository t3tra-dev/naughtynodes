"""Registered transformations bind the executed contract, subject, and polymorphic representation."""

from dataclasses import replace

import pytest
from tests.test_planning_search import END, ENTER, FINISH, MID, Body, End, Middle, finish, middle

from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import IRHandle, Obligation, Ref
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers


def test_registered_prerequisite_cannot_be_replaced_by_an_unconditional_call(
    acceptor: ExistentialAcceptor[str],
) -> None:
    condition = DefinitionKey("tests.contracts", "required")
    contract = replace(
        from_machine.CONTRACT,
        definition=DefinitionKey("tests.contracts", "conditional"),
        semantic_mapping=replace(from_machine.CONTRACT.semantic_mapping, requires=frozenset({condition})),
    )
    created: list[EncodedIR] = []

    def incorrect(source: MachineIR) -> EncodedIR:
        target = from_machine.lower(source)
        created.append(target)
        return target

    planner = Planner()
    planner.register(contract, incorrect)
    request = Evaluation()
    with pytest.raises(ContractError, match="same contract and input"):
        planner.satisfy(acceptor.ir, EncodedIR, (), Checkers(), request)
    assert created and not created[0].reference.cached
    assert not any(d.code == "verified-lowering" for d in request.diagnostics)

    events: list[str] = []
    permitted = False

    def correct(source: MachineIR) -> EncodedIR:
        original = from_machine.lower(source)
        call = original.reference.plan
        assert call is not None and call.execute is not None
        run = call.execute

        def verify(evaluation: Evaluation) -> None:
            assert evaluation.snapshot(source) is Evaluation().snapshot(acceptor.ir)
            events.append("verify")
            if not permitted:
                raise PreconditionError("The source condition is not established.")

        def execute(evaluation: Evaluation):
            events.append("execute")
            return run(evaluation)

        return replace(
            original,
            reference=Ref.deferred(
                replace(call, contract=contract, obligations=(Obligation(condition, verify),), execute=execute)
            ),
        )

    planner = Planner()
    planner.register(contract, correct)
    target = planner.lower(acceptor.ir, EncodedIR)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(target)
    assert events == ["verify"] and not target.reference.cached
    permitted = True
    Evaluation().snapshot(target)
    assert events == ["verify", "verify", "execute"]

    # Completed results cannot assert a conditional route without its verified Call.
    completed = EncodedIR.from_body(Evaluation().snapshot(target).body)

    def already_completed(_source: MachineIR) -> EncodedIR:
        return completed

    planner = Planner()
    planner.register(contract, already_completed)
    with pytest.raises(ContractError, match="bound executable obligations"):
        planner.lower(acceptor.ir, EncodedIR)


def test_lowering_call_cannot_bind_a_different_input(acceptor: ExistentialAcceptor[str]) -> None:
    other = MachineIR.from_relation(Evaluation().snapshot(acceptor.ir).body.relation)
    target = from_machine.lower(other)

    def different_input(_source: MachineIR) -> EncodedIR:
        return target

    planner = Planner()
    planner.register(from_machine.CONTRACT, different_input)
    with pytest.raises(ContractError, match="same contract and input"):
        planner.lower(acceptor.ir, EncodedIR)
    assert not target.reference.cached


class SpecializedMachine(MachineIR):
    pass


class SpecializedMiddle(Middle):
    pass


class SpecializedEnd(End):
    pass


def test_subtypes_use_base_routes_and_declared_results_can_be_specialized(acceptor: ExistentialAcceptor[str]) -> None:
    source = SpecializedMachine(acceptor.ir.reference, acceptor.ir.schema)
    assert Evaluation().snapshot(Compiler().lower(source, to=EncodedIR)).body.schema == source.schema
    planner = Planner()

    def enter(source: MachineIR) -> Middle:
        result = middle(source)
        return SpecializedMiddle(result.reference, result.ready)

    def leave(source: SpecializedMiddle) -> SpecializedEnd:
        result = finish(source)
        return SpecializedEnd(result.reference)

    planner.register(ENTER, enter)
    planner.register(FINISH, leave)
    request = Evaluation()
    target = planner.satisfy(source, End, (), Checkers(), request)
    assert isinstance(target, SpecializedEnd) and target.stage == END
    assert Evaluation().snapshot(target).body.observation == source.observation


def test_related_representation_classes_do_not_make_different_stages_a_cycle(
    acceptor: ExistentialAcceptor[str],
) -> None:
    class Later(Middle):
        pass

    def promote(source: Middle) -> Later:
        result = finish(source)
        return Later(result.reference, source.ready)

    source = middle(acceptor.ir)
    planner = Planner()
    planner.register(FINISH, promote)
    assert planner.satisfy(source, Later, (), Checkers(), Evaluation()).stage == END
    backwards = replace(FINISH, definition=DefinitionKey("tests", "backwards"), inputs=(END,), output=MID)

    def reverse(_source: Later) -> Middle:
        return source

    with pytest.raises(ContractError, match="cycle"):
        planner.register(backwards, reverse)


def test_adapters_can_produce_common_subtypes_created_during_search(acceptor: ExistentialAcceptor[str]) -> None:
    class Other(IRHandle[Body]):
        pass

    def enter(source: MachineIR) -> Middle:
        # This subtype does not exist when registration or graph pruning runs.
        class Both(Middle, Other):
            pass

        result = middle(source)
        return Both(result.reference, result.ready)

    def leave(source: Other) -> End:
        assert isinstance(source, Middle)
        return finish(source)

    planner = Planner()
    planner.register(ENTER, enter)
    planner.register(FINISH, leave)
    assert isinstance(planner.lower(acceptor.ir, Other), Other)
    request = Evaluation()
    target = planner.satisfy(acceptor.ir, End, (), Checkers(), request, stage=END)
    assert request.snapshot(target).stage == END
    assert len([d for d in request.diagnostics if d.code == "selected-lowering"]) == 2
    # A compatible class cannot satisfy an incompatible target stage.
    with pytest.raises(PreconditionError):
        planner.satisfy(acceptor.ir, End, (), Checkers(), Evaluation(), stage=MID)
    # Unrelated declared bases cannot prove that a stage cycle is impossible.
    backwards = replace(FINISH, definition=DefinitionKey("tests", "potential-cycle"), inputs=(END,), output=MID)

    def reverse(_source: Other) -> Middle:
        return middle(acceptor.ir)

    with pytest.raises(ContractError, match="cycle"):
        planner.register(backwards, reverse)
