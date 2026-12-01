"""Enumeration is an explicit complete-config interface, not a method-name test."""

from dataclasses import dataclass

import pytest
from tests.test_stack_machine import brackets

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.machine.repr import SUCCESSORS, MachineBody, MachineIR
from naughtynodes.machine.stack import StackRelation
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.semantics.stack import StackConfig
from naughtynodes.transition import MachineSchema, Transition, TransitionSource


@dataclass(frozen=True, slots=True)
class LabeledStep:
    schema: MachineSchema

    def successors(self, config: object, label: int, evaluation: Evaluation) -> tuple[object, ...]:
        raise AssertionError("A method name does not declare the enumeration contract.")


@dataclass(frozen=True, slots=True)
class Arc:
    source: int
    input: int
    target: int


@dataclass(frozen=True, slots=True)
class StackHandles:
    relation: StackRelation
    configs: tuple[StackConfig, ...]

    @property
    def schema(self) -> MachineSchema:
        return self.relation.schema

    def successors(self, state: int, evaluation: Evaluation) -> tuple[Transition, ...]:
        if state >= len(self.configs):
            raise ContractError("Unknown complete-config handle.")
        size = self.schema.input.context.domain_size(self.schema.input)
        assert size is not None
        result: list[Transition] = []
        for label in range(size):
            for config in self.relation.step(self.configs[state], label, evaluation):
                evaluation.consume(operations=len(self.configs), bytes=32)
                result.append(Arc(state, label, self.configs.index(config)))
        return tuple(result)


def test_method_name_cannot_advertise_an_incompatible_successor_contract() -> None:
    domain = FiniteSymbols[str](("a",))
    source = ExistentialAcceptor(domain, MachineIR.from_relation(LabeledStep(acceptor_schema(domain.type))))
    with pytest.raises(MissingImplementation):
        tuple(source.transitions(0))
    stack = brackets(bounded=True)
    assert stack.accepts(("(", ")"))
    with pytest.raises(MissingImplementation):
        tuple(stack.transitions(0))


def test_explicit_adapter_binds_handles_to_complete_stack_configs() -> None:
    machine = brackets(bounded=True)
    snapshot = Evaluation().snapshot(machine)
    relation = snapshot.body.relation
    assert isinstance(relation, StackRelation)
    # Numbering is deliberately different from control locations.
    view = StackHandles(relation, (StackConfig(1, Word(relation.alphabet, (0,))), relation.initial))

    def resolve(candidate: Snapshot[object]) -> TransitionSource | None:
        return view if candidate is snapshot else None

    sources = SUCCESSORS.combine(Capability(DefinitionKey("tests", "stack-handles"), resolve))
    assert tuple(machine.transitions(0, capability=sources)) == (Arc(0, 1, 1),)
    assert tuple(machine.transitions(1, capability=sources)) == (Arc(1, 0, 0),)
    with pytest.raises(ContractError, match="handle"):
        tuple(machine.transitions(2, capability=sources))


def test_enumerator_binding_is_checked_before_calling_it() -> None:
    machine = brackets(bounded=True)
    wrong = LabeledStep(acceptor_schema(machine.input_domain.type))

    @dataclass(frozen=True, slots=True)
    class WrongBinding:
        schema: MachineSchema

        def successors(self, state: int, evaluation: Evaluation) -> tuple[Transition, ...]:
            raise AssertionError("A wrong binding must not execute.")

    provider = WrongBinding(wrong.schema)
    capability = Capability[object, TransitionSource](DefinitionKey("tests", "wrong-enumerator"), lambda _: provider)
    with pytest.raises(ContractError, match="configuration or observation"):
        tuple(machine.transitions(0, capability=capability))


def test_native_enumeration_still_uses_explicit_capability(acceptor: ExistentialAcceptor[str]) -> None:
    snapshot: Snapshot[MachineBody] = Evaluation().snapshot(acceptor)
    assert SUCCESSORS.resolve(snapshot) is not None
    assert tuple(acceptor.transitions(0))
    with pytest.raises(ContractError, match="handle"):
        tuple(acceptor.transitions(True))
