"""Shared atoms keep observation, representation and speculative work independent."""

from collections.abc import Hashable
from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import ScalarDomain
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, ResourceBudget, Snapshot, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Call, IRHandle, LoweringContract, Ref
from naughtynodes.foundation.ir import Attributes, Transaction
from naughtynodes.foundation.semantics import Observation, SemanticMapping
from naughtynodes.machine.config import ConfigField, ConfigRule
from naughtynodes.machine.config_opt import simplify
from naughtynodes.machine.configuration import ConfigProgram
from naughtynodes.machine.operations import acceptance_kernels
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.models import ExistentialAcceptor, RegisterMachine, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers, FiniteControl, Proven, check
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.standard import acceptance, install_checkers


def unavailable() -> Kernels[MachineBody, tuple[int, ...], bool]:
    result = Kernels[MachineBody, tuple[int, ...], bool](
        DefinitionKey("atoms", "unavailable"), STAGE, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    result.register(Kernel(DefinitionKey("atoms", "no-kernel"), lambda _: False, lambda _s, _a, _e: False))
    return result


@pytest.mark.parametrize("alternative", (False, True))
def test_shared_input_residency_is_outside_speculative_preparation(alternative: bool) -> None:
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols(("a",))) as b:
        states = tuple(b.state() for _ in range(61))
        b.set_initial(states[0])
        b.set_final(states[0])
        source = b.finish()
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, Planner(), inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(
        DefinitionKey("atoms", "available"),
        MachineIR,
        acceptance_kernels(),
        priority=10,
        preparation_budget=lambda available: ResourceBudget(max_states=(available.max_states or 0) // 2),
    )
    if alternative:
        runtime.register(DefinitionKey("atoms", "inapplicable"), MachineIR, unavailable())
    request = Evaluation(ResourceBudget(max_states=100))
    assert runtime.plan(source.ir).run((), request)
    assert request.usage.states == 61
    assert not any(d.code == "preparation-cutoff" for d in request.diagnostics)


@dataclass(frozen=True, slots=True)
class PreparedBody:
    observation: Observation


PREPARED = Stage(DefinitionKey("atoms", "prepared"), PreparedBody)


class PreparedIR(IRHandle[PreparedBody]):
    pass


def test_cutoff_candidate_is_retried_when_alternatives_are_inapplicable(acceptor: ExistentialAcceptor[str]) -> None:
    contract = LoweringContract(
        DefinitionKey("atoms", "prepare"), (STAGE,), PREPARED, SemanticMapping.preserve(LANGUAGE)
    )
    attempts: list[ResourceBudget] = []

    def lower(source: MachineIR) -> PreparedIR:
        assert source.observation is not None
        observation = source.observation

        def execute(request: Evaluation) -> Snapshot[PreparedBody]:
            attempts.append(request.remaining)
            request.consume(operations=17)
            request.consume(states=60)
            return Transaction[PreparedBody](source.context, PREPARED, lambda _: None).commit(PreparedBody(observation))

        return PreparedIR(
            Ref.deferred(
                Call(source.context, contract, (source.reference,), execute, lambda _: None, observation=observation)
            )
        )

    planner = Planner()
    planner.register(contract, lower)
    kernels = Kernels[PreparedBody, tuple[int, ...], bool](
        DefinitionKey("atoms", "query"), PREPARED, result=BOOLEAN_RESULT, inputs=INDEX_WORD_INPUT
    )
    kernels.register(Kernel(DefinitionKey("atoms", "prepared-kernel"), lambda _: True, lambda _s, _a, _e: True))
    runtime = Execution[tuple[int, ...], bool](
        LANGUAGE, planner, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    runtime.register(
        DefinitionKey("atoms", "preferred"),
        PreparedIR,
        kernels,
        priority=10,
        preparation_budget=lambda _: ResourceBudget(max_states=40),
    )
    runtime.register(DefinitionKey("atoms", "unavailable"), MachineIR, unavailable())
    request = Evaluation(ResourceBudget(max_states=100))
    assert runtime.plan(acceptor.ir).run((), request)
    assert len(attempts) == 2 and attempts[0].max_states == 40
    assert request.usage.operations >= 34
    source_relation = Evaluation().snapshot(acceptor).body.relation
    assert isinstance(source_relation, FiniteRelation)
    assert source_relation.storage.cardinality is not None
    assert request.usage.states == 60 + source_relation.storage.cardinality
    assert any(d.code == "preparation-cutoff" for d in request.diagnostics)


def verify_symbol_rule[S: Hashable](domain: ScalarDomain[S], symbol: S) -> None:
    descriptor = ConfigField("last", domain.type)
    schema = OpSchema(DefinitionKey("atoms", "identity"), (domain.type,), domain.type, stage=STAGE)
    rule = ConfigRule(
        schema,
        lambda args, _attrs, _e: args[0],
        abstract=lambda args, _attrs, _e: args[0],
        normalize=lambda _rw, args, _attrs, _e: args[0],
    )
    with RegisterTransducer.builder(input_domain=domain, fields=(descriptor,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(symbol,))
        b.set_final(q, output=b.emit(b.expression(schema, b.field(descriptor))))
        value = b.expression(schema, b.input_value(at_end=symbol))
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"last": value}, output=b.emit(value))
        source = b.finish(accept=b.boolean(True))
    assert source.transduce((symbol,)) == source.reference_transduce((symbol,)) == (symbol, symbol)
    optimized = replace(source, ir=simplify(source.ir))
    assert optimized.transduce(()) == source.reference_transduce(()) == (symbol,)
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterOutputRelation) and isinstance(relation.program, ConfigProgram)
    assert isinstance(check(source, FiniteControl), Proven)
    shared = replace(relation, terminals=(None,))
    residents = Evaluation()
    relation.observe(residents)
    first = residents.usage
    shared.observe(residents)
    assert residents.usage.states == first.states and residents.usage.bytes > first.bytes
    both = residents.usage
    relation.observe(residents)
    shared.observe(residents)
    assert residents.usage == both
    with RegisterMachine.builder(input_domain=domain, fields=(descriptor,), expressions=(rule,)) as b:
        q = b.state()
        b.set_initial(q, values=(symbol,))
        b.set_final(q)
        value = b.expression(schema, b.input_value(at_end=symbol))
        b.transition(source=q, target=q, guard=b.same_symbol(value, b.symbol_value(symbol)), updates={"last": value})
        accepted = b.finish(accept=b.boolean(True))
    assert accepted.accepts((symbol,)) == accepted.reference_accepts((symbol,))

    def invalid_result(_args: tuple[int | bool, ...], _attrs: Attributes, _evaluation: Evaluation) -> int | bool:
        return True

    bad = replace(rule, evaluate=invalid_result)
    broken = replace(relation, program=replace(relation.program, expressions=(bad,)))
    with pytest.raises(ContractError, match="representation domain"):
        broken.reference((), Evaluation())


def test_symbol_operations_bind_to_representation_not_python_symbol_type() -> None:
    verify_symbol_rule(FiniteSymbols(("a", "b")), "b")
    verify_symbol_rule(IntegerSymbols(), -(2**100))


def test_standard_execution_and_isolated_checker_registration_share_the_public_entrance() -> None:
    checks = Checkers()
    install_checkers(checks)
    runtime = acceptance(checkers=checks)
    runtime.register(DefinitionKey("atoms", "extension"), MachineIR, acceptance_kernels(), priority=100)
    with ExistentialAcceptor.builder(input_domain=FiniteSymbols(("a",)), runtime=runtime) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()
    request = Evaluation()
    assert source.accepts((), evaluation=request)
    assert isinstance(checks.evaluate(source, FiniteControl, request), Proven)
    assert any(d.code == "selected-execution" and d.message == "atoms.extension" for d in request.diagnostics)
