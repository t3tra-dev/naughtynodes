"""An external model extends predicates, checkers, kernels, routes, and a target without core model knowledge."""

from dataclasses import replace
from functools import partial
from typing import assert_type

import pytest
from nn_demo.symbolic import END_INT, MIN_INT, Intervals, SymbolicBuilder, checkers, integer_domain, kernels
from nn_demo.symbolic_lowering import ENCODE, IntervalBackend, compile_machine, encode, encoded_kernels, install
from nn_demo.symbolic_target import IntervalProgram, decode

from naughtynodes.algorithms import Kernel
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import LoweringContract, Ref
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.labels import LabelConflict
from naughtynodes.machine.operations import accepts
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Deterministic, Proven, Refuted, Unknown, check


def sample(context: Context) -> ExistentialAcceptor[int]:
    with SymbolicBuilder(context) as b:
        start, end = b.state(), b.state()
        b.set_initial(start)
        b.set_final(end)
        b.transition(source=start, input=b.guard(-100, 101) | b.guard(10**15, 10**15 + 10), target=end)
        return b.finish()


def test_non_enumerated_domain_reaches_independent_backend() -> None:
    source = sample(Context())
    assert source.context.domain_size(source.ir.schema.input) is None
    pipeline = Compiler()
    install(pipeline)
    encoded = pipeline.lower(source, to=EncodedIR)
    assert encoded.reference.dependencies
    program = pipeline.compile(source, target=IntervalBackend())
    assert_type(program, IntervalProgram)
    for word in ((), (-101,), (-100,), (100,), (101,), (10**15,), (10**15 + 9,), (10**15 + 10,), (0, 0)):
        expected = len(word) == 1 and (-100 <= word[0] <= 100 or 10**15 <= word[0] < 10**15 + 10)
        assert source.accepts(word) == expected
        assert encoded_accepts(encoded, word, kernels=encoded_kernels()) == expected
        assert program.accepts(word) == expected
    assert compile_machine(source).accepts((0,))
    assert isinstance(check(source, Deterministic, checkers=checkers(trusted=True)), Proven)
    assert isinstance(check(source, Deterministic, checkers=checkers()), Unknown)


def test_same_operation_dispatches_native_and_external_representations(acceptor: ExistentialAcceptor[str]) -> None:
    symbolic = sample(acceptor.context)
    dispatch = kernels()
    assert accepts(acceptor.ir, (0, 1), Evaluation(), kernels=dispatch)
    assert accepts(symbolic.ir, (99,), Evaluation(), kernels=dispatch)
    assert not accepts(symbolic.ir, (999,), Evaluation(), kernels=dispatch)
    with pytest.raises(MissingImplementation, match="capabilities"):
        accepts(symbolic.ir, (99,), Evaluation())
    assert dispatch.operation == kernels().operation
    dispatch.register(
        Kernel(
            DefinitionKey("tests", "conflicting-interval"),
            lambda snapshot: snapshot.body.schema.input == symbolic.ir.schema.input,
            lambda snapshot, word, evaluation: False,
        )
    )
    with pytest.raises(ContractError, match="Ambiguous"):
        accepts(symbolic.ir, (), Evaluation(), kernels=dispatch)


def test_guard_algebra_scope_counterexample_and_budgets() -> None:
    context = Context()
    domain = integer_domain(context)
    negative = Intervals(domain, ((MIN_INT, 0),))
    positive = ~negative
    assert positive.ranges == ((0, END_INT),)
    assert (negative & positive).ranges == ()
    assert (negative | positive).ranges == ((MIN_INT, END_INT),)
    with pytest.raises(ContractError, match="domains"):
        _ = negative | Intervals(integer_domain(Context()), ((0, 1),))
    with SymbolicBuilder(context) as b, SymbolicBuilder(context) as other:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(r)
        with pytest.raises(ContractError, match="another builder"):
            b.transition(source=q, input=b.guard(0, 1), target=other.state())
        b.transition(source=q, input=b.guard(0, 10), target=q)
        b.transition(source=q, input=b.guard(5, 15), target=r)
        source = b.finish()
    result = check(source, Deterministic, checkers=checkers(trusted=True))
    assert isinstance(result, Refuted) and isinstance(result.counterexample, LabelConflict)
    assert result.counterexample.state == 0 and result.counterexample.targets == (0, 1)
    assert result.counterexample.witness(Evaluation()) == 5
    assert source.accepts((7,))
    for budget in (ResourceBudget(max_operations=0), ResourceBudget(max_states=0), ResourceBudget(max_transitions=0)):
        with pytest.raises(ResourceLimit):
            source.accepts((7,), budget=budget)
    with pytest.raises(ContractError):
        source.accepts((END_INT,))
    with pytest.raises(ContractError):
        decode(b"[0, [0], [[[1, 0, 0]]]]", Evaluation())


def test_planner_capabilities_priority_and_required_adapter() -> None:
    source = sample(Context())
    pipeline = Compiler()
    with pytest.raises(MissingImplementation):
        pipeline.lower(source, to=EncodedIR)
    install(pipeline)
    # The standard finite-domain adapter stays registered, but is inapplicable here.
    assert pipeline.lower(source, to=EncodedIR).schema == source.ir.schema

    def named(source: MachineIR, contract: LoweringContract) -> EncodedIR:
        result = encode(source)
        call = result.reference.plan
        assert call is not None
        return replace(result, reference=Ref.deferred(replace(call, contract=contract)))

    alternative = replace(ENCODE, definition=DefinitionKey("tests", "alternative"))
    pipeline.planner.register(
        alternative,
        partial(named, contract=alternative),
        supports=lambda _: True,
    )
    ambiguous = pipeline.lower(source, to=EncodedIR)
    with pytest.raises(ContractError, match="Multiple verified"):
        Evaluation().snapshot(ambiguous)
    preferred = replace(ENCODE, definition=DefinitionKey("tests", "preferred"))
    pipeline.planner.register(
        preferred,
        partial(named, contract=preferred),
        supports=lambda _: True,
        priority=1,
    )
    assert pipeline.compile(source, target=IntervalBackend()).accepts((0,))
    missing = Compiler()
    missing.planner.register(ENCODE, encode, supports=lambda candidate: candidate.schema == source.ir.schema)
    with pytest.raises(MissingImplementation, match="interval-bytecode adapter"):
        missing.compile(source, target=IntervalBackend())


def test_planner_can_use_a_longer_applicable_route() -> None:
    from nn_demo.symbolic_target import STAGE as TARGET_STAGE
    from nn_demo.symbolic_target import IntervalProgramIR

    from naughtynodes.foundation.evaluation import LoweringContract
    from naughtynodes.foundation.semantics import SemanticMapping
    from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
    from naughtynodes.semantics.acceptance import LANGUAGE

    pipeline = Compiler()
    install(pipeline)
    direct = LoweringContract(
        DefinitionKey("tests", "unsupported-shortcut"),
        (MACHINE_STAGE,),
        TARGET_STAGE,
        SemanticMapping.preserve(LANGUAGE),
    )

    def unavailable(source: MachineIR) -> IntervalProgramIR:
        raise AssertionError("A capability-rejected route must not construct or execute a plan.")

    pipeline.planner.register(direct, unavailable, supports=lambda _: False)
    plan = pipeline.lower(sample(Context()), to=IntervalProgramIR)
    assert plan.reference.dependencies
    assert Evaluation().snapshot(plan).body.accepts((0,))
