"""Public finite operations retain host preparations and validate the actual prepared input."""

from dataclasses import dataclass
from itertools import product as words

import pytest

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import AdaptedInput, InputCorrespondence, SemanticMapping
from naughtynodes.machine import opt
from naughtynodes.machine.repr import FINITE_ACCEPTOR, FINITE_TABLE, STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.models import ExistentialAcceptor, LanguageRecognizer, RegisterMachine
from naughtynodes.properties import Checkers, Deterministic, Proven, Refuted
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.standard import acceptance
from naughtynodes.transition import MachineSchema, Selection


def bounded(*, selection: Selection = Selection.EXISTENTIAL) -> RegisterMachine[str]:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x",), selection=selection) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        x = b.field("x")
        b.transition(source=q, target=q, guard=b.less(x, b.integer(2)), updates={"x": b.add(x, b.integer(1))})
        return b.finish(accept=b.boolean(True))


def test_determinization_uses_finite_capabilities_and_declares_a_distinct_result_config() -> None:
    registers = bounded()
    assert isinstance(registers.input_domain, FiniteSymbols)
    source = ExistentialAcceptor(registers.input_domain, registers.ir)
    result = automata.determinize(source)
    assert source.ir.schema.config != result.ir.schema.config
    assert source.ir.observation == result.ir.observation and source.ir.stage == result.ir.stage
    assert not result.ir.reference.cached
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=0)).snapshot(result)
    assert not result.ir.reference.cached
    request = Evaluation()
    snapshot = request.snapshot(result)
    assert snapshot.body.schema == result.ir.schema and FINITE_TABLE.resolve(snapshot) is not None
    assert any(d.code == "selected-kernel" and "naughtynodes.machine.labels." in d.message for d in request.diagnostics)
    minimal = automata.minimize(result)
    for size in range(5):
        word = ("a",) * size
        assert result.accepts(word) == minimal.accepts(word) == registers.reference_accepts(word)


@pytest.mark.parametrize("operation", ("determinize", "minimize"))
def test_preparation_can_change_config_type_before_a_boolean_transformation(operation: str) -> None:
    # UNIQUE is implemented by finite unfolding, not by the direct config cursor.
    registers = bounded(selection=Selection.UNIQUE)
    assert isinstance(registers.input_domain, FiniteSymbols)
    runtime = acceptance(checkers=Checkers())
    source = LanguageRecognizer(registers.input_domain, registers.ir, runtime=runtime)
    result = automata.determinize(source) if operation == "determinize" else automata.minimize(source)
    assert not result.ir.reference.cached and result.runtime is runtime
    request = Evaluation()
    snapshot = request.snapshot(result)
    assert snapshot.body.schema == result.ir.schema != source.ir.schema
    assert any(d.code == "selected-preparation" and "unfold-reachable" in d.message for d in request.diagnostics)
    for size in range(5):
        assert result.accepts(("a",) * size) == registers.reference_accepts(("a",) * size)


def test_boolean_transform_rejects_a_kernel_that_does_not_build_the_declared_config() -> None:
    registers = bounded()
    calls: list[bool] = []

    def unchanged(snapshot: Snapshot[MachineBody], _argument: None, _request: Evaluation) -> Snapshot[MachineBody]:
        calls.append(True)
        return snapshot

    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](opt.DETERMINIZE.definition, STAGE)
    kernels.register(Kernel(DefinitionKey("tests.transform", "wrong-result-config"), lambda _: True, unchanged))
    result = opt.determinize(registers.ir, kernels=kernels)
    with pytest.raises(ContractError, match="schema"):
        Evaluation().snapshot(result)
    assert calls == [True] and not result.reference.cached


def test_product_uses_config_cursors_without_finite_preparation() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with RegisterMachine.builder(input_domain=domain, fields=("remaining",)) as b:
        q = b.state()
        b.set_initial(q, values=(2,))
        b.set_final(q)
        remaining = b.field("remaining")
        b.transition(
            source=q,
            target=q,
            guard=b.both(b.symbol("a"), b.less(b.integer(0), remaining)),
            updates={"remaining": b.subtract(remaining, b.integer(1))},
        )
        bounded = b.finish(accept=b.equal(remaining, b.integer(0)))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        q, r = b.state(), b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=r, input=b.symbol("a"))
        b.transition(source=r, target=q, input=b.symbol("a"))
        finite = b.finish()
    for left, right in ((bounded, finite), (finite, bounded), (bounded, bounded)):
        result = automata.product(left, right)
        assert result.ir.schema == finite.ir.schema and result.ir.schema != bounded.ir.schema
        assert not result.ir.reference.cached
        with pytest.raises(ResourceLimit):
            Evaluation(ResourceBudget(max_states=0)).snapshot(result)
        assert not result.ir.reference.cached
        request = Evaluation()
        request.snapshot(result)
        assert not any(d.code == "selected-preparation" for d in request.diagnostics)
        for size in range(4):
            for word in words(domain.symbols, repeat=size):
                assert result.accepts(word) == (bounded.reference_accepts(word) and finite.accepts(word))


def test_product_does_not_infer_finite_configs_from_a_finite_control_table() -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterMachine.builder(input_domain=domain, fields=("x",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"x": b.add(b.field("x"), b.integer(1))})
        source = b.finish(accept=b.boolean(True))
    result = automata.product(source, source)
    assert result.accepts((), budget=ResourceBudget(max_states=100))
    assert result.accepts(("a",) * 12, budget=ResourceBudget(max_states=100))
    from naughtynodes.machine.opt import finite_table
    from naughtynodes.properties import FiniteConfigurations, Scope, Unknown, check

    assert isinstance(check(result, FiniteConfigurations.within(Scope.REACHABLE)), Unknown)
    pending = finite_table(result.ir)
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_states=50)).snapshot(pending)
    assert not pending.reference.cached


@dataclass(frozen=True, slots=True)
class Wrapped:
    inner: MachineIR

    @property
    def schema(self) -> MachineSchema:
        return self.inner.schema

    def observe(self, evaluation: Evaluation) -> None:
        evaluation.snapshot(self.inner)


class ExternalIR(MachineIR):
    pass


def external() -> tuple[ExistentialAcceptor[str], ExistentialAcceptor[str], list[str]]:
    runtime = acceptance(checkers=Checkers())
    domain = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=domain) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, target=final, input=None)
        b.transition(source=final, target=final, input=b.symbol("a"))
        original = b.finish()
    body = MachineIR.from_relation(Wrapped(original.ir))
    source = ExistentialAcceptor(domain, ExternalIR(body.reference, body.schema), runtime=runtime)
    contract = OptimizationContract(
        DefinitionKey("tests.transform", "unwrap"), (STAGE,), STAGE, semantic_mapping=SemanticMapping.preserve(LANGUAGE)
    )
    calls: list[str] = []

    def prepare(ir: MachineIR) -> MachineIR:
        def execute(request: Evaluation) -> Snapshot[MachineBody]:
            calls.append("unwrap")
            relation = request.snapshot(ir).body.relation
            assert isinstance(relation, Wrapped)
            return request.snapshot(relation.inner)

        return MachineIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda snapshot: validate_snapshot(snapshot, ir.context, ir.schema),
                    observation=ir.observation,
                )
            ),
            ir.schema,
        )

    runtime.planner.register_preparation(
        contract,
        prepare,
        provides=(FINITE_ACCEPTOR, FINITE_TABLE),
        priority=10,
        supports=lambda ir: isinstance(ir, ExternalIR),
    )
    return source, original, calls


@pytest.mark.parametrize("operation", ("determinize", "minimize", "product"))
def test_surface_operations_use_registered_preparations_lazily(operation: str) -> None:
    source, original, calls = external()
    runtime = source.runtime
    assert runtime is not None
    result = (
        automata.product(source, source)
        if operation == "product"
        else automata.determinize(source)
        if operation == "determinize"
        else automata.minimize(source)
    )
    assert result.runtime is runtime and result.ir.stage == source.ir.stage
    assert not calls and not result.ir.reference.cached
    limited = Evaluation(ResourceBudget(max_operations=0))
    with pytest.raises(ResourceLimit):
        limited.snapshot(result)
    assert not result.ir.reference.cached and not calls
    request = Evaluation()
    request.snapshot(result)
    assert calls == ["unwrap"]  # Product shares its identical operand's preparation.
    assert any(d.code == "selected-preparation" and "unwrap" in d.message for d in request.diagnostics)
    assert result.accepts(()) and result.accepts(("a", "a")) and not result.accepts(("b",))
    assert isinstance(automata.equivalent(result, original), automata.Equivalent)
    if operation != "product":
        assert isinstance(runtime.checkers.evaluate(result, Deterministic, request), Proven)
        assert isinstance(runtime.checkers.evaluate(original, Deterministic, request), Refuted)


@pytest.mark.parametrize("operation", ("determinize", "minimize", "product"))
def test_preparation_does_not_implicitly_adapt_a_transformation_observation(operation: str) -> None:
    source, _, calls = external()
    runtime = source.runtime
    assert runtime is not None
    mapping = DefinitionKey("tests.transform", "different-values")
    contract = OptimizationContract(
        DefinitionKey("tests.transform", "mapped-unwrap"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({LANGUAGE}), input_map=mapping),
    )

    def prepare(ir: MachineIR) -> MachineIR:
        def execute(_request: Evaluation) -> Snapshot[MachineBody]:
            raise AssertionError("Unusable observation mapping must be excluded before execution.")

        return MachineIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda _: None,
                    observation=ir.observation,
                    input_mapping=InputCorrespondence(
                        mapping,
                        ir.schema.input,
                        ir.schema.input,
                        lambda value, _e: AdaptedInput(value),
                        accepts=INDEX_WORD_INPUT,
                        produces=INDEX_WORD_INPUT,
                    ),
                )
            ),
            ir.schema,
        )

    runtime.planner.register_preparation(
        contract,
        prepare,
        provides=(FINITE_ACCEPTOR,),
        priority=100,
        supports=lambda ir: isinstance(ir, ExternalIR),
    )
    result = (
        automata.product(source, source)
        if operation == "product"
        else automata.determinize(source)
        if operation == "determinize"
        else automata.minimize(source)
    )
    request = Evaluation()
    request.snapshot(result)
    assert calls == ["unwrap"] and result.accepts(())
    assert any(
        d.code in ("excluded-operand-preparation", "excluded-finite-preparation", "excluded-transform-preparation")
        for d in request.diagnostics
    )


def test_transformation_prerequisites_apply_even_if_the_kernel_does_not_repeat_them() -> None:
    source, _, _ = external()
    runtime = source.runtime
    assert runtime is not None
    calls: list[str] = []

    def run(snapshot: Snapshot[MachineBody], _argument: None, request: Evaluation) -> Snapshot[MachineBody]:
        prepared = MachineIR(
            Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None), snapshot.body.schema
        )
        assert isinstance(runtime.checkers.evaluate(prepared, Deterministic, request), Proven)
        calls.append("minimize")
        return snapshot

    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](opt.MINIMIZE.definition, STAGE)
    kernels.register(Kernel(DefinitionKey("tests.transform", "identity-minimizer"), lambda _: True, run))
    result = opt.minimize(source.ir, kernels=kernels, planner=runtime.planner, checkers=runtime.checkers)
    request = Evaluation()
    request.snapshot(result)
    assert calls == ["minimize"]
    assert any(d.code == "selected-preparation" and "determinize" in d.message for d in request.diagnostics)


def test_selected_kernel_failure_is_not_treated_as_an_inapplicable_preparation() -> None:
    source, _, _ = external()
    runtime = source.runtime
    assert runtime is not None
    calls: list[str] = []

    def fail(_snapshot: Snapshot[MachineBody], _argument: None, _request: Evaluation) -> Snapshot[MachineBody]:
        calls.append("fail")
        raise ContractError("selected kernel failed")

    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](opt.DETERMINIZE.definition, STAGE)
    kernels.register(
        Kernel(DefinitionKey("tests.transform", "fails"), lambda _: True, fail, capabilities=(FINITE_ACCEPTOR,))
    )
    result = opt.determinize(source.ir, kernels=kernels, planner=runtime.planner, checkers=runtime.checkers)
    with pytest.raises(ContractError, match="selected kernel failed"):
        Evaluation().snapshot(result)
    assert calls == ["fail"] and not result.reference.cached
