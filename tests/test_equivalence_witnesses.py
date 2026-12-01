"""Language verdicts survive unavailable presentation and remain bound to the compared snapshots."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes import automata
from naughtynodes._native import AcceptorDraft, AcceptorStorage, TransducerStorage
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.machine.analysis import (
    EquivalenceUnknown,
    Inequivalent,
    OutputInequivalent,
    equivalence_kernels,
    equivalent,
    equivalent_transducers,
)
from naughtynodes.machine.labels import FINITE_SOURCE, install_product
from naughtynodes.machine.operations import PRODUCT, product
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR, TransducerRelation
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.semantics.words import subsequential_schema


def opaque_machine(domain: Type[object], word: tuple[int, ...] | None) -> MachineIR:
    draft = AcceptorDraft(domain.context.native, domain.identity)
    try:
        state = draft.state()
        draft.set_initial(state)
        if word is not None:
            for label in word:
                target = draft.state()
                draft.transition(state, draft.symbol(label), target)
                state = target
            draft.set_final(state)
        return MachineIR.from_storage(domain, draft.finish())
    finally:
        draft.close()


@pytest.mark.parametrize("word", ((), (0,)))
def test_opaque_domain_does_not_erase_a_language_difference(word: tuple[int, ...]) -> None:
    domain = Context().domain_type(1, str)
    left, right = opaque_machine(domain, word), opaque_machine(domain, None)
    result = equivalent(left, right)
    assert isinstance(result, Inequivalent) and result.left_accepts and not result.right_accepts
    result.verify(Evaluation().snapshot(left), Evaluation().snapshot(right))
    assert result.counterexample.labels == word
    if word:
        request = Evaluation()
        with pytest.raises(MissingImplementation, match="decoder"):
            result.counterexample.decode(request)
        assert request.usage.operations > 0 and request.usage.bytes > 0
    else:
        assert result.counterexample.decode(Evaluation(ResourceBudget(max_bytes=0))) == ()
    assert isinstance(result, Inequivalent)
    assert isinstance(equivalent(left, right, budget=ResourceBudget(max_operations=0)), EquivalenceUnknown)


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str


def test_semantic_decoding_and_failure_preserve_snapshot_and_observation_binding() -> None:
    domain = FiniteSymbols((Symbol("a"),))
    left = ExistentialAcceptor(domain, opaque_machine(domain.type, (0,)))
    right = ExistentialAcceptor(domain, opaque_machine(domain.type, None))
    result = automata.equivalent(left, right)
    assert isinstance(result, Inequivalent)
    assert result.counterexample.decode(Evaluation()) == (Symbol("a"),)
    with pytest.raises(ResourceLimit):
        result.counterexample.decode(Evaluation(ResourceBudget(max_bytes=0)))
    lhs, rhs = Evaluation().snapshot(left), Evaluation().snapshot(right)
    result.verify(lhs, rhs)
    with pytest.raises(ContractError, match="snapshots"):
        result.verify(rhs, lhs)
    other = Evaluation().snapshot(opaque_machine(domain.type, (0,)))
    with pytest.raises(ContractError, match="snapshots"):
        result.verify(other, rhs)
    with pytest.raises(ContractError, match="observations"):
        replace(result, observation=replace(result.observation, input=domain.context.domain_type(2, str))).verify(
            lhs, rhs
        )
    assert left.accepts(result.counterexample.decode(Evaluation()))
    assert not right.accepts(result.counterexample.decode(Evaluation()))


def test_deep_product_preserves_budgeted_witness_decoding_and_pair_binding() -> None:
    domain = FiniteSymbols((Symbol("a"),))
    leaf, rejected = opaque_machine(domain.type, (0,)), opaque_machine(domain.type, None)
    kernels = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
    install_product(kernels, FINITE_SOURCE)
    deep = leaf
    for _ in range(1100):
        deep = product(deep, deep, kernels=kernels)
    accepted, empty = ExistentialAcceptor(domain, deep), ExistentialAcceptor(domain, rejected)
    assert accepted.accepts((Symbol("a"),))
    comparison = automata.equivalent(accepted, empty)
    assert isinstance(comparison, Inequivalent)
    assert len(comparison.counterexample.labels) == 1
    source, target = Evaluation().snapshot(deep), Evaluation().snapshot(rejected)
    comparison.verify(source, target)
    for budget in (ResourceBudget(max_bytes=0), ResourceBudget(max_operations=1)):
        request = Evaluation(budget)
        with pytest.raises(ResourceLimit):
            comparison.counterexample.decode(request)
        assert request.usage.operations > 0
        comparison.verify(source, target)
    word = comparison.counterexample.decode(Evaluation(ResourceBudget(max_operations=32, max_bytes=256)))
    assert word == (Symbol("a"),)
    assert accepted.accepts(word) and not empty.accepts(word)
    with pytest.raises(ContractError, match="snapshots"):
        comparison.verify(target, source)


def test_kernel_cannot_reuse_another_pairs_counterexample() -> None:
    domain = Context().domain_type(1, str)
    left, right = opaque_machine(domain, ()), opaque_machine(domain, None)
    result = equivalent(left, right)
    assert isinstance(result, Inequivalent)
    kernels = equivalence_kernels()
    kernels.register(
        Kernel(DefinitionKey("test", "wrong-subjects"), lambda _: True, lambda _s, _r, _e: result, priority=10)
    )
    with pytest.raises(ContractError, match="snapshots"):
        equivalent(right, left, kernels=kernels)


def test_output_verdict_is_independent_of_budgeted_semantic_decoders() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    calls: list[Evaluation] = []

    class Expensive:
        type = domain.type
        context = domain.context
        encoding = domain.encoding
        encode = domain.encode

        def decode(self, value: int, evaluation: Evaluation) -> str:
            calls.append(evaluation)
            evaluation.consume(operations=1, bytes=8)
            evaluation.consume(operations=100, bytes=1_000_000)
            return domain.decode(value, evaluation)

    def final(word: tuple[str, ...] | None) -> FunctionalWordTransducer[str, str]:
        with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
            q = b.state()
            b.set_initial(q)
            if word is not None:
                b.set_final(q, output=b.word(word))
            built = b.finish()
        return FunctionalWordTransducer(domain, Expensive(), built.ir)

    left, right = final(("x",)), final(("y",))
    result = automata.equivalent(left, right, budget=ResourceBudget(max_bytes=10_000))
    assert isinstance(result, automata.OutputInequivalent) and not calls
    lhs, rhs = Evaluation().snapshot(left), Evaluation().snapshot(right)
    result.verify(lhs, rhs)
    assert result.counterexample.decode(Evaluation(ResourceBudget(max_bytes=0))) == ()
    request = Evaluation(ResourceBudget(max_bytes=1000))
    with pytest.raises(ResourceLimit):
        result.decode(request)
    assert calls == [request] and request.usage.operations > 0 and request.usage.bytes > 0
    result.verify(lhs, rhs)
    with pytest.raises(ContractError, match="snapshots"):
        result.verify(rhs, lhs)
    with pytest.raises(ContractError, match="snapshots"):
        result.verify(Evaluation().snapshot(final(("x",))), rhs)
    request = Evaluation()
    decoded = result.decode(request)
    assert decoded.counterexample == () and decoded.left_output == ("x",) and decoded.right_output == ("y",)
    assert calls[-2:] == [request, request] and request.usage.bytes >= 2_000_000
    result = automata.equivalent(final(()), final(None))
    assert isinstance(result, automata.OutputInequivalent)
    decoded = result.decode(Evaluation())
    assert decoded.counterexample == () and decoded.left_output == () and decoded.right_output is None


def test_output_counterexample_without_a_symbol_decoder_remains_inequivalent() -> None:
    context = Context()
    inputs, outputs = context.domain_type(1, str), context.domain_type(2, str)

    def terminal(index: int) -> MachineIR:
        control = Evaluation().snapshot(opaque_machine(inputs, ())).body.relation
        assert isinstance(control, FiniteRelation) and isinstance(control.storage, AcceptorStorage)
        storage = TransducerStorage(control.storage, outputs.identity, [], [[index]])
        return MachineIR.from_relation(TransducerRelation(subsequential_schema(inputs, outputs), outputs, storage))

    left, right = terminal(0), terminal(1)
    result = equivalent_transducers(left, right)
    assert isinstance(result, OutputInequivalent)
    assert result.left_output is not None and result.right_output is not None
    assert result.left_output.labels == (0,) and result.right_output.labels == (1,)
    with pytest.raises(MissingImplementation, match="decoder"):
        result.decode(Evaluation())
    result.verify(Evaluation().snapshot(left), Evaluation().snapshot(right))
