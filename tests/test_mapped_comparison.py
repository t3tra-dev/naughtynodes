"""Comparison preparations transport explicit finite bijections and keep original witness subjects."""

from dataclasses import dataclass
from typing import cast

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import IDENTITY, SemanticMapping, SymbolPermutation, compose_bindings
from naughtynodes.machine.analysis import (
    OUTPUT_EQUIVALENT,
    Equivalent,
    Inequivalent,
    OutputInequivalent,
    equivalent,
    equivalent_transducers,
)
from naughtynodes.machine.reindex import INPUT, OUTPUT, RESTORE, reindex
from naughtynodes.machine.repr import FINITE_ACCEPTOR, STAGE, SUBSEQUENTIAL, MachineBody, MachineIR, validate_snapshot
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import MachineSchema


def test_external_word_kernel_runs_before_native_preparation_and_is_not_retried() -> None:
    domain = FiniteSymbols(("a",))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        source = b.finish()
    left, right = wrap(source.ir), wrap(source.ir)
    calls: list[str] = []

    def applicable(lhs: Snapshot[MachineBody], rhs: Snapshot[MachineBody], _e: Evaluation) -> bool:
        a, b = lhs.body.relation, rhs.body.relation
        return isinstance(a, Wrapped) and isinstance(b, Wrapped) and a.inner.reference is b.inner.reference

    def run(_lhs: Snapshot[MachineBody], _rhs: Snapshot[MachineBody], _e: Evaluation) -> Equivalent:
        calls.append("compare")
        return Equivalent()

    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | OutputInequivalent[object, object]](
        OUTPUT_EQUIVALENT, STAGE
    )
    registry.register(Kernel(DefinitionKey("tests", "reflexivity"), lambda _: True, run, supports_argument=applicable))
    assert isinstance(equivalent_transducers(left, right, kernels=registry), Equivalent)
    assert calls == ["compare"]

    def fail(_lhs: Snapshot[MachineBody], _rhs: Snapshot[MachineBody], _e: Evaluation) -> Equivalent:
        calls.append("fail")
        raise ContractError("selected failure")

    registry = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | OutputInequivalent[object, object]](
        OUTPUT_EQUIVALENT, STAGE
    )
    registry.register(Kernel(DefinitionKey("tests", "failure"), lambda _: True, fail, supports_argument=applicable))
    with pytest.raises(ContractError, match="selected failure"):
        equivalent_transducers(left, right, kernels=registry)
    assert calls == ["compare", "fail"]


@dataclass(frozen=True, slots=True)
class Wrapped:
    inner: MachineIR

    @property
    def schema(self) -> MachineSchema:
        return self.inner.schema


@dataclass(frozen=True, slots=True)
class ExternalIR(MachineIR):
    inner: MachineIR


def wrap(source: MachineIR) -> ExternalIR:
    body = MachineIR.from_relation(Wrapped(source))
    return ExternalIR(body.reference, body.schema, source)


def planner(word: bool) -> Planner:
    from naughtynodes.semantics.acceptance import LANGUAGE

    mapping = SemanticMapping(
        frozenset({WORD_FUNCTION if word else LANGUAGE}),
        input_map=(INPUT, INPUT),
        result_map=(OUTPUT, OUTPUT) if word else IDENTITY,
        result_observer=(RESTORE, RESTORE) if word else None,
    )
    contract = OptimizationContract(DefinitionKey("tests.mapped", "prepare"), (STAGE,), STAGE, semantic_mapping=mapping)

    def transform(source: MachineIR) -> MachineIR:
        assert isinstance(source, ExternalIR)
        # Independent nominal target alphabets on every side, with two nonidentity
        # input/output steps. Equality must be decided in the original domains.
        inputs = [FiniteSymbols((10, 20, 30), context=source.context).type for _ in range(2)]
        outputs = [FiniteSymbols((100, 200, 300), context=source.context).type for _ in range(2)]
        first = reindex(
            source.inner,
            input_domain=inputs[0],
            inputs=SymbolPermutation((2, 0, 1)),
            output_domain=outputs[0] if word else None,
            outputs=SymbolPermutation((1, 0, 2)) if word else None,
        )
        second = reindex(
            first,
            input_domain=inputs[1],
            inputs=SymbolPermutation((1, 0, 2)),
            output_domain=outputs[1] if word else None,
            outputs=SymbolPermutation((2, 0, 1)) if word else None,
        )
        p, q = first.reference.plan, second.reference.plan
        assert p is not None and q is not None and p.semantics is not None and q.semantics is not None
        assert source.observation is not None and second.observation is not None
        binding = compose_bindings(
            mapping, source.observation, second.observation, (p.semantics, q.semantics), Evaluation()
        )
        assert binding.inputs is not None and binding.inputs.permutation is not None
        assert binding.inputs.permutation.images == (2, 1, 0)

        def execute(request: Evaluation) -> Snapshot[MachineBody]:
            return request.snapshot(second)

        return MachineIR(
            Ref.deferred(
                Call(
                    source.context,
                    contract,
                    (source.reference,),
                    execute,
                    lambda s: validate_snapshot(s, source.context, second.schema),
                    observation=second.observation,
                    preparations=(second.reference,),
                    binding=binding,
                )
            ),
            second.schema,
        )

    result = Planner()
    result.register_preparation(
        contract,
        transform,
        provides=(SUBSEQUENTIAL if word else FINITE_ACCEPTOR,),
        supports=lambda s: isinstance(s, ExternalIR),
    )
    return result


def test_boolean_routes_restore_original_input_and_counterexample_ownership() -> None:
    domain = FiniteSymbols[str](("a", "b", "c"))

    def language(symbol: str) -> ExistentialAcceptor[str]:
        with ExistentialAcceptor.builder(input_domain=domain) as b:
            q, f = b.state(), b.state()
            b.set_initial(q)
            b.set_final(f)
            b.transition(source=q, target=f, input=b.symbol(symbol))
            return b.finish()

    first, same, other = language("a"), language("a"), language("c")
    left, right = wrap(first.ir), wrap(other.ir)
    assert isinstance(equivalent(left, wrap(same.ir), planner=planner(False)), Equivalent)
    request = Evaluation()
    result = equivalent(left, right, planner=planner(False), evaluation=request)
    assert isinstance(result, Inequivalent)
    result.verify(Evaluation().snapshot(left), Evaluation().snapshot(right))
    witness = result.counterexample.decode(Evaluation())
    assert witness in (("a",), ("c",))
    assert first.accepts(cast(tuple[str, ...], witness)) == result.left_accepts
    assert other.accepts(cast(tuple[str, ...], witness)) == result.right_accepts
    assert any(d.code == "selected-preparation" for d in request.diagnostics)


def test_word_routes_restore_outputs_rejection_empty_and_final_emissions() -> None:
    inputs = FiniteSymbols[str](("a", "b", "c"))
    outputs = FiniteSymbols[str](("x", "y", "z"), context=inputs.context)

    def transducer(terminal: str) -> FunctionalWordTransducer[str, str]:
        with FunctionalWordTransducer.builder(input_domain=inputs, output_domain=outputs) as b:
            q, f, empty = b.state(), b.state(), b.state()
            b.set_initial(q)
            b.set_final(q)
            b.set_final(f, output=b.word((terminal,)))
            b.set_final(empty)
            b.transition(source=q, target=f, input=b.symbol("a"), output=b.word(("x",)))
            b.transition(source=q, target=empty, input=b.symbol("b"), output=b.word(()))
            return b.finish()

    first, same, other = transducer("y"), transducer("y"), transducer("z")
    left, right = wrap(first.ir), wrap(other.ir)
    assert isinstance(equivalent_transducers(left, wrap(same.ir), planner=planner(True)), Equivalent)
    result = equivalent_transducers(left, right, planner=planner(True))
    assert isinstance(result, OutputInequivalent)
    result.verify(Evaluation().snapshot(left), Evaluation().snapshot(right))
    decoded = result.decode(Evaluation())
    assert decoded.counterexample == ("a",)
    assert decoded.left_output == ("x", "y") and decoded.right_output == ("x", "z")
    encoded = reindex(
        first.ir,
        input_domain=inputs.type,
        inputs=SymbolPermutation((2, 1, 0)),
        output_domain=outputs.type,
        outputs=SymbolPermutation((2, 1, 0)),
    )
    from naughtynodes.machine.operations import transduce

    assert transduce(encoded, (), Evaluation()) == ()
    assert transduce(encoded, (1,), Evaluation()) == ()
    assert transduce(encoded, (0,), Evaluation()) is None
    limited = reindex(
        first.ir,
        input_domain=inputs.type,
        inputs=SymbolPermutation((2, 1, 0)),
        output_domain=outputs.type,
        outputs=SymbolPermutation((2, 1, 0)),
    )
    with pytest.raises(ResourceLimit):
        Evaluation(ResourceBudget(max_bytes=0)).snapshot(limited)
    assert not limited.reference.cached


def test_only_explicit_total_bijections_are_eligible() -> None:
    for values in ((0, 0), (1,), (True,)):
        with pytest.raises(ContractError, match="bijection"):
            SymbolPermutation(values)
    domain = FiniteSymbols(("a", "b"))
    other = FiniteSymbols(("x",), context=domain.context)
    with pytest.raises(ContractError, match="finite domains"):
        SymbolPermutation((1, 0)).validate(domain.type, other.type, Evaluation())
