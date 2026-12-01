"""Compare word observations across finite config preparations; witnesses retain original subjects."""

from dataclasses import replace

import pytest
from nn_demo.word_adapter import STEPS, WrappedIR, WrappedWords, wrap
from tests.test_register_transducer import delayed
from tests.test_word_configs import finite_identity, word_runtime

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import AdaptedInput, InputCorrespondence, SemanticMapping
from naughtynodes.machine import unfold
from naughtynodes.machine.analysis import EquivalenceUnknown, Equivalent, OutputInequivalent
from naughtynodes.machine.repr import STAGE, SUBSEQUENTIAL, MachineBody, MachineIR
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.semantics.words import INDEX_WORD_INPUT, WORD_FUNCTION
from naughtynodes.standard import transduction


def test_same_observation_with_distinct_config_types_prepares_both_sides() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    native, registers = finite_identity(domain), delayed(domain, "a")
    pipeline = automata.compose(registers, automata.compose(native, registers))
    assert pipeline.ir.schema != native.ir.schema
    for left, right in ((registers, native), (pipeline, native), (pipeline, pipeline)):
        request = Evaluation()
        assert isinstance(automata.equivalent(left, right, evaluation=request), Equivalent)
        assert any(d.code == "selected-preparation" for d in request.diagnostics)
        assert request.usage.states > 0 and request.usage.bytes > 0


@pytest.mark.parametrize("suffix", (None, (), ("a",)))
def test_counterexamples_keep_original_snapshots_and_rejection_empty_and_terminal_words(
    suffix: tuple[str, ...] | None,
) -> None:
    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        if suffix is not None:
            b.set_final(q, output=b.word(suffix))
        other = b.finish()
    source = delayed(domain, "a").compose(finite_identity(domain))
    result = automata.equivalent(source, other)
    assert isinstance(result, OutputInequivalent)
    result.verify(Evaluation().snapshot(source), Evaluation().snapshot(other))
    decoded = result.decode(Evaluation())
    assert source.transduce(decoded.counterexample) == decoded.left_output
    assert other.transduce(decoded.counterexample) == decoded.right_output
    with pytest.raises(ContractError):
        result.verify(Evaluation().snapshot(other), Evaluation().snapshot(source))


def test_query_runtime_retains_external_preparation_registration() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    native = finite_identity(domain)
    inner = delayed(domain, "a")
    external = FunctionalWordTransducer(domain, domain, wrap(inner.ir, Evaluation()), runtime=word_runtime(STEPS))
    assert isinstance(automata.equivalent(external, native), EquivalenceUnknown)
    runtime = word_runtime(STEPS)
    contract = OptimizationContract(
        DefinitionKey("tests.words", "unwrap-finite"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping.preserve(WORD_FUNCTION),
    )

    def prepare(source: MachineIR) -> MachineIR:
        def execute(request: Evaluation) -> Snapshot[MachineBody]:
            relation = request.snapshot(source).body.relation
            assert isinstance(relation, WrappedWords)
            return request.snapshot(
                unfold.unfold_output(MachineIR.from_relation(relation.inner.relation), checkers=runtime.checkers)
            )

        return MachineIR(
            Ref.deferred(Call(source.context, contract, (source.reference,), execute, lambda _: None)), native.ir.schema
        )

    runtime.planner.register_preparation(
        contract, prepare, provides=(SUBSEQUENTIAL,), supports=lambda s: isinstance(s, WrappedIR)
    )
    bound = replace(external, runtime=runtime)
    request = Evaluation()
    assert isinstance(automata.equivalent(bound, native, evaluation=request), Equivalent)
    assert any(d.code == "selected-preparation" and str(contract.definition) in d.message for d in request.diagnostics)


def test_nonidentity_candidate_is_excluded_before_execution_and_identity_alternative_is_used() -> None:
    domain = FiniteSymbols[str](("a",))
    target_domain = FiniteSymbols[str](("a",), context=domain.context)
    runtime = transduction()
    source = replace(delayed(domain, "a"), runtime=runtime)
    mapping = DefinitionKey("tests.words", "renumber")
    contract = OptimizationContract(
        DefinitionKey("tests.words", "different-observation"),
        (STAGE,),
        STAGE,
        semantic_mapping=SemanticMapping(frozenset({WORD_FUNCTION}), input_map=mapping),
    )
    # Only change input representation; retain the original output domain to avoid a result inverse.
    with FunctionalWordTransducer.builder(input_domain=target_domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        target = b.finish()
    calls: list[str] = []

    def transform(ir: MachineIR) -> MachineIR:
        def execute(e: Evaluation) -> Snapshot[MachineBody]:
            calls.append("executed")
            return e.snapshot(target)

        return MachineIR(
            Ref.deferred(
                Call(
                    ir.context,
                    contract,
                    (ir.reference,),
                    execute,
                    lambda _: None,
                    observation=target.ir.observation,
                    input_mapping=InputCorrespondence(
                        mapping,
                        domain.type,
                        target_domain.type,
                        lambda v, _e: AdaptedInput(v),
                        accepts=INDEX_WORD_INPUT,
                        produces=INDEX_WORD_INPUT,
                    ),
                )
            ),
            target.ir.schema,
        )

    runtime.planner.register_preparation(
        contract,
        transform,
        provides=(SUBSEQUENTIAL,),
        priority=100,
        supports=unfold.supports_output,
    )
    assert isinstance(automata.equivalent(source, finite_identity(domain)), Equivalent)
    assert calls == []


def test_unknown_is_kept_for_unbounded_or_unregistered_enumeration_and_budget_interruptions() -> None:
    infinite = delayed(IntegerSymbols(), 0)
    assert isinstance(automata.equivalent(infinite, infinite), EquivalenceUnknown)
    domain = FiniteSymbols[str](("a",))
    source = delayed(domain, "a")
    request = Evaluation(ResourceBudget(max_operations=0))
    result = automata.equivalent(source, finite_identity(domain), evaluation=request)
    assert isinstance(result, EquivalenceUnknown) and "budget" in result.reason
    assert request.usage.bytes > 0
    assert isinstance(automata.equivalent(source, finite_identity(domain)), Equivalent)
    with pytest.raises(ContractError, match="observations"):
        automata.equivalent(source, finite_identity(FiniteSymbols[str](("a",))))
