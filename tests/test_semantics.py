"""Observations constrain plans, returned snapshots, and differential comparisons."""

from dataclasses import dataclass, replace
from typing import cast

import pytest
from tests.test_regexp import ecmascript_matches

from naughtynodes import compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts as encoded_accepts
from naughtynodes.encoded.operations import transduce as encoded_transduce
from naughtynodes.foundation import DefinitionKey, Evaluation
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import Call, Obligation, OptimizationContract, Ref
from naughtynodes.foundation.ir import Snapshot, Transaction
from naughtynodes.foundation.semantics import AdaptedInput, InputCorrespondence, SemanticMapping, compare_observations
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE
from naughtynodes.semantics.weights import NATURAL_RESULT, WEIGHTED_RELATION, natural_weight_schema
from naughtynodes.semantics.words import SYMBOL_WORD_RESULT, WORD_FUNCTION, subsequential_schema
from naughtynodes.targets.regexp import ECMAScriptRegex
from naughtynodes.transition import MachineSchema


def test_observation_domains_results_and_parameters_are_part_of_the_contract(
    acceptor: ExistentialAcceptor[str],
) -> None:
    source = acceptor.ir.observation
    assert source is not None
    mapping = SemanticMapping.preserve(LANGUAGE)
    mapping.bind(source, source)
    other_domain = FiniteSymbols(["0", "1"], context=acceptor.context).type
    for different in (
        replace(source, meaning=WORD_FUNCTION),
        replace(source, meaning=WEIGHTED_RELATION),
        replace(source, input=other_domain),
        replace(source, parameters=(("scope", "reachable-only"),)),
    ):
        with pytest.raises(ContractError):
            mapping.bind(source, different)


def test_correspondence_is_bound_to_both_domains_and_used_by_comparisons(acceptor: ExistentialAcceptor[str]) -> None:
    source = acceptor.ir.observation
    assert source is not None
    destination = replace(source, input=FiniteSymbols([0, 1], context=acceptor.context).type)
    key = DefinitionKey("tests", "digit-to-number")
    mapping = SemanticMapping(frozenset({LANGUAGE}), input_map=key)
    with pytest.raises(ContractError, match="domain-bound"):
        mapping.bind(source, destination)
    correspondence = InputCorrespondence(
        key,
        source.input,
        destination.input,
        lambda value, _: AdaptedInput(int(str(value))),
        accepts=DefinitionKey("tests.values", "text"),
        produces=DefinitionKey("tests.values", "integer"),
    )
    binding = mapping.bind(source, destination, inputs=correspondence)
    report = compare_observations(
        binding, ("0", "1"), lambda x: x == "1", lambda x: x == 1, source_result=BOOLEAN_RESULT
    )
    assert report.checked == 2 and report.mismatch is None
    with pytest.raises(ContractError, match="domain-bound"):
        mapping.bind(source, destination, inputs=replace(correspondence, source=destination.input))


def test_rejection_empty_output_and_path_weight_are_not_conflated(acceptor: ExistentialAcceptor[str]) -> None:
    source = acceptor.ir.observation
    assert source is not None
    for schema, result_contract, expected, actual in (
        (subsequential_schema(source.input, source.input), SYMBOL_WORD_RESULT, None, ()),
        (natural_weight_schema(source.input), NATURAL_RESULT, 2, 1),
    ):
        observation = schema.observation
        assert observation is not None
        binding = SemanticMapping.preserve(observation.meaning).bind(observation, observation)
        report = compare_observations(
            binding, ((),), lambda _: expected, lambda _: actual, source_result=result_contract
        )
        assert report.checked == 1 and report.mismatch is not None
        assert report.mismatch.expected == expected and report.mismatch.actual == actual


def test_mapping_obligations_are_required_and_deferred(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []
    required = DefinitionKey("tests", "input-condition")
    mapping = SemanticMapping(frozenset({LANGUAGE}), requires=frozenset({required}))
    contract = OptimizationContract(
        DefinitionKey("tests", "conditional-copy"), (STAGE,), STAGE, semantic_mapping=mapping
    )

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        events.append("execute")
        return evaluation.snapshot(acceptor.ir)

    def blocked(evaluation: Evaluation) -> None:
        events.append("require")
        raise PreconditionError("condition not proven")

    with pytest.raises(ContractError, match="obligations"):
        Call(acceptor.context, contract, (acceptor.ir.reference,), execute, lambda _: None)
    plan = Ref.deferred(
        Call(
            acceptor.context,
            contract,
            (acceptor.ir.reference,),
            execute,
            lambda _: None,
            obligations=(Obligation(required, blocked),),
        )
    )
    assert events == []
    with pytest.raises(PreconditionError):
        Evaluation().resolve(plan)
    assert events == ["require"]


def test_invalid_observation_result_is_not_cached_or_published(acceptor: ExistentialAcceptor[str]) -> None:
    snapshot = Evaluation().snapshot(acceptor.ir)
    observation = snapshot.body.observation
    assert observation is not None
    changed = replace(snapshot.body.schema, observation=replace(observation, meaning=WORD_FUNCTION))

    @dataclass(frozen=True, slots=True)
    class Relation:
        schema: MachineSchema

    calls: list[int] = []

    def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
        calls.append(1)
        return Transaction[MachineBody](acceptor.context, STAGE, lambda _: None).commit(
            MachineBody(changed, Relation(changed))
        )

    contract = OptimizationContract(
        DefinitionKey("tests", "bad-semantics"), (STAGE,), STAGE, semantic_mapping=SemanticMapping.preserve(LANGUAGE)
    )
    pending = Ref.deferred(Call(acceptor.context, contract, (acceptor.ir.reference,), execute, lambda _: None))
    for _ in range(2):
        with pytest.raises(ContractError, match="observation semantics"):
            Evaluation().resolve(pending)
    assert calls == [1, 1]
    assert Evaluation().snapshot(acceptor.ir) is snapshot


def test_native_and_backend_adapters_expose_bound_observations(acceptor: ExistentialAcceptor[str]) -> None:
    encoded = compiler.lower(acceptor, to=EncodedIR)
    assert encoded.observation == acceptor.ir.observation
    assert Evaluation().snapshot(encoded).body.observation == encoded.observation
    for mode in ("fullmatch", "search"):
        backend = ECMAScriptRegex(mode=mode)
        target = backend.lower(acceptor.ir, Evaluation())
        plan = target.reference.plan
        assert plan is not None and plan.semantics is not None and plan.semantics.inputs is not None
        assert plan.semantics.inputs.prepare(("0", "1"), Evaluation()).value == "01"
        assert target.observation is not None and target.observation.parameters == (("mode", mode),)
        assert Evaluation().snapshot(target).body.observation == target.observation


def test_one_observation_comparison_drives_native_and_regexp_queries(alphabet: FiniteSymbols[str]) -> None:
    with ExistentialAcceptor.builder(input_domain=alphabet) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.symbol("0"), target=final)
        source = b.finish()
    words = ((), ("0",), ("1",), ("1", "0"), ("0", "0"))

    def reference(value: object) -> bool:
        return source.accepts(cast(tuple[str, ...], value))

    encoded = compiler.lower(source, to=EncodedIR)
    origin, destination = source.ir.observation, encoded.observation
    assert origin is not None and destination is not None
    binding = SemanticMapping.preserve(LANGUAGE).bind(origin, destination)
    comparison = compare_observations(
        binding,
        words,
        reference,
        lambda value: encoded_accepts(
            encoded, tuple(alphabet.index(symbol) for symbol in cast(tuple[str, ...], value))
        ),
        source_result=BOOLEAN_RESULT,
    )
    assert comparison.mismatch is None
    for mode in ("fullmatch", "search"):
        backend = ECMAScriptRegex(mode=mode)
        target = backend.lower(source.ir, Evaluation())
        pattern = backend.emit(target, Evaluation())
        matches = dict(
            zip(
                ("".join(word) for word in words),
                ecmascript_matches(pattern, ["".join(word) for word in words]),
                strict=True,
            )
        )
        plan = target.reference.plan
        assert plan is not None and plan.semantics is not None
        assert (plan.semantics.query is not None) is (mode == "search")
        comparison = compare_observations(
            plan.semantics, words, reference, lambda text: matches[cast(str, text)], source_result=BOOLEAN_RESULT
        )
        assert comparison.checked == len(words) and comparison.mismatch is None
        if mode == "search":
            with pytest.raises(ContractError, match="reference query"):
                replace(plan.semantics, query=None)
            assert matches["10"] is True and reference(("1", "0")) is False


def test_partial_output_observation_compares_rejection_empty_and_words(alphabet: FiniteSymbols[str]) -> None:
    output = FiniteSymbols[str](["X"], context=alphabet.context)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=output) as b:
        state = b.state()
        b.set_initial(state)
        b.set_final(state, output=b.word(()))
        b.transition(source=state, target=state, input=b.symbol("0"), output=b.word(("X",)))
        source = b.finish()
    encoded = compiler.lower(source, to=EncodedIR)
    origin, destination = source.ir.observation, encoded.observation
    assert origin is not None and destination is not None
    binding = SemanticMapping.preserve(WORD_FUNCTION).bind(origin, destination)

    def run(value: object) -> tuple[str, ...] | None:
        word = cast(tuple[str, ...], value)
        result = encoded_transduce(encoded, tuple(alphabet.index(symbol) for symbol in word))
        return None if result is None else tuple(output.symbols[index] for index in result)

    comparison = compare_observations(
        binding,
        ((), ("0",), ("1",), ("0", "0")),
        lambda value: source.transduce(cast(tuple[str, ...], value)),
        run,
        source_result=SYMBOL_WORD_RESULT,
    )
    assert comparison.checked == 4 and comparison.mismatch is None
    assert run(()) == () and run(("1",)) is None and run(("0",)) == ("X",)
