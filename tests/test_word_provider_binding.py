"""Provider applicability includes value formats; a selection pins contracts and execution together."""

from dataclasses import replace

import pytest
from tests.test_scalar_interpretations import Echo, Symbols, symbols

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernels
from naughtynodes.encoded.lowering.from_machine import lower as encode_machine
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.encoded.word_pipeline import LAYOUT, STORAGE, WordPipeline, pipeline_schema
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.semantics import Pending, ResultContract
from naughtynodes.foundation.storage import Resident, StorageContract
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.words import kernels
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION
from naughtynodes.word_execution import WordSource, WordStepper


def runtime(capability: Capability[object, WordSource]) -> Execution[tuple[int, ...], tuple[int, ...] | None]:
    result = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    result.register(DefinitionKey("tests.word-binding", "steps"), MachineIR, kernels(capability))
    return result


@pytest.mark.parametrize("final", (None, (), ("y",)))
@pytest.mark.parametrize("side", ("input", "output"))
def test_formats_select_a_later_provider_and_pin_it_for_batch_and_stream(
    final: tuple[str, ...] | None, side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    normal, swapped = symbols()
    selected = Echo(normal, normal, final)
    rejected = replace(selected, **{f"{side}s": swapped})
    source = MachineIR.from_relation(selected)
    resolved: list[str] = []
    opened: list[Echo] = []

    def first(_snapshot: Snapshot[object]) -> WordSource:
        resolved.append("first")
        return rejected

    def second(_snapshot: Snapshot[object]) -> WordSource:
        resolved.append("second")
        return selected

    original = Echo.open

    def open_(self: Echo, evaluation: Evaluation) -> WordStepper:
        opened.append(self)
        return original(self, evaluation)

    monkeypatch.setattr(Echo, "open", open_)
    first_cap = Capability(DefinitionKey("tests.word-binding", "first"), first)
    second_cap = Capability(DefinitionKey("tests.word-binding", "second"), second)
    host = runtime(first_cap.combine(second_cap))
    facade = FunctionalWordTransducer(normal, normal, source, runtime=host)
    expected = None if final is None else ("x", "y") + final
    for streaming in (False, True):
        resolved.clear()
        opened.clear()
        request = Evaluation()
        if streaming:
            stream = facade.stream(evaluation=request)
            assert isinstance(stream.feed(("x",)), Pending)
            assert stream.feed(("y",), final=True) == expected
            assert stream.closed
        else:
            assert facade.transduce(("x", "y"), evaluation=request) == expected
        assert resolved == ["first", "second"]
        assert len(opened) == 1 and opened[0] is selected
        assert any(d.code == "excluded-capability" for d in request.diagnostics)
        assert any(
            d.code == "selected-capability" and d.message == str(second_cap.definition) for d in request.diagnostics
        )


def test_two_prepared_queries_keep_their_provider_and_contracts_in_one_evaluation() -> None:
    a, b = symbols()
    chosen = Echo(a, a, ("x",))
    source = MachineIR.from_relation(chosen)
    calls: list[Echo] = []

    def resolve(_snapshot: Snapshot[object]) -> WordSource:
        calls.append(chosen)
        return chosen

    dispatch = kernels(Capability(DefinitionKey("tests.word-binding", "chosen"), resolve))
    evaluation = Evaluation()
    first = dispatch.select(source, (0,), evaluation)
    chosen = Echo(b, b, ("x",))
    second = dispatch.select_stream(source, evaluation)
    assert len(calls) == 2
    assert first() == (0, 0)
    stream = second()
    assert stream.feed((0,), final=True) == (0, 1)  # y followed by x in the second codec.
    assert first() == (0, 0)
    assert len(calls) == 2


@pytest.mark.parametrize("streaming", (False, True))
def test_execution_failure_does_not_reselect_a_provider(streaming: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    a, _ = symbols()
    selected, fallback = Echo(a, a), Echo(a, a)
    source = MachineIR.from_relation(selected)
    calls: list[str] = []

    def first(_snapshot: Snapshot[object]) -> WordSource:
        calls.append("first")
        return selected

    def later(_snapshot: Snapshot[object]) -> WordSource:
        calls.append("later")
        return fallback

    def fail(self: Echo, evaluation: Evaluation) -> WordStepper:
        assert self is selected
        evaluation.consume(operations=7)
        raise MissingImplementation("Selected execution failed.")

    monkeypatch.setattr(Echo, "open", fail)
    host = runtime(
        Capability(DefinitionKey("tests.word-binding", "first"), first).combine(
            Capability(DefinitionKey("tests.word-binding", "later"), later)
        )
    )
    facade = FunctionalWordTransducer(a, a, source, runtime=host)
    evaluation = Evaluation()
    with pytest.raises(MissingImplementation, match="Selected execution failed"):
        if streaming:
            facade.stream(evaluation=evaluation).feed(("x",), final=True)
        else:
            facade.transduce(("x",), evaluation=evaluation)
    assert calls == ["first"]
    assert evaluation.usage.operations >= 7


def test_composition_selects_compatible_factors_including_surface_endpoints() -> None:
    a, b = symbols()
    lhs, rhs = Echo(a, a), Echo(a, a)
    left, right = MachineIR.from_relation(lhs), MachineIR.from_relation(rhs)

    def alternative(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, MachineBody):
            if snapshot.body.relation is lhs:
                return Echo(b, b)  # Incompatible with the surface input, despite matching rhs below.
            if snapshot.body.relation is rhs:
                return Echo(b, b)
        return None

    def adapted(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, MachineBody):
            if snapshot.body.relation is lhs:
                return Echo(a, b)
            if snapshot.body.relation is rhs:
                return Echo(b, a)
        return None

    capability = Capability(DefinitionKey("tests.word-binding", "swapped"), alternative).combine(
        Capability(DefinitionKey("tests.word-binding", "adapted"), adapted)
    )
    from tests.test_word_configs import word_runtime

    runtime = word_runtime(capability)
    result = automata.compose(
        FunctionalWordTransducer(a, a, left, runtime=runtime), FunctionalWordTransducer(a, a, right, runtime=runtime)
    )
    assert not result.ir.reference.cached
    evaluation = Evaluation()
    assert result.transduce(("x", "y"), evaluation=evaluation) == ("x", "y")
    stream = result.stream()
    assert isinstance(stream.feed(("x",)), Pending)
    assert stream.finish() == ("x",)
    assert sum(d.code == "excluded-capability" for d in evaluation.diagnostics) >= 2


@pytest.mark.parametrize("failure", ("schema", "budget", "missing"))
def test_failed_preparation_never_opens_or_hides_contract_and_resource_errors(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = symbols()
    other, _ = symbols()
    relation = Echo(a, a)
    source = MachineIR.from_relation(relation)
    calls: list[str] = []

    def first(_snapshot: Snapshot[object]) -> WordSource:
        calls.append("first")
        return Echo(other, other) if failure == "schema" else Echo(b, b)

    def later(_snapshot: Snapshot[object]) -> WordSource:
        calls.append("later")
        return relation

    def forbidden(_self: Echo, _evaluation: Evaluation) -> WordStepper:
        pytest.fail("Preparation must not open any provider.")

    monkeypatch.setattr(Echo, "open", forbidden)
    first_cap = Capability(DefinitionKey("tests.word-binding", "first"), first)
    bundle = (
        first_cap
        if failure == "missing"
        else first_cap.combine(Capability(DefinitionKey("tests.word-binding", "later"), later))
    )
    dispatch = kernels(bundle)
    request = Evaluation()
    snapshot = request.snapshot(source)

    def accept(bound: Kernels[MachineBody, tuple[int, ...], tuple[int, ...] | None]) -> None:
        if bound.inputs != a.encoding.format(INDEX_WORD_INPUT):
            raise MissingImplementation("Input representation is not applicable.")

    if failure == "budget":
        with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
            dispatch.bind(snapshot, request, accept)
    else:
        with pytest.raises(ContractError if failure == "schema" else MissingImplementation):
            dispatch.bind(snapshot, request, accept)
    assert calls == ["first"]
    assert request.usage.operations > 0


def _validate_echo(binding: LayoutBinding, payload: Echo) -> None:
    if binding != (payload.schema, payload.outputs.type):
        raise ContractError("Encoded echo must retain its schema and output domain.")


ECHO_STORAGE = StorageContract(
    DefinitionKey("tests.word-binding", "encoded-echo"),
    Echo,
    _validate_echo,
    lambda p: (Resident(("echo", id(p)), bytes=32),),
)


def encoded_echo(relation: Echo) -> EncodedIR:
    return EncodedIR.from_body(EncodedBody(ECHO_STORAGE.publish((relation.schema, relation.outputs.type), relation)))


def encoded_runtime(capability: Capability[object, WordSource]) -> Execution[tuple[int, ...], tuple[int, ...] | None]:
    host = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, Planner(), inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    host.register(DefinitionKey("tests.word-binding", "encoded"), EncodedIR, transduction_kernels(capability))
    return host


def test_encoded_pipeline_backtracks_to_an_earlier_factor_and_keeps_chosen_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a, b = symbols()
    first, second = Echo(a, a), Echo(a, a, ("x",))
    left, right = encoded_echo(first), encoded_echo(second)
    request = Evaluation()
    pipeline = WordPipeline((request.snapshot(left), request.snapshot(right)))
    source = EncodedIR.from_body(EncodedBody(STORAGE.publish((pipeline_schema(a.type, a.type), a.type), pipeline)))
    resolved: list[str] = []
    opened: list[Echo] = []
    good_left, good_right = Echo(a, b), Echo(b, a, ("x",))

    def first_choice(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody):
            if snapshot.body.data is first:
                resolved.append("left.first")
                return first
            if snapshot.body.data is second:
                resolved.append("right.first")
                return good_right  # Cannot follow left.first, but follows left.second.
        return None

    def second_choice(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody) and snapshot.body.data is first:
            resolved.append("left.second")
            return good_left
        return None

    original = Echo.open

    def open_(self: Echo, evaluation: Evaluation) -> WordStepper:
        opened.append(self)
        return original(self, evaluation)

    monkeypatch.setattr(Echo, "open", open_)
    capability = Capability(DefinitionKey("tests.word-binding", "first"), first_choice).combine(
        Capability(DefinitionKey("tests.word-binding", "second"), second_choice)
    )
    host = encoded_runtime(capability)
    inputs, result = a.encoding.format(INDEX_WORD_INPUT), a.encoding.format(INDEX_WORD_RESULT.definition)
    for streaming in (False, True):
        resolved.clear()
        opened.clear()
        if streaming:
            stream = host.stream(source, request, inputs=inputs, result=result)
            assert isinstance(stream.feed((0,)), Pending)
            assert stream.feed((1,), final=True) == (0, 1, 0)
        else:
            assert host.plan(source, inputs=inputs, result=result).run((0, 1), request) == (0, 1, 0)
        assert resolved == ["left.first", "right.first", "left.second", "right.first"]
        assert len(opened) == 2 and opened[0] is good_left and opened[1] is good_right


def test_native_table_cannot_execute_with_an_alternative_providers_numbering() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("x",)))
        for symbol in domain.symbols:
            b.transition(source=q, target=q, input=b.symbol(symbol), output=b.word((symbol,)))
        machine = b.finish()
    source = encode_machine(machine.ir)
    swapped = Symbols(domain.type, True)
    echo = Echo(swapped, swapped, ("x",))
    body = Evaluation().snapshot(source).body
    capability = Capability[object, WordSource](
        DefinitionKey("tests.word-binding", "native-alternative"), lambda s: echo if s.body is body else None
    )
    host = encoded_runtime(capability)
    inputs = swapped.encoding.format(INDEX_WORD_INPUT)
    result = swapped.encoding.format(INDEX_WORD_RESULT.definition)
    request = Evaluation()
    assert host.plan(source, inputs=inputs, result=result).run((0,), request) == (0, 1)
    assert any(d.code == "selected-kernel" and d.message == str(LAYOUT) for d in request.diagnostics)
    stream = host.stream(source, Evaluation(), inputs=inputs, result=result)
    assert stream.feed((0,), final=True) == (0, 1)


def test_equivalent_prefix_choices_share_failed_suffixes_within_the_preparation_budget() -> None:
    a, b = symbols()
    first, rest = Echo(a, a), Echo(a, a)
    left, right = encoded_echo(first), encoded_echo(rest)
    request = Evaluation()
    payload = WordPipeline((request.snapshot(left), *(request.snapshot(right) for _ in range(24))))
    source = EncodedIR.from_body(EncodedBody(STORAGE.publish((pipeline_schema(a.type, a.type), a.type), payload)))
    snapshot = request.snapshot(source)
    calls: list[bool] = []

    def alternative(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, Echo):
            calls.append(True)
            return Echo(b, a) if snapshot.body.data is first else rest
        return None

    def canonical(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, Echo):
            calls.append(False)
            return snapshot.body.data
        return None

    capability = Capability(DefinitionKey("tests.word-binding", "alternative"), alternative).combine(
        Capability(DefinitionKey("tests.word-binding", "canonical"), canonical)
    )
    registry = transduction_kernels(capability)

    def accept(bound: Kernels[EncodedBody, tuple[int, ...], tuple[int, ...] | None]) -> None:
        if bound.inputs != a.encoding.format(INDEX_WORD_INPUT):
            raise MissingImplementation("Wrong boundary input representation.")
        assert isinstance(bound.result, ResultContract)
        assert bound.result.definition == a.encoding.format(INDEX_WORD_RESULT.definition)

    with request.allowance(ResourceBudget(max_operations=5_000, max_bytes=100_000)):
        prepared = registry.bind(snapshot, request, accept)
    assert len(calls) < 200  # The incompatible first prefix cannot generate 2**24 suffix trials.
    assert prepared.run(source, (0, 1), request) == (0, 1)
