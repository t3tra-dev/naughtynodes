"""Composition retains input conditions; placement sharing retains representation requirements."""

from dataclasses import replace

import pytest
from tests.test_scalar_interpretations import Echo, symbols
from tests.test_scalar_ranges import Words
from tests.test_scalar_ranges import encoded as encode_ranges
from tests.test_word_configs import word_runtime
from tests.test_word_provider_binding import encoded_echo

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering import from_words
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody, EncodedIR
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import LoweringContract
from naughtynodes.foundation.semantics import Pending, SemanticMapping
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.words import WORD_STEPS, compose, kernels
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.word_execution import WordSource, WordStepper


def word_choices(target: Words, alternatives: tuple[Words, ...]) -> Capability[object, WordSource]:
    def other(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, MachineBody):
            relation = snapshot.body.relation
            if isinstance(relation, Words) and relation is not target:
                return relation
        return None

    result = WORD_STEPS.combine(Capability(DefinitionKey("tests.word-conditions", "other"), other))
    for index, alternative in enumerate(alternatives):

        def resolve(snapshot: Snapshot[object], provider: Words = alternative) -> WordSource | None:
            return provider if isinstance(snapshot.body, MachineBody) and snapshot.body.relation is target else None

        result = result.combine(Capability(DefinitionKey("tests.word-conditions", str(index)), resolve))
    return result


@pytest.mark.parametrize("alternative", (False, True))
@pytest.mark.parametrize("terminal", (None, (), (1,)))
def test_outer_output_satisfies_inner_input_conditions_under_both_groupings(
    alternative: bool, terminal: tuple[int, ...] | None
) -> None:
    domain = FiniteSymbols[str](("x", "y"))
    whole = domain.encoding
    zero, one = replace(whole, maximum=0), replace(whole, minimum=1)
    first = Words(whole, whole, guaranteed=one, emission=(1,), suffix=terminal)
    middle, last = Words(whole, whole), Words(whole, whole)
    restricted = (replace(middle, accepted=one),)
    if alternative:
        restricted = (replace(middle, accepted=zero), *restricted)
    configs = word_choices(middle, restricted)
    runtime = word_runtime(configs)
    a, b, c = tuple(
        FunctionalWordTransducer(domain, domain, MachineIR.from_relation(provider), runtime=runtime)
        for provider in (first, middle, last)
    )
    left = automata.compose(automata.compose(a, b), c)
    inner = automata.compose(b, c)
    right = automata.compose(a, inner)
    assert inner.transduce(("y",)) == ("y",)
    # A restricted prefix is still not sufficient to choose an unrestricted stream.
    stream = inner.stream()
    with pytest.raises(MissingImplementation):
        stream.feed(("y",))
    assert stream.closed
    for word in ((), ("x",), ("x", "y")):
        expected = None if terminal is None else ("y",) * (len(word) + len(terminal))
        for result in (left, right):
            assert result.transduce(word) == expected
            stream = result.stream()
            assert isinstance(stream.feed(word), Pending)
            assert stream.finish() == expected and stream.closed


def test_query_reselects_retained_factor_providers_without_opening_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    domain = FiniteSymbols[str](("x", "y"))
    full, identity = Words(domain.encoding, domain.encoding), Words(domain.encoding, domain.encoding)
    small = tuple(replace(full, accepted=replace(domain.encoding, minimum=v, maximum=v)) for v in (0, 1))
    configs = word_choices(full, (*small, full))
    source = compose(MachineIR.from_relation(full), MachineIR.from_relation(identity), configs)
    opened: list[Words] = []
    original = Words.open

    def open_(provider: Words, evaluation: Evaluation) -> WordStepper:
        opened.append(provider)
        return original(provider, evaluation)

    monkeypatch.setattr(Words, "open", open_)
    # The composition retains its registrations even when the consumer uses default kernels.
    dispatch = kernels()
    request = Evaluation()
    selected = dispatch.select(source, (1,), request)
    assert not opened
    assert selected() == (1,) and opened == [small[1], identity]
    assert any(d.code == "excluded-word-provider" for d in request.diagnostics)
    opened.clear()
    selected_stream = dispatch.select_stream(source, Evaluation())
    assert not opened
    stream = selected_stream()
    assert isinstance(stream.feed((0,)), Pending)
    assert stream.feed((1,), final=True) == (0, 1)
    assert opened == [full, identity]
    opened.clear()
    with pytest.raises(ContractError):
        dispatch.select(source, (2,), Evaluation())
    assert not opened
    before = request.usage
    with request.allowance(ResourceBudget(max_bytes=0)), pytest.raises(ResourceLimit):
        dispatch.select(source, (1,), request)
    assert not opened and request.usage.operations > before.operations
    assert dispatch.run(source, (0, 1), request) == (0, 1)


def test_nested_provider_reselection_is_nonrecursive_and_budgeted() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    full, identity = Words(domain.encoding, domain.encoding), Words(domain.encoding, domain.encoding)
    small = tuple(replace(full, accepted=replace(domain.encoding, minimum=v, maximum=v)) for v in (0, 1))
    configs = word_choices(full, small)
    source, tail = MachineIR.from_relation(full), MachineIR.from_relation(identity)
    for _ in range(400):
        source = compose(source, tail, configs)
    request = Evaluation()
    request.snapshot(source)
    before = request.usage
    with request.allowance(ResourceBudget(max_operations=100)), pytest.raises(ResourceLimit):
        kernels().run(source, (1,), request)
    assert request.usage.operations > before.operations
    assert kernels().run(source, (1,), request) == (1,)


def test_equivalent_provider_boundaries_do_not_expand_failed_searches() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    full, identity = Words(domain.encoding, domain.encoding), Words(domain.encoding, domain.encoding)
    small = replace(full, accepted=replace(domain.encoding, maximum=0))
    configs = word_choices(full, (small,))

    def duplicate(snapshot: Snapshot[object]) -> WordSource | None:
        return (
            replace(identity) if isinstance(snapshot.body, MachineBody) and snapshot.body.relation is identity else None
        )

    configs = configs.combine(Capability(DefinitionKey("tests.word-conditions", "equivalent"), duplicate))
    source, tail = MachineIR.from_relation(full), MachineIR.from_relation(identity)
    for _ in range(40):
        source = compose(source, tail, configs)
    request = Evaluation()
    request.snapshot(source)
    with request.allowance(ResourceBudget(max_operations=20_000, max_bytes=1_000_000)):
        with pytest.raises(MissingImplementation):
            kernels().select_stream(source, request)


def test_factor_lowering_distinguishes_ranges_with_the_same_interpretation() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    full = Words(domain.encoding, domain.encoding)
    zero, one = replace(domain.encoding, maximum=0), replace(domain.encoding, minimum=1)
    variants = tuple(replace(full, accepted=r, guaranteed=r) for r in (zero, one))
    bridge = Words(domain.encoding, domain.encoding, emission=(1,), guaranteed=one)
    source, middle = MachineIR.from_relation(full), MachineIR.from_relation(bridge)
    configs = word_choices(full, variants)
    composite = compose(compose(source, middle, configs), source, configs)
    planner = Planner()
    for index, (subject, provider) in enumerate(((source, variants[0]), (source, variants[1]), (middle, bridge))):

        def lower(_source: MachineIR, provider: Words = provider) -> EncodedIR:
            return encode_ranges(provider)

        planner.register(
            LoweringContract(
                DefinitionKey("tests.word-conditions", f"range-{index}"),
                (MACHINE,),
                ENCODED,
                SemanticMapping.preserve(WORD_FUNCTION),
            ),
            lower,
            supports=lambda ir, subject=subject: ir.reference is subject.reference,
        )

    def resolve(snapshot: Snapshot[object]) -> WordSource | None:
        return (
            snapshot.body.data
            if isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, Words)
            else None
        )

    encoded_configs = Capability(DefinitionKey("tests.word-conditions", "encoded-ranges"), resolve)
    complete = from_words.lower(composite, planner=planner, checkers=Checkers(), capability=encoded_configs)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(complete)
    assert not complete.reference.cached
    target = from_words.lower(
        composite, planner=planner, checkers=Checkers(), capability=encoded_configs, input_encoding=zero
    )
    assert kernels().run(composite, (0,), Evaluation()) == (1,)
    assert transduction_kernels(encoded_configs).run(target, (0,), Evaluation()) == (1,)
    with pytest.raises(MissingImplementation):
        transduction_kernels(encoded_configs).select_stream(target, Evaluation())


@pytest.mark.parametrize("terminal", (None, (), ("y",)))
def test_factor_lowering_shares_only_matching_representation_requirements(terminal: tuple[str, ...] | None) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal, terminal)
    first, second = Echo(normal, swapped, terminal), Echo(swapped, normal, terminal)
    source = MachineIR.from_relation(original)

    def earlier(snapshot: Snapshot[object]) -> WordSource | None:
        return first if isinstance(snapshot.body, MachineBody) and snapshot.body.relation is original else None

    def later(snapshot: Snapshot[object]) -> WordSource | None:
        return second if isinstance(snapshot.body, MachineBody) and snapshot.body.relation is original else None

    configs = WORD_STEPS.combine(
        Capability(DefinitionKey("tests.word-conditions", "first"), earlier),
        Capability(DefinitionKey("tests.word-conditions", "second"), later),
    )
    pair = compose(source, source, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    repeated = compose(pair, pair, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)

    def lower_first(_source: MachineIR) -> EncodedIR:
        return encoded_echo(first)

    def lower_second(_source: MachineIR) -> EncodedIR:
        return encoded_echo(second)

    planner = Planner()
    for name, lower in (("first", lower_first), ("second", lower_second)):
        planner.register(
            LoweringContract(
                DefinitionKey("tests.word-conditions", name),
                (MACHINE,),
                ENCODED,
                SemanticMapping.preserve(WORD_FUNCTION),
            ),
            lower,
        )

    def encoded_provider(snapshot: Snapshot[object]) -> WordSource | None:
        return (
            snapshot.body.data
            if isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, Echo)
            else None
        )

    encoded_configs = Capability(DefinitionKey("tests.word-conditions", "encoded"), encoded_provider)
    target = from_words.lower(repeated, planner=planner, checkers=Checkers(), capability=encoded_configs)
    request = Evaluation()
    body = request.snapshot(target).body
    assert isinstance(body.data, WordPipeline)
    assert body.data.factors[0] is body.data.factors[1]  # The repeated, equally bound pair remains shared.
    factors = body.data.factors[0].body.data
    assert isinstance(factors, WordPipeline)
    assert factors.factors[0] is not factors.factors[1]  # The same semantic source needs two placements.
    assert factors.factors[0].body.data is first and factors.factors[1].body.data is second
    for word in ((), (0,), (1, 0)):
        expected = None if terminal is None else word + (1,) * (4 * len(terminal))
        assert kernels().run(repeated, word, request) == expected
        dispatch = transduction_kernels(encoded_configs)
        assert dispatch.run(target, word, request) == expected
        stream = dispatch.select_stream(target, request)()
        assert isinstance(stream.feed(word), Pending)
        assert stream.feed((), final=True) == expected
