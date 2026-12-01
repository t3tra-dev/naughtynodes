"""A factor's first implementation cannot silently narrow the complete pipeline's input."""

from dataclasses import replace

import pytest
from tests.test_scalar_interpretations import Echo, symbols
from tests.test_scalar_ranges import Words, encoded
from tests.test_word_composition_conditions import word_choices
from tests.test_word_provider_binding import encoded_echo

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.encoded.lowering import from_words
from naughtynodes.encoded.operations import transduction_kernels
from naughtynodes.encoded.repr import STAGE as ENCODED
from naughtynodes.encoded.repr import EncodedBody, EncodedIR
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, ResourceLimit
from naughtynodes.foundation.evaluation import LoweringContract, ResourceUsage
from naughtynodes.foundation.semantics import Pending, SemanticMapping
from naughtynodes.machine.repr import STAGE as MACHINE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.words import WORD_STEPS, compose, kernels
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.word_execution import WordSource, WordStepper


def provider(snapshot: Snapshot[object]) -> WordSource | None:
    if isinstance(snapshot.body, EncodedBody) and isinstance(snapshot.body.data, (Words, Echo)):
        return snapshot.body.data
    return None


CONFIGS = Capability(DefinitionKey("tests.word-lowering", "encoded"), provider)


def routes(*entries: tuple[MachineIR, Words | Echo], tied: bool = False) -> Planner:
    planner = Planner()
    for index, (source, target) in enumerate(entries):

        def lower(_source: MachineIR, target: Words | Echo = target) -> EncodedIR:
            return encoded(target) if isinstance(target, Words) else encoded_echo(target)

        planner.register(
            LoweringContract(
                DefinitionKey("tests.word-lowering", f"factor-{index}"),
                (MACHINE,),
                ENCODED,
                SemanticMapping.preserve(WORD_FUNCTION),
            ),
            lower,
            supports=lambda ir, source=source: ir.reference is source.reference,
            priority=0 if tied else -index,
        )
    return planner


@pytest.mark.parametrize("terminal", (None, (), (1,)))
def test_lowering_uses_full_input_condition_for_batch_and_stream(
    terminal: tuple[int, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    domain = FiniteSymbols(("a", "b"))
    full = Words(domain.encoding, domain.encoding, suffix=terminal)
    tail = Words(domain.encoding, domain.encoding)
    small = replace(full, accepted=replace(domain.encoding, maximum=0))
    first, last = MachineIR.from_relation(full), MachineIR.from_relation(tail)
    source = compose(first, last, word_choices(full, (small, full)))
    planner = routes((first, small), (first, full), (last, tail))
    target = from_words.lower(source, planner=planner, checkers=Checkers(), capability=CONFIGS)
    opened: list[Words] = []
    original = Words.open

    def open_(owner: Words, evaluation: Evaluation) -> WordStepper:
        opened.append(owner)
        return original(owner, evaluation)

    monkeypatch.setattr(Words, "open", open_)
    request = Evaluation()
    result = request.snapshot(target)
    assert not opened
    assert isinstance(result.body.data, WordPipeline)
    assert result.body.data.factors[0].body.data is full
    selected = [d.message for d in request.diagnostics if d.code == "selected-lowering"]
    assert "tests.word-lowering.factor-0" not in selected
    assert "tests.word-lowering.factor-1" in selected
    dispatch = transduction_kernels(CONFIGS)
    for word in ((), (0,), (1,), (0, 1)):
        expected = None if terminal is None else word + terminal
        assert kernels().run(source, word, request) == expected
        assert dispatch.run(target, word, request) == expected
        stream = dispatch.select_stream(target, request)()
        assert isinstance(stream.feed(word[:1]), Pending)
        assert stream.feed(word[1:], final=True) == expected and stream.closed


@pytest.mark.parametrize("backtrack", (False, True))
def test_factor_placements_are_selected_as_a_connected_pipeline(backtrack: bool) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))

    def resolve(snapshot: Snapshot[object]) -> WordSource:
        return original

    configs = Capability(DefinitionKey("tests.word-lowering", "machine"), resolve)
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    # Both placements implement the same semantic identity. The two factor
    # boundaries may use a different interpretation than the retained Machine view.
    paired = Echo(normal, swapped), Echo(swapped, normal)
    entries = (
        ((first, original), (first, paired[0]), (last, paired[1]))
        if backtrack
        else ((first, paired[0]), (last, paired[1]))
    )
    target = from_words.lower(source, planner=routes(*entries), checkers=Checkers(), capability=CONFIGS)
    request = Evaluation()
    body = request.snapshot(target).body
    assert isinstance(body.data, WordPipeline)
    assert tuple(s.body.data for s in body.data.factors) == paired
    assert transduction_kernels(CONFIGS).run(target, (0, 1), request) == (0, 1)
    assert any(d.code == "excluded-word-factor" for d in request.diagnostics) == backtrack


def test_failed_preparation_does_not_publish_and_demand_is_not_part_of_the_source_identity() -> None:
    domain = FiniteSymbols(("a", "b"))
    full, tail = Words(domain.encoding, domain.encoding), Words(domain.encoding, domain.encoding)
    small = replace(full, accepted=replace(domain.encoding, maximum=0))
    first, last = MachineIR.from_relation(full), MachineIR.from_relation(tail)
    source = compose(first, last, word_choices(full, (small, full)))
    planner = routes((first, small), (first, full), (last, tail))
    request = Evaluation()
    request.snapshot(source)
    narrow = from_words.lower(
        source, planner=planner, checkers=Checkers(), capability=CONFIGS, input_encoding=small.input_encoding
    )
    complete = from_words.lower(source, planner=planner, checkers=Checkers(), capability=CONFIGS)
    before = request.usage
    with request.allowance(ResourceBudget(max_operations=12)), pytest.raises(ResourceLimit):
        request.snapshot(complete)
    assert not complete.reference.cached and request.usage.operations > before.operations
    narrow_body, complete_body = request.snapshot(narrow).body, request.snapshot(complete).body
    assert isinstance(narrow_body.data, WordPipeline) and isinstance(complete_body.data, WordPipeline)
    assert narrow_body.data.factors[0].body.data is small
    assert complete_body.data.factors[0].body.data is full
    assert kernels().run(source, (1,), request) == (1,)


@pytest.mark.parametrize("unusable_first", (False, True))
def test_equal_priority_routes_are_disambiguated_by_the_complete_connection(unusable_first: bool) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))
    configs = Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    paired = Echo(normal, swapped), Echo(swapped, normal)
    alternatives = ((first, original), (first, paired[0]))
    if not unusable_first:
        alternatives = alternatives[::-1]
    target = from_words.lower(
        source, planner=routes(*alternatives, (last, paired[1]), tied=True), checkers=Checkers(), capability=CONFIGS
    )
    request = Evaluation()
    body = request.snapshot(target).body
    assert isinstance(body.data, WordPipeline)
    assert tuple(s.body.data for s in body.data.factors) == paired
    assert transduction_kernels(CONFIGS).run(target, (0, 1), request) == (0, 1)


@pytest.mark.parametrize("different_boundary", (False, True))
def test_equal_priority_complete_routes_are_ambiguous(different_boundary: bool) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))
    configs = Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    alternate = swapped if different_boundary else normal
    target = from_words.lower(
        source,
        planner=routes(
            (first, original),
            (first, Echo(normal, alternate)),
            (last, Echo(alternate, normal)),
            *((last, original),) if different_boundary else (),
            tied=True,
        ),
        checkers=Checkers(),
        capability=CONFIGS,
    )
    request = Evaluation()
    with pytest.raises(ContractError, match="Ambiguous compatible"):
        request.snapshot(target)
    assert not target.reference.cached
    assert not any(d.code == "selected-lowering" for d in request.diagnostics)


@pytest.mark.parametrize("terminal", (None, (), ("y",)))
def test_factor_lowering_revisits_providers_of_the_same_layout(
    terminal: tuple[str, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    normal, swapped = symbols()
    original, tail = Echo(normal, normal, terminal), Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(tail)
    first_snapshot = Evaluation().snapshot(first)
    configs = Capability[object, WordSource](
        DefinitionKey("tests.word-lowering", "machine"),
        lambda s: original if s is first_snapshot else tail,
    )
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    alternative = Echo(normal, swapped, terminal)

    def resolve(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody) and snapshot.body.data is original:
            return alternative
        return None

    choices = CONFIGS.combine(Capability(DefinitionKey("tests.word-lowering", "alternate"), resolve))
    target = from_words.lower(
        source,
        planner=routes((first, original), (last, Echo(swapped, normal))),
        checkers=Checkers(),
        capability=choices,
    )
    opened: list[Echo] = []
    open_ = Echo.open

    def track(owner: Echo, evaluation: Evaluation) -> WordStepper:
        opened.append(owner)
        return open_(owner, evaluation)

    monkeypatch.setattr(Echo, "open", track)
    request = Evaluation()
    request.snapshot(target)
    assert not opened
    dispatch = transduction_kernels(choices)
    for word in ((), (0,), (0, 1)):
        expected = None if terminal is None else word + (() if not terminal else (1,))
        assert dispatch.run(target, word, request) == expected
        stream = dispatch.select_stream(target, request)()
        assert isinstance(stream.feed(word[:1]), Pending)
        assert stream.feed(word[1:], final=True) == expected and stream.closed


@pytest.mark.parametrize("tied", (False, True))
def test_connected_routes_do_not_exhaust_later_providers(tied: bool) -> None:
    normal, _ = symbols()
    original = Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))
    configs = Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    Evaluation().snapshot(source)
    planner = routes((first, original), *((first, replace(original)),) if tied else (), (last, original), tied=tied)
    queried: list[Snapshot[object]] = []

    def unused(snapshot: Snapshot[object]) -> WordSource | None:
        queried.append(snapshot)
        return None

    alternatives = tuple(Capability(DefinitionKey("tests.word-lowering", f"unused-{i}"), unused) for i in range(1000))
    usages: list[ResourceUsage] = []
    for capability in (CONFIGS, CONFIGS.combine(*alternatives)):
        target = from_words.lower(source, planner=planner, checkers=Checkers(), capability=capability)
        request = Evaluation(ResourceBudget(max_operations=1000))
        if tied:
            with pytest.raises(ContractError, match="Ambiguous compatible"):
                request.snapshot(target)
            assert not target.reference.cached
            assert not any(d.code == "selected-lowering" for d in request.diagnostics)
        else:
            request.snapshot(target)
            assert transduction_kernels(capability).run(target, (0, 1), Evaluation()) == (0, 1)
        usages.append(request.usage)
    assert not queried
    assert usages[0] == usages[1]


def test_ambiguity_checks_other_routes_until_their_providers_connect() -> None:
    normal, swapped = symbols()
    original, different = Echo(normal, normal), Echo(normal, swapped)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))
    configs = Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    source = compose(first, last, configs, input_encoding=normal.encoding, output_encoding=normal.encoding)
    queried: list[Echo] = []

    def alternative(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody) and snapshot.body.data is different:
            queried.append(different)
            return original
        return None

    capability = CONFIGS.combine(Capability(DefinitionKey("tests.word-lowering", "alternate"), alternative))
    target = from_words.lower(
        source,
        planner=routes((first, original), (first, different), (last, original), tied=True),
        checkers=Checkers(),
        capability=capability,
    )
    request = Evaluation()
    with pytest.raises(ContractError, match="Ambiguous compatible"):
        request.snapshot(target)
    assert queried == [different] and not target.reference.cached
    assert not any(d.code == "selected-lowering" for d in request.diagnostics)


@pytest.mark.parametrize("left_grouped", (False, True))
def test_provider_backtracking_crosses_nested_composition_boundaries(left_grouped: bool) -> None:
    normal, swapped = symbols()
    first_provider, middle_provider, last_provider = (Echo(normal, normal) for _ in range(3))
    first, middle, last = (MachineIR.from_relation(p) for p in (first_provider, middle_provider, last_provider))

    def machine(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, Echo):
            return snapshot.body.relation
        return None

    configs = WORD_STEPS.combine(Capability(DefinitionKey("tests.word-lowering", "machine"), machine))
    source = (
        compose(compose(first, middle, configs), last, configs)
        if left_grouped
        else compose(first, compose(middle, last, configs), configs)
    )

    def alternative(snapshot: Snapshot[object]) -> WordSource | None:
        if isinstance(snapshot.body, EncodedBody):
            if snapshot.body.data is first_provider:
                return Echo(normal, swapped)
            if snapshot.body.data is middle_provider:
                return Echo(swapped, swapped)
        return None

    capability = CONFIGS.combine(Capability(DefinitionKey("tests.word-lowering", "alternate"), alternative))
    target = from_words.lower(
        source,
        planner=routes((first, first_provider), (middle, middle_provider), (last, Echo(swapped, normal))),
        checkers=Checkers(),
        capability=capability,
    )
    request = Evaluation()
    request.snapshot(target)
    assert transduction_kernels(capability).run(target, (0, 1), request) == (0, 1)
    stream = transduction_kernels(capability).select_stream(target, request)()
    assert isinstance(stream.feed((0,)), Pending)
    assert stream.feed((1,), final=True) == (0, 1) and stream.closed


def test_nested_ambiguity_retains_whether_an_earlier_route_changed() -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, middle, last = (MachineIR.from_relation(replace(original)) for _ in range(3))
    configs = WORD_STEPS.combine(
        Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    )
    source = compose(compose(first, middle, configs), last, configs)
    target = from_words.lower(
        source,
        planner=routes(
            (first, original),
            (first, replace(original)),
            (middle, original),
            (last, original),
            (last, Echo(swapped, normal)),
            tied=True,
        ),
        checkers=Checkers(),
        capability=CONFIGS,
    )
    with pytest.raises(ContractError, match="Ambiguous compatible"):
        Evaluation().snapshot(target)
    assert not target.reference.cached


@pytest.mark.parametrize("depth", (8, 32))
@pytest.mark.parametrize("tied", (False, True))
def test_failed_connections_share_boundaries_instead_of_enumerating_route_products(depth: int, tied: bool) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, last = MachineIR.from_relation(original), MachineIR.from_relation(replace(original))
    configs = WORD_STEPS.combine(
        Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    )
    source = first
    for _ in range(depth):
        source = compose(source, source, configs)
    source = compose(source, last, configs)
    Evaluation().snapshot(source)
    target = from_words.lower(
        source,
        planner=routes((first, original), (first, replace(original)), (last, Echo(swapped, normal)), tied=tied),
        checkers=Checkers(),
        capability=CONFIGS,
    )
    request = Evaluation(ResourceBudget(max_operations=300 * (depth + 8), max_bytes=15_000 * (depth + 8)))
    with pytest.raises(MissingImplementation, match="factor adapters"):
        request.snapshot(target)
    assert not target.reference.cached


@pytest.mark.parametrize("depth", (4, 8, 32))
def test_incompatible_prefix_does_not_enumerate_suffix_priority_combinations(depth: int) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, middle, last = (MachineIR.from_relation(replace(original)) for _ in range(3))
    configs = WORD_STEPS.combine(
        Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    )
    repeated = middle
    for _ in range(depth):
        repeated = compose(repeated, repeated, configs)
    source = compose(first, compose(repeated, last, configs), configs)
    Evaluation().snapshot(source)
    target = from_words.lower(
        source,
        planner=routes(
            (first, original),
            (first, Echo(normal, swapped)),
            (middle, Echo(swapped, swapped)),
            (middle, Echo(swapped, swapped)),
            (last, Echo(swapped, normal)),
        ),
        checkers=Checkers(),
        capability=CONFIGS,
    )
    # Both middle ranks reject the high-priority prefix. Their combinations
    # cannot repair it, even when the shared middle has billions of occurrences.
    request = Evaluation(ResourceBudget(max_operations=300 * (depth + 8), max_bytes=12_000 * (depth + 8)))
    body = request.snapshot(target).body
    assert isinstance(body.data, WordPipeline)
    selected = [d.message for d in request.diagnostics if d.code == "selected-lowering"]
    assert "tests.word-lowering.factor-0" not in selected
    assert "tests.word-lowering.factor-1" in selected
    assert "tests.word-lowering.factor-2" in selected
    assert "tests.word-lowering.factor-3" not in selected
    if depth <= 8:
        assert transduction_kernels(CONFIGS).run(target, (0, 1), Evaluation()) == (0, 1)


@pytest.mark.parametrize("left_grouped", (False, True))
@pytest.mark.parametrize("late_provider", (False, True))
def test_rank_improvements_at_the_same_boundary_revisit_the_suffix(left_grouped: bool, late_provider: bool) -> None:
    normal, swapped = symbols()
    original = Echo(normal, normal)
    first, middle, last = (MachineIR.from_relation(replace(original)) for _ in range(3))
    configs = WORD_STEPS.combine(
        Capability[object, WordSource](DefinitionKey("tests.word-lowering", "machine"), lambda _: original)
    )
    source = (
        compose(compose(first, middle, configs), last, configs)
        if left_grouped
        else compose(first, compose(middle, last, configs), configs)
    )

    def alternative(snapshot: Snapshot[object]) -> WordSource | None:
        if late_provider and isinstance(snapshot.body, EncodedBody) and snapshot.body.data is original:
            return Echo(normal, swapped)
        return None

    capability = CONFIGS.combine(Capability(DefinitionKey("tests.word-lowering", "alternate"), alternative))
    target = from_words.lower(
        source,
        planner=routes(
            (first, original),
            (first, Echo(normal, swapped)),
            (middle, Echo(swapped, normal)),
            (middle, Echo(normal, normal)),
            (last, Echo(normal, normal)),
        ),
        checkers=Checkers(),
        capability=capability,
    )
    request = Evaluation()
    request.snapshot(target)
    selected = [d.message for d in request.diagnostics if d.code == "selected-lowering"]
    assert "tests.word-lowering.factor-0" in selected
    assert "tests.word-lowering.factor-1" not in selected
    assert ("tests.word-lowering.factor-2" in selected) == late_provider
    assert ("tests.word-lowering.factor-3" in selected) != late_provider
    assert transduction_kernels(capability).run(target, (0, 1), Evaluation()) == (0, 1)
