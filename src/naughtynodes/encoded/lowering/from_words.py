"""Bind lowering routes and ordered providers without exhausting unused capabilities."""

from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, replace

from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.encoded.repr import STAGE, EncodedBody, EncodedIR
from naughtynodes.encoded.word_pipeline import (
    LAYOUT,
    STORAGE,
    WORD_STEPS,
    WordPipeline,
    pipeline_schema,
    source_candidates,
)
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import LoweringContract, Ref, Request
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.machine.repr import MachineBody, MachineIR
from naughtynodes.machine.words import ComposedWords, WordFactor
from naughtynodes.planning import PlanCache, Planner, RouteCandidate
from naughtynodes.properties import Checkers
from naughtynodes.semantics.words import INDEX_WORD_INPUT, PIPELINE_FINAL, WORD_FUNCTION
from naughtynodes.word_execution import WordSource, input_universe, require_range

CONTRACT = LoweringContract(
    DefinitionKey("naughtynodes", "lower.word-pipeline"),
    (SOURCE_STAGE,),
    STAGE,
    SemanticMapping.preserve(WORD_FUNCTION),
    materializes=True,
)


@dataclass(frozen=True, slots=True, eq=False)
class _Placement:
    snapshot: Snapshot[EncodedBody]
    inputs: ScalarEncoding
    outputs: ScalarEncoding
    identity: int
    group: "_Group"
    different: bool = False
    route: RouteCandidate[EncodedIR] | None = None
    factors: tuple["_Placement", ...] = ()

    def record(self, evaluation: Evaluation) -> None:
        pending: list[_Placement] = [self]
        seen: set[int] = set()
        while pending:
            evaluation.consume(operations=1)
            part = pending.pop()
            if id(part) in seen:
                continue
            evaluation.consume(bytes=16 + 8 * len(part.factors))
            seen.add(id(part))
            if part.route is not None:
                part.route.record_selection(evaluation)
            pending.extend(part.factors)


@dataclass(frozen=True, slots=True, eq=False)
class _Rank:
    """Lexicographic factor priorities, retaining shared sequences instead of occurrences."""

    evaluation: Evaluation
    value: tuple[int, int] | None = None
    parts: tuple["_Rank", ...] = ()

    def compare(self, other: "_Rank") -> int:
        self.evaluation.consume(bytes=32)
        left: list[_Rank] = [self]
        right: list[_Rank] = [other]
        while left and right:
            self.evaluation.consume(operations=1)
            a, b = left[-1], right[-1]
            if a is b:
                left.pop()
                right.pop()
            elif a.value is None:
                self.evaluation.consume(bytes=8 * len(a.parts))
                left.pop()
                left.extend(reversed(a.parts))
            elif b.value is None:
                self.evaluation.consume(bytes=8 * len(b.parts))
                right.pop()
                right.extend(reversed(b.parts))
            else:
                if a.value != b.value:
                    return -1 if a.value < b.value else 1
                left.pop()
                right.pop()
        return int(bool(left)) - int(bool(right))

    def __lt__(self, other: "_Rank") -> bool:
        return self.compare(other) < 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Rank) and (self is other or self.compare(other) == 0)


class _Choices[T]:
    """Demanded candidates are cached per request; resumption never uses the Python call stack."""

    def __init__(self, advance: Callable[[Evaluation], Generator[Request[object], object, T | None]]) -> None:
        self.advance = advance
        self.values: list[T] = []
        self.complete = False

    def at(self, index: int) -> Request[T | None]:
        def read(evaluation: Evaluation) -> Generator[Request[object], object, T | None]:
            while len(self.values) <= index and not self.complete:
                value = yield from self.advance(evaluation)
                if value is None:
                    self.complete = True
                else:
                    evaluation.consume(operations=1, bytes=8)
                    self.values.append(value)
            return self.values[index] if index < len(self.values) else None

        return Request((self, index), read)

    @staticmethod
    def iterate[R](values: Iterator[R]) -> "_Choices[R]":
        def advance(_evaluation: Evaluation) -> Generator[Request[object], object, R | None]:
            yield from ()
            return next(values, None)

        return _Choices(advance)


@dataclass(frozen=True, slots=True, eq=False)
class _Route:
    """A leaf lowering definition; providers are ordered alternatives within this route."""

    identity: int
    candidate: RouteCandidate[EncodedIR]
    snapshot: Snapshot[EncodedBody]


@dataclass(frozen=True, slots=True, eq=False)
class _Group:
    """Equal-priority routes, retaining the source's composition DAG."""

    rank: _Rank
    routes: tuple[_Route, ...] = ()
    owner: ComposedWords | None = None
    factors: tuple["_Group", ...] = ()


type _Binding = tuple[_Group, ScalarEncoding, tuple[ScalarEncoding, ...], _Placement | None, bool]
type _ProviderBinding = tuple[_Route, ScalarEncoding, tuple[ScalarEncoding, ...]]
type _Demand = tuple[Ref[Snapshot[MachineBody]], ScalarEncoding, tuple[ScalarEncoding, ...]]


class _Preparation:
    def __init__(self, planner: Planner, checkers: Checkers, capability: Capability[object, WordSource]) -> None:
        self.planner, self.checkers, self.capability = planner, checkers, capability
        self.cache = PlanCache()
        self.shared: dict[_Binding, _Choices[_Placement]] = {}
        self.providers: dict[_ProviderBinding, _Choices[_Placement]] = {}
        self.groups: dict[Ref[Snapshot[MachineBody]], _Choices[_Group]] = {}
        self.demands: dict[_Demand, _Choices[_Placement]] = {}
        self.ranks: dict[tuple[tuple[int, int] | None, tuple[int, ...]], _Rank] = {}
        self.identities: dict[object, int] = {}
        self.unproven = False
        self.reason = "No registered Encoded word factor adapter."

    def rank(
        self, evaluation: Evaluation, value: tuple[int, int] | None = None, parts: tuple[_Rank, ...] = ()
    ) -> _Rank:
        evaluation.consume(operations=1, bytes=24 + 8 * len(parts))
        if value is None and len(parts) == 1:
            return parts[0]
        key = value, tuple(id(p) for p in parts)
        result = self.ranks.get(key)
        if result is None:
            evaluation.consume(bytes=64)
            result = self.ranks[key] = _Rank(evaluation, value, parts)
        return result

    def identity(self, key: object, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1)
        result = self.identities.get(key)
        if result is None:
            evaluation.consume(bytes=32)
            result = self.identities[key] = len(self.identities) + 1
        return result

    def exclude(self, error: MissingImplementation | PreconditionError, evaluation: Evaluation) -> None:
        error.raise_if_cleanup_failed()
        self.unproven |= isinstance(error, PreconditionError)
        self.reason = str(error)
        evaluation.record(Diagnostic("excluded-word-factor", str(error)))

    def leaf_routes(self, factor: WordFactor, evaluation: Evaluation) -> Iterator[_Group]:
        for candidates in self.planner.search(
            factor.source, EncodedIR, evaluation, cache=self.cache, checkers=self.checkers, stage=STAGE
        ):
            routes: list[_Route] = []
            for candidate in candidates:
                try:
                    if not candidate.executable or any(
                        b.inputs is not None or b.results is not None or b.observer is not None
                        for b in candidate.bindings
                    ):
                        raise MissingImplementation(
                            "Word steps require an explicit adapter for nonidentity correspondences."
                        )
                    candidate.verify(factor.source, self.checkers, evaluation)
                    snapshot = evaluation.snapshot(candidate.target)
                    if snapshot.body.observation != factor.schema.observation:
                        raise MissingImplementation("Factor lowering changed its observation or value representations.")
                    evaluation.consume(bytes=96 + 8 * len(candidate.steps))
                    identity = self.identity(
                        (factor.source.reference, tuple(step.contract.definition for step, _ in candidate.steps)),
                        evaluation,
                    )
                    routes.append(_Route(identity, candidate, snapshot))
                except (MissingImplementation, PreconditionError) as error:
                    self.exclude(error, evaluation)
            if routes:
                yield _Group(self.rank(evaluation, candidates[0].rank), tuple(routes))

    def route_groups(self, factor: WordFactor, evaluation: Evaluation) -> _Choices[_Group]:
        """Only leaves have registered route groups; compositions connect demanded boundaries."""
        key = factor.source.reference
        existing = self.groups.get(key)
        if existing is not None:
            return existing
        evaluation.consume(operations=1, bytes=128)
        result = _Choices.iterate(self.leaf_routes(factor, evaluation))
        self.groups[key] = result
        return result

    def lower_bound(self, factor: WordFactor) -> Request[_Rank | None]:
        """An optimistic rank over shared definitions, without querying unused providers."""

        def inspect(request: Evaluation) -> Generator[Request[object], object, _Rank | None]:
            owner = factor.provider
            if not isinstance(owner, ComposedWords):
                group = yield from self.route_groups(factor, request).at(0)
                return None if group is None else group.rank
            parts: list[_Rank] = []
            for child in owner.factors:
                rank = yield from self.lower_bound(child)
                if rank is None:
                    return None
                request.consume(operations=1, bytes=8)
                parts.append(rank)
            return self.rank(request, parts=tuple(parts))

        return Request((self, factor.source.reference, "lower-bound"), inspect)

    def conditions(
        self, owner: ComposedWords, inputs: ScalarEncoding, outputs: tuple[ScalarEncoding, ...], evaluation: Evaluation
    ) -> tuple[ScalarEncoding, ...]:
        if owner.input_format is not None and inputs.format(INDEX_WORD_INPUT) != owner.input_format:
            raise MissingImplementation("Word lowering changed a composition's declared input interpretation.")
        constraint = owner.output_constraint
        evaluation.consume(operations=1 + len(outputs))
        if constraint is not None and constraint not in outputs:
            evaluation.consume(bytes=8 * (1 + len(outputs)))
            return (*outputs, constraint)
        return outputs

    def candidates(
        self, factor: WordFactor, inputs: ScalarEncoding, outputs: tuple[ScalarEncoding, ...], evaluation: Evaluation
    ) -> _Choices[_Placement]:
        """Yield new boundaries or rank improvements, never Cartesian products of route ranks.

        With an identical incoming condition, only the best prefix for an
        outgoing encoding can improve a suffix. Tied definitions are inspected
        separately for ambiguity after choosing the complete best rank.
        """
        owner = factor.provider
        if isinstance(owner, ComposedWords):
            outputs = self.conditions(owner, inputs, outputs, evaluation)
        key = factor.source.reference, inputs, outputs
        existing = self.demands.get(key)
        if existing is not None:
            return existing
        evaluation.consume(operations=1, bytes=128)
        if isinstance(owner, ComposedWords):
            result = self.connected(owner, inputs, outputs, evaluation)
        else:
            groups = self.route_groups(factor, evaluation)
            index = offset = 0
            seen: set[ScalarEncoding] = set()

            def advance(request: Evaluation) -> Generator[Request[object], object, _Placement | None]:
                nonlocal index, offset
                while (group := (yield from groups.at(index))) is not None:
                    choices = self.placements(group, inputs, outputs, request)
                    part = yield from choices.at(offset)
                    if part is None:
                        index += 1
                        offset = 0
                        continue
                    offset += 1
                    request.consume(operations=1)
                    if part.outputs in seen:
                        continue
                    request.consume(bytes=16)
                    seen.add(part.outputs)
                    return part
                return None

            result = _Choices(advance)
        self.demands[key] = result
        return result

    def variations(self, group: _Group, selected: _Placement) -> Request[bool]:
        """Could this group contain a different lowering route, before testing its providers?"""

        def inspect(request: Evaluation) -> Generator[Request[object], object, bool]:
            for route in group.routes:
                request.consume(operations=1)
                if route.identity != selected.identity:
                    return True
            for part, previous in zip(group.factors, selected.factors, strict=True):
                request.consume(operations=1)
                if (yield self.variations(part, previous)):
                    return True
            return False

        return Request((self, group, selected, "variations"), inspect)

    def provider_choices(
        self,
        route: _Route,
        group: _Group,
        inputs: ScalarEncoding,
        outputs: tuple[ScalarEncoding, ...],
        evaluation: Evaluation,
    ) -> _Choices[_Placement]:
        key = route, inputs, outputs
        existing = self.providers.get(key)
        if existing is not None:
            return existing
        evaluation.consume(operations=1, bytes=96)

        def compatible(provider: WordSource, request: Evaluation) -> None:
            require_range(inputs, provider.input_encoding, request)
            for output in outputs:
                require_range(provider.output_encoding, output, request)

        def candidates() -> Iterator[_Placement]:
            seen: set[ScalarEncoding] = set()
            try:
                for provider in source_candidates(route.snapshot, self.capability, evaluation, compatible):
                    evaluation.consume(operations=1)
                    if provider.output_encoding in seen:
                        continue
                    evaluation.consume(bytes=96)
                    seen.add(provider.output_encoding)
                    yield _Placement(
                        route.snapshot,
                        provider.input_encoding,
                        provider.output_encoding,
                        route.identity,
                        group,
                        route=route.candidate,
                    )
            except (MissingImplementation, PreconditionError) as error:
                self.exclude(error, evaluation)

        result = self.providers[key] = _Choices.iterate(candidates())
        return result

    def placements(
        self,
        group: _Group,
        inputs: ScalarEncoding,
        outputs: tuple[ScalarEncoding, ...],
        evaluation: Evaluation,
        *,
        selected: _Placement | None = None,
        require_difference: bool = False,
    ) -> _Choices[_Placement]:
        owner = group.owner
        if owner is not None:
            outputs = self.conditions(owner, inputs, outputs, evaluation)
        key = group, inputs, outputs, selected, require_difference
        existing = self.shared.get(key)
        if existing is not None:
            return existing
        evaluation.consume(operations=1, bytes=128)
        if owner is None:
            index = offset = 0
            seen: set[tuple[ScalarEncoding, bool]] = set()

            def advance(request: Evaluation) -> Generator[Request[object], object, _Placement | None]:
                nonlocal index, offset
                while index < len(group.routes):
                    request.consume(operations=1)
                    route = group.routes[index]
                    different = selected is not None and route.identity != selected.identity
                    if require_difference and not different:
                        # Another provider for the same lowering cannot establish ambiguity.
                        index += 1
                        offset = 0
                        continue
                    choices = self.provider_choices(route, group, inputs, outputs, request)
                    part = yield from choices.at(offset)
                    if part is None:
                        index += 1
                        offset = 0
                        continue
                    offset += 1
                    boundary = part.outputs, different
                    if boundary in seen:
                        continue
                    request.consume(bytes=96)
                    seen.add(boundary)
                    return replace(part, different=different)
                return None

            result = _Choices(advance)
        else:
            result = self.connected(owner, inputs, outputs, evaluation, group, selected, require_difference)
        self.shared[key] = result
        return result

    def connected(
        self,
        owner: ComposedWords,
        inputs: ScalarEncoding,
        outputs: tuple[ScalarEncoding, ...],
        evaluation: Evaluation,
        group: _Group | None = None,
        previous: _Placement | None = None,
        require_difference: bool = False,
    ) -> _Choices[_Placement]:
        count = len(owner.factors)
        evaluation.consume(bytes=128 + 24 * count)
        offsets = [0] * count
        selected: list[_Placement] = []
        failed: set[tuple[int, ScalarEncoding, bool]] = set()
        seen: dict[tuple[ScalarEncoding, bool], _Rank] = {}
        prefixes: dict[tuple[int, ScalarEncoding], _Rank] = {}
        later: list[bool] | None = None
        index = 0

        def advance(request: Evaluation) -> Generator[Request[object], object, _Placement | None]:
            nonlocal index, later
            if later is None:
                request.consume(bytes=8 * (1 + count))
                later = [False] * (1 + count)
                if previous is not None:
                    assert group is not None
                    for i in range(count - 1, -1, -1):
                        changed = yield from self.variations(group.factors[i], previous.factors[i])
                        later[i] = changed or later[i + 1]
                if require_difference and not later[0]:
                    return None
            if index == count:
                index -= 1
                selected.pop()
                offsets[index] += 1
            while index >= 0:
                request.consume(operations=1 + len(selected))
                required = selected[-1].outputs if selected else inputs
                different = any(part.different for part in selected)
                needed = require_difference and not different
                # Equal boundaries share suffix work, but an earlier route
                # change must survive when looking for a distinct complete path.
                boundary = index, required, different
                part: _Placement | None = None
                dominated = False
                if group is None and offsets[index] == 0:
                    prefix = self.rank(request, parts=tuple(p.group.rank for p in selected))
                    earlier = prefixes.get((index, required))
                    dominated = earlier is not None and earlier.compare(prefix) <= 0
                    if not dominated:
                        request.consume(bytes=32)
                        prefixes[index, required] = prefix
                if not dominated and (group is None or boundary not in failed):
                    try:
                        last = index + 1 == count
                        choices = (
                            self.candidates(owner.factors[index], required, outputs if last else (), request)
                            if group is None
                            else self.placements(
                                group.factors[index],
                                required,
                                outputs if last else (),
                                request,
                                selected=None if previous is None else previous.factors[index],
                                require_difference=needed and not later[index + 1],
                            )
                        )
                        part = yield from choices.at(offsets[index])
                    except (MissingImplementation, PreconditionError) as error:
                        self.exclude(error, request)
                if part is None:
                    if group is not None:
                        request.consume(bytes=32)
                        failed.add(boundary)
                    index -= 1
                    if index >= 0:
                        selected.pop()
                        offsets[index] += 1
                    continue
                request.consume(bytes=8)
                selected.append(part)
                index += 1
                if index == count:
                    output = part.outputs
                    different |= part.different
                    assert different or not require_difference
                    completed = output, different
                    rank = (
                        group.rank
                        if group is not None
                        else self.rank(request, parts=tuple(p.group.rank for p in selected))
                    )
                    earlier = seen.get(completed)
                    if earlier is not None and earlier.compare(rank) <= 0:
                        index -= 1
                        selected.pop()
                        offsets[index] += 1
                        continue
                    request.consume(bytes=192 + 24 * len(selected))
                    seen[completed] = rank
                    body = EncodedBody(
                        STORAGE.publish(
                            (pipeline_schema(owner.schema.input, output.domain), output.domain),
                            WordPipeline(tuple(p.snapshot for p in selected)),
                        )
                    )
                    body.storage.observe(request)
                    snapshot = request.snapshot(EncodedIR.from_body(body, evaluation=request))
                    identity = self.identity(tuple(p.identity for p in selected), request)
                    selected_group = group or _Group(rank, owner=owner, factors=tuple(p.group for p in selected))
                    return _Placement(
                        snapshot,
                        selected[0].inputs,
                        output,
                        identity,
                        selected_group,
                        different,
                        factors=tuple(selected),
                    )
                offsets[index] = 0
            return None

        return _Choices(advance)

    def select(
        self, factor: WordFactor, inputs: ScalarEncoding, outputs: tuple[ScalarEncoding, ...], evaluation: Evaluation
    ) -> _Placement:
        bound = evaluation.resolve(self.lower_bound(factor))
        choices = self.candidates(factor, inputs, outputs, evaluation)
        result: _Placement | None = None
        index = 0
        while (candidate := evaluation.resolve(choices.at(index))) is not None:
            index += 1
            if result is None or candidate.group.rank < result.group.rank:
                result = candidate
            if bound is not None and result.group.rank == bound:
                break
        if result is not None:
            # Look for one different route at the complete selected rank, not
            # every provider assignment or every combination of worse ranks.
            alternate = evaluation.resolve(
                self.placements(
                    result.group,
                    inputs,
                    outputs,
                    evaluation,
                    selected=result,
                    require_difference=True,
                ).at(0)
            )
            if alternate is not None:
                raise ContractError("Ambiguous compatible word factor lowering routes.")
            return result
        failure = PreconditionError if self.unproven else MissingImplementation
        raise failure("No compatible Encoded word factor adapters: " + self.reason)


def supports(source: MachineIR) -> bool:
    return source.schema.terminal == PIPELINE_FINAL


def lower(
    source: MachineIR,
    *,
    planner: Planner,
    checkers: Checkers,
    capability: Capability[object, WordSource] = WORD_STEPS,
    input_encoding: ScalarEncoding | None = None,
) -> EncodedIR:
    """Prepare a reusable pipeline for the whole input universe, or an explicit input condition.

    A narrower condition belongs to this adapter invocation. It never narrows the
    semantic source or treats an empty/prefix query as a full streaming contract.
    """
    if not supports(source):
        raise MissingImplementation("Expected Machine word composition semantics.")
    capability = planner.providers.extend(STAGE, capability)
    if input_encoding is not None and input_encoding.domain != source.schema.input:
        raise ContractError("Word lowering input condition belongs to a different domain.")
    schema = pipeline_schema(source.schema.input, symbols_of(source.schema.output))

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        relation = evaluation.snapshot(source).body.relation
        if not isinstance(relation, ComposedWords):
            raise MissingImplementation("No lowering for this word pipeline representation.")
        required = input_encoding if input_encoding is not None else input_universe(relation)
        if required is None:
            raise MissingImplementation(
                "Word lowering needs the complete input universe or an explicit input condition."
            )
        preparation = _Preparation(planner, checkers, capability)
        result = preparation.select(WordFactor(source, relation), required, (relation.output_encoding,), evaluation)
        result.record(evaluation)
        return result.snapshot

    return EncodedIR.plan(source, CONTRACT, execute, schema=schema, layout=LAYOUT)
