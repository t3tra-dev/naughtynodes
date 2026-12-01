"""Demand Boolean intersection; exhaustive construction is a separate consumer of the same view."""

from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import cast
from uuid import UUID, uuid4

from naughtynodes._native import AcceptorStorage
from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import close_all, closing
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    Undefined,
)
from naughtynodes.foundation.evaluation import IRHandle, Ref, Request, ResourceBudget
from naughtynodes.foundation.registry import PureFunction
from naughtynodes.machine.labels import (
    FINITE_BUILDER,
    FINITE_SOURCE,
    BooleanBuilder,
    BooleanCursor,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    LabelSource,
    enumerate_reachable,
    open_boolean,
    validate_boolean_source,
)
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR, validate_snapshot
from naughtynodes.properties import (
    Acyclic,
    Checker,
    Checkers,
    Derivation,
    Derive,
    Deterministic,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Premise,
    Scope,
    Terminating,
)
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class _Factor[P]:
    source: MachineIR
    provider: BooleanSource[P]


@dataclass(frozen=True, slots=True)
class _OpenProduct[P]:
    owner: "LabelProduct[P]"

    def __call__(self, evaluation: Evaluation) -> "ProductCursor[P]":
        return ProductCursor(self.owner, evaluation)


@dataclass(frozen=True, slots=True)
class LabelProduct[P]:
    schema: MachineSchema
    definition: DefinitionKey
    left: _Factor[P]
    right: _Factor[P]
    builder: BooleanBuilder[P] | None
    witness: PureFunction[[P, Evaluation], object] | None
    identity: UUID = field(default_factory=uuid4, compare=False)

    def leaves(self, evaluation: Evaluation) -> tuple[_Factor[P], ...]:
        # Boolean intersection is idempotent: repeated occurrences of the same
        # snapshot need only one config. Neither definitions nor state tuples
        # recursively expand a shared product DAG.
        BOOLEAN.require(IDEMPOTENT_ADD)
        pending = [self.left, self.right]
        seen: set[UUID] = set()
        leaves: list[_Factor[P]] = []
        while pending:
            evaluation.consume(operations=1)
            factor = pending.pop()
            if not factor.provider.total:
                raise MissingImplementation(
                    "Boolean product requires total providers; partial observations need an adapter."
                )
            source = evaluation.resolve(factor.source.reference)
            if source.identity in seen:
                continue
            evaluation.consume(bytes=24)
            seen.add(source.identity)
            opener = factor.provider.open
            assert isinstance(opener, PureFunction)
            implementation = cast(PureFunction[[Evaluation], object], opener).function
            if isinstance(implementation, _OpenProduct):
                # Only the selected product provider authorizes flattening. A
                # wrapper or representation adapter remains an atomic factor.
                part = cast(_OpenProduct[P], implementation).owner
                pending.extend((part.left, part.right))
            else:
                evaluation.snapshot(factor.source)
                leaves.append(factor)
        return tuple(leaves)

    def observe(self, evaluation: Evaluation) -> None:
        self.leaves(evaluation)
        evaluation.observe(("predicate-product", self.identity), bytes=64)


def _total_query[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except Undefined as error:
            error.raise_if_cleanup_failed()
            message = f"A total Boolean provider became undefined: {error}"
            raise ContractError(message, diagnostic=error.diagnostic) from error

    return invoke


class ProductCursor[P]:
    """Request-local integer handles identify complete tuples of factor states."""

    initial = 0
    epsilon_free = True

    @_total_query
    def __init__(self, owner: LabelProduct[P], evaluation: Evaluation) -> None:
        self.owner, self.evaluation = owner, evaluation
        leaves = owner.leaves(evaluation)
        evaluation.consume(bytes=16 * len(leaves))
        self._closed = False
        self.factors: list[BooleanCursor[P]] = []
        self.configs: list[tuple[int, ...]] = []
        self.indices: dict[tuple[int, ...], int] = {}
        self.rows: dict[int, tuple[tuple[P, int], ...]] = {}
        try:
            for factor in leaves:
                self.factors.append(open_boolean(factor.provider, evaluation))
            self.algebra = self.factors[0].algebra
            if self.algebra.intersection is None or self.algebra.is_empty is None:
                raise MissingImplementation(
                    "Boolean product requires predicate intersection and emptiness capabilities."
                )
            self.intersection, self.is_empty = self.algebra.intersection, self.algebra.is_empty
            for factor, cursor in zip(leaves, self.factors, strict=True):
                validate_boolean_source(evaluation.resolve(factor.source.reference), cursor.algebra.domain)
                if cursor.algebra.domain != owner.schema.input:
                    raise ContractError("Predicate factors changed their input domain.")
                self.algebra.require_compatible(cursor.algebra)
                if type(cursor.initial) is not int or cursor.initial < 0:
                    raise ContractError("Boolean cursors need a nonnegative initial complete-config handle.")
                if not cursor.epsilon_free:
                    raise PreconditionError("Predicate product requires epsilon-free complete-config graphs.")
            evaluation.consume(bytes=64)
            self.intern(tuple(cursor.initial for cursor in self.factors))
        except BaseException as error:
            close_all((self,), evaluation, failure=error)
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        factors, self.factors = self.factors, []
        self.configs.clear()
        self.indices.clear()
        self.rows.clear()
        close_all(reversed(factors), self.evaluation)

    def _require_open(self) -> None:
        if self._closed:
            raise ContractError("Boolean product cursor is closed.")

    def intern(self, config: tuple[int, ...]) -> int:
        self._require_open()
        request = self.evaluation
        request.consume(operations=len(config))
        existing = self.indices.get(config)
        if existing is not None:
            return existing
        request.consume(states=1, bytes=64 + 8 * len(config))
        result = len(self.configs)
        self.configs.append(config)
        self.indices[config] = result
        return result

    @_total_query
    def accepting(self, state: int) -> bool:
        self._require_open()
        for q, cursor in zip(self.configs[state], self.factors, strict=True):
            self.evaluation.consume(operations=1)
            accepted = cursor.accepting(q)
            if type(accepted) is not bool:
                raise ContractError("Boolean cursor acceptance must be a Boolean decision.")
            if not accepted:
                return False
        return True

    @_total_query
    def successors(self, state: int) -> tuple[tuple[P, int], ...]:
        self._require_open()
        if state in self.rows:
            return self.rows[state]
        request = self.evaluation
        request.consume(bytes=32)
        partial: list[tuple[P, tuple[int, ...]]] = [(self.algebra.universe, ())]
        for q, cursor in zip(self.configs[state], self.factors, strict=True):
            following: list[tuple[P, tuple[int, ...]]] = []
            arcs = cursor.successors(q)
            for guard, config in partial:
                for label, target in arcs:
                    request.consume(operations=1)
                    cursor.algebra.validate(label)
                    if type(target) is not int or target < 0:
                        raise ContractError("Boolean successors must name complete-config handles.")
                    intersection = self.intersection(guard, label, request)
                    self.algebra.validate(intersection)
                    if not self.is_empty(intersection, request):
                        request.consume(bytes=32 + 8 * (len(config) + 1))
                        following.append((intersection, (*config, target)))
            partial = following
            if not partial:
                break
        row: list[tuple[P, int]] = []
        for guard, config in partial:
            target = self.intern(config)
            request.consume(transitions=1, bytes=24)
            row.append((guard, target))
        request.consume(bytes=8 * len(row))
        self.rows[state] = tuple(row)
        return self.rows[state]

    def run(self, word: tuple[int, ...]) -> bool:
        self._require_open()
        matches = self.algebra.matches
        if matches is None:
            raise MissingImplementation("Predicate execution requires a budgeted membership operation.")
        request = self.evaluation
        for position, value in enumerate(word):
            if not matches(self.algebra.universe, value, request):
                message = "Predicate input is outside its domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        request.consume(bytes=32)
        states = {0}
        for value in word:
            following: set[int] = set()
            for state in states:
                for guard, target in self.successors(state):
                    if matches(guard, value, request):
                        request.consume(bytes=8, operations=1)
                        following.add(target)
            states = following
            if not states:
                return False
        return any(self.accepting(state) for state in states)


def _enumerate[P](owner: LabelProduct[P], evaluation: Evaluation) -> tuple[LabelGraph[P], frozenset[int]]:
    """Share a completed reachable closure; availability alone never proves finiteness."""

    def read(request: Evaluation) -> Generator[Request[object], object, tuple[LabelGraph[P], frozenset[int]]]:
        yield from ()
        # An unknown configuration space needs a finite exploration allowance.
        # An explicit request limit takes precedence; an unlimited request uses
        # a bounded probe, never an unbounded attempt to decide finiteness.
        budget = ResourceBudget(max_operations=100_000) if request.remaining == ResourceBudget() else ResourceBudget()
        request.record(
            Diagnostic(
                "reachable-exploration",
                "Explore the product's complete configurations; publish only after closure.",
                (("default_operations", str(budget.max_operations)),),
            )
        )
        with request.allowance(budget), closing(ProductCursor(owner, request), request) as cursor:
            return enumerate_reachable(cursor, request)

    return evaluation.resolve(Request((_enumerate, owner.identity), read))


def make_product[P](
    left: Snapshot[MachineBody],
    right: Snapshot[MachineBody],
    capability: Capability[object, BooleanSource[P]],
    evaluation: Evaluation,
    *,
    builder: Capability[object, BooleanBuilder[P]] | None = None,
) -> MachineBody:
    def handle(source: Snapshot[MachineBody]) -> MachineIR:
        return MachineIR(
            Ref.ready(
                source.context, STAGE, source, lambda s: validate_snapshot(s, source.context, source.body.schema)
            ),
            source.body.schema,
        )

    def select_left(lhs: BooleanSource[P], request: Evaluation) -> MachineBody:
        def select_right(rhs: BooleanSource[P], request: Evaluation) -> MachineBody:
            relation = LabelProduct(
                acceptor_schema(left.body.schema.input),
                capability.definition,
                _Factor(handle(left), lhs),
                _Factor(handle(right), rhs),
                None,
                cast(PureFunction[[P, Evaluation], object] | None, lhs.witness),
            )
            # Verify both selected providers without expanding product successors.
            # Retain these exact providers in the view published after selection.
            with closing(ProductCursor(relation, request), request) as cursor:
                if builder is not None:

                    def compatible(candidate: BooleanBuilder[P], evaluation: Evaluation) -> BooleanBuilder[P]:
                        candidate.require(cursor.algebra, evaluation)
                        return candidate

                    try:
                        construction = builder.prepare(left, request, compatible)
                    except (MissingImplementation, PreconditionError) as error:
                        error.raise_if_cleanup_failed()
                        request.record(Diagnostic("unavailable-product-builder", str(error)))
                    else:
                        relation = replace(relation, builder=construction)
            return MachineBody(relation.schema, relation)

        return capability.prepare(right, request, select_right)

    return capability.prepare(left, evaluation, select_left)


def prepare_product[P](
    left: Snapshot[MachineBody],
    right: Snapshot[MachineBody],
    capability: Capability[object, BooleanSource[P]],
    evaluation: Evaluation,
    *,
    builder: Capability[object, BooleanBuilder[P]] | None = None,
) -> MachineBody:
    """Check input capabilities before selection and share the unpublished view with execution."""

    def prepare(request: Evaluation) -> Generator[Request[object], object, MachineBody]:
        yield from ()
        return make_product(left, right, capability, request, builder=builder)

    key = (prepare_product, left.identity, right.identity, id(capability), id(builder))
    return evaluation.resolve(Request(key, prepare))


def product_source[P](
    snapshot: Snapshot[object],
    capability: Capability[object, BooleanSource[P]],
) -> BooleanSource[P] | None:
    if not isinstance(snapshot.body, MachineBody):
        return None
    candidate = snapshot.body.relation
    if not isinstance(candidate, LabelProduct):
        return None
    relation = cast(LabelProduct[P], candidate)
    if relation.definition != capability.definition:
        return None
    return BooleanSource(_OpenProduct(relation), relation.witness, total=True)


def product_enumeration[P](
    snapshot: Snapshot[object], capability: Capability[object, BooleanSource[P]]
) -> BooleanEnumeration[P] | None:
    if not isinstance(snapshot.body, MachineBody):
        return None
    candidate = snapshot.body.relation
    if not isinstance(candidate, LabelProduct) or candidate.definition != capability.definition:
        return None
    relation = cast(LabelProduct[P], candidate)
    return BooleanEnumeration(lambda e: _enumerate(relation, e))


def product_builder[P](
    snapshot: Snapshot[object], capability: Capability[object, BooleanSource[P]]
) -> BooleanBuilder[P] | None:
    if not isinstance(snapshot.body, MachineBody):
        return None
    candidate = snapshot.body.relation
    if not isinstance(candidate, LabelProduct) or candidate.definition != capability.definition:
        return None
    relation = cast(LabelProduct[P], candidate)
    return relation.builder


def install_acceptance(registry: Kernels[MachineBody, tuple[int, ...], bool]) -> None:
    def run(snapshot: Snapshot[MachineBody], word: tuple[int, ...], request: Evaluation) -> bool:
        relation = cast(LabelProduct[object], snapshot.body.relation)
        with closing(ProductCursor(relation, request), request) as cursor:
            return cursor.run(word)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.predicates", "product-acceptance"),
            lambda s: isinstance(s.body.relation, LabelProduct),
            run,
        )
    )


@dataclass(frozen=True, slots=True)
class _ProductLabels[P]:
    owner: LabelProduct[P]

    def graph(self, evaluation: Evaluation) -> LabelGraph[P]:
        graph, _finals = _enumerate(self.owner, evaluation)
        return graph


def _product_correspondence(
    sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
) -> bool:
    if len(sources) != 2 or not isinstance(target.body, MachineBody):
        return False
    relation = target.body.relation
    if not isinstance(relation, LabelProduct) or target.body.schema != acceptor_schema(target.body.schema.input):
        return False
    product = cast(LabelProduct[object], relation)
    for source, factor in zip(sources, (product.left, product.right), strict=True):
        evaluation.consume(operations=1)
        if source.identity != evaluation.resolve(factor.source.reference).identity or (
            not isinstance(source.body, MachineBody) or source.body.observation != target.body.observation
        ):
            return False
    return True


def install_product_checkers(
    registry: Checkers,
    *,
    trusted: bool = False,
    priority: int = 1,
) -> None:
    """Same-scope input proofs establish properties of this exact conjunction.

    A failed premise is inconclusive; the registry may still use label analysis.
    The retained factors, not an analysis cache or a schema claim, bind the rule.
    """
    for property_ in (
        p.within(scope)
        for p in (Deterministic, EpsilonFree, Acyclic, Terminating, FiniteControl, FiniteConfigurations)
        for scope in Scope
    ):
        definition = DefinitionKey(
            "naughtynodes.predicates", f"product-{property_.definition.name}.{property_.scope.name}"
        )
        if registry.contains(definition):
            continue
        registry.register_derivation(
            Derivation(
                definition,
                property_,
                STAGE,
                (
                    Premise(STAGE, (property_,)),
                    Premise(STAGE, (property_,)),
                ),
                _product_correspondence,
            ),
            trusted=trusted,
        )

        def inspect(
            snapshot: Snapshot[object], evaluation: Evaluation, definition: DefinitionKey = definition
        ) -> Derive:
            assert isinstance(snapshot.body, MachineBody)
            evaluation.consume(operations=1, bytes=32)
            relation = cast(LabelProduct[object], snapshot.body.relation)
            target = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, (relation.left.source, relation.right.source), target)

        registry.register(
            Checker(
                definition,
                property_,
                STAGE,
                inspect,
                supports=lambda s: isinstance(s.body, MachineBody) and isinstance(s.body.relation, LabelProduct),
                priority=priority,
            ),
            trusted=trusted,
        )


def product_labels[P](
    snapshot: Snapshot[object], capability: Capability[object, BooleanSource[P]]
) -> LabelSource[P] | None:
    if isinstance(snapshot.body, MachineBody):
        relation = snapshot.body.relation
        if isinstance(relation, LabelProduct) and relation.definition == capability.definition:
            return _ProductLabels(cast(LabelProduct[P], relation))
    return None


def finite_product(snapshot: Snapshot[object]) -> bool:
    if not isinstance(snapshot.body, MachineBody):
        return False
    relation = snapshot.body.relation
    return isinstance(relation, LabelProduct) and relation.definition == FINITE_SOURCE.definition


def materialize_finite(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> AcceptorStorage:
    source = product_enumeration(snapshot, FINITE_SOURCE)
    if source is None:
        raise MissingImplementation("Native tables require finite-symbol product construction.")
    graph, finals = source.read(evaluation)
    result = FINITE_BUILDER.require(snapshot).publish(graph, finals, evaluation).body.relation
    if not isinstance(result, FiniteRelation) or not isinstance(result.storage, AcceptorStorage):
        raise ContractError("Finite product builder did not publish finite native storage.")
    return result.storage
