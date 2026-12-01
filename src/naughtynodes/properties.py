"""Property contracts, evidence, and trusted checker dispatch, independent of IR representations."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Generator, Hashable, KeysView, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from functools import cache
from typing import Protocol, cast, final, runtime_checkable
from uuid import UUID

from naughtynodes.foundation.capabilities import Capability, validate_capabilities
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import (
    Call,
    Evaluation,
    IRFacade,
    IRHandle,
    LoweringContract,
    Obligation,
    OperationContract,
    OptimizationContract,
    Ref,
    Request,
    ResourceBudget,
    Subject,
    validate_mapping,
)
from naughtynodes.foundation.ir import AttributeKey, Attributes, Snapshot, SnapshotRecords, Stage, attribute_key
from naughtynodes.foundation.registry import DefinitionKey, Registry
from naughtynodes.foundation.semantics import Observation, SemanticMapping, observation_of
from naughtynodes.foundation.storage import observe_immutable, require_immutable

__all__ = [
    "Accessible",
    "Accessibility",
    "Acyclic",
    "Acyclicity",
    "Analysis",
    "Assessment",
    "CheckResult",
    "Checker",
    "Certificate",
    "CertificateVerifier",
    "Checkers",
    "Coaccessible",
    "Coaccessibility",
    "Complete",
    "Completeness",
    "Derivation",
    "Derive",
    "Determinism",
    "Deterministic",
    "Enumerable",
    "Enumerability",
    "EpsilonFree",
    "EpsilonFreeTag",
    "Evidence",
    "EvidenceSource",
    "FiniteConfigurations",
    "FiniteControl",
    "FiniteAlphabet",
    "FiniteAlphabetTag",
    "Functional",
    "Unambiguous",
    "Passes",
    "Premise",
    "Property",
    "Proven",
    "Refuted",
    "Scope",
    "Sequential",
    "Sequentiality",
    "Terminating",
    "Termination",
    "Transformation",
    "Unknown",
    "UnknownCause",
    "Verdict",
    "check",
    "default_checkers",
    "require",
]


class Scope(Enum):
    ALL_CONFIGS = auto()
    REACHABLE = auto()


@dataclass(frozen=True, slots=True)
class Property[P]:
    definition: DefinitionKey
    tag: type[P]
    dependencies: frozenset[DefinitionKey] | None = None
    scope: Scope = field(default=Scope.ALL_CONFIGS, kw_only=True)
    parameters: Attributes = field(default=(), kw_only=True, compare=False)
    parameters_key: AttributeKey = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters_key", attribute_key(self.parameters))
        if self.dependencies is not None and type(self.dependencies) is not frozenset:
            raise ContractError("Property dependencies must be immutable or unspecified.")
        if len({key for key, _ in self.parameters}) != len(self.parameters):
            raise ContractError("Property parameters must have unique names.")

    def within(self, scope: Scope) -> Property[P]:
        return replace(self, scope=scope)


def _validate_property(property_: Property[object]) -> None:
    if (
        type(property_) is not Property
        or type(property_.definition) is not DefinitionKey
        or not isinstance(cast(object, property_.tag), type)
        or type(property_.scope) is not Scope
        or (
            property_.dependencies is not None
            and (
                type(property_.dependencies) is not frozenset
                or any(type(key) is not DefinitionKey for key in property_.dependencies)
            )
        )
    ):
        raise ContractError("Evidence requires standard Property data with an exact definition and scope.")


class Determinism:
    """Type-level marker for the determinism property."""


Deterministic = Property(DefinitionKey("naughtynodes", "deterministic"), Determinism)


class EpsilonFreeTag:
    """No input-epsilon edge exists in the scoped transition relation.

    Empty input acceptance, output words and terminal results are independent.
    Zero-weight edges still belong to an explicitly stored relation. Neither
    determinism, finiteness nor an enumeration procedure follows from this fact.
    """


EpsilonFree = Property(DefinitionKey("naughtynodes", "epsilon-free"), EpsilonFreeTag)


class Acyclicity:
    """The scoped complete-configuration transition graph has no directed cycle.

    Input-consuming and epsilon transitions both count. This does not assert
    finite configurations or termination of arbitrary transition procedures.
    """


class Accessibility:
    """Every control location in scope is reachable from an initial configuration.

    Enumerating reachable configurations does not cover all control locations.
    A control projection that forgets feasibility cannot establish this claim.
    """


class Coaccessibility:
    """Every control location in scope has a finite continuation to a final location.

    The model must bind final locations to its finite-run acceptance semantics;
    a terminal instruction or an omega-acceptance set is not sufficient.
    """


Acyclic = Property(DefinitionKey("naughtynodes", "acyclic"), Acyclicity)
Accessible = Property(DefinitionKey("naughtynodes", "accessible"), Accessibility)
Coaccessible = Property(DefinitionKey("naughtynodes", "coaccessible"), Coaccessibility)


class Completeness:
    """Every config has at least one successor for every event."""


class FiniteControlTag:
    """There are finitely many control locations, irrespective of config values."""


class FiniteConfigurationsTag:
    """The set of complete configurations in this scope is finite; no enumeration is implied."""


Complete = Property(DefinitionKey("naughtynodes", "complete"), Completeness)
FiniteControl = Property(DefinitionKey("naughtynodes", "finite-control"), FiniteControlTag)
FiniteConfigurations = Property(DefinitionKey("naughtynodes", "finite-configs"), FiniteConfigurationsTag)


class Enumerability:
    """The scoped config graph has an effective enumeration.

    Complete configurations and guarded successor descriptions can be listed;
    guards may represent symbol sets without enumerating their members. This
    describes the transition graph, not output values or accepting runs. Every
    scoped configuration and successor must eventually be covered, but the
    enumeration need not finish. Finiteness, decidable predicate emptiness and
    the availability of any particular executable capability are separate.
    """


Enumerable = Property(DefinitionKey("naughtynodes", "enumerable"), Enumerability)


class FiniteAlphabetTag:
    """The complete semantic input domain is finite; no symbol enumeration is implied.

    A provider's supported subset and the labels present in a table are not the
    domain. Scope does not restrict this claim to symbols occurring on runs.
    """


FiniteAlphabet = Property(DefinitionKey("naughtynodes", "finite-alphabet"), FiniteAlphabetTag)


class Termination:
    """Every transition run on each finite input is finite, from the scoped configs.

    This is strong termination of abstract finite-word runs, including rejecting
    branches. It is not termination of a kernel, enumeration or user callback.
    Input-consuming cycles are permitted; an indefinitely enabled epsilon run
    refutes the claim even when a Boolean interpreter can deduplicate that run.
    """


Terminating = Property(DefinitionKey("naughtynodes", "terminating"), Termination)


class Functionality:
    """Each input word has at most one output word in the observation's support."""


class Unambiguity:
    """Each input word has at most one accepting sequence of edge and terminal choices."""


Functional = Property(DefinitionKey("naughtynodes", "functional"), Functionality, scope=Scope.REACHABLE)
Unambiguous = Property(DefinitionKey("naughtynodes", "unambiguous"), Unambiguity, scope=Scope.REACHABLE)


class Sequentiality:
    """The partial word function has a finite subsequential realization.

    The chosen form has one initial state, consumes one input symbol per edge,
    makes at most one transition per state/symbol, emits finite words and permits
    one terminal output word per state. Rejection differs from empty output.
    This is realizability of the observation, not the present representation's
    determinism, finite config space or path unambiguity. Weights are not erased.
    """


Sequential = Property(DefinitionKey("naughtynodes", "sequential"), Sequentiality, scope=Scope.REACHABLE)


@final
@dataclass(frozen=True, slots=True, init=False)
class Evidence[P]:
    subject: UUID
    property: Property[P]
    checker: DefinitionKey
    assumptions: tuple[DefinitionKey, ...]
    premises: tuple[UUID, ...]
    observation: Observation | None

    def __init__(self) -> None:
        raise ContractError("Evidence is issued by a trusted checker, not constructed directly.")

    def __init_subclass__(cls) -> None:
        raise ContractError("Evidence is an issued value; register a checker or derivation instead.")

    def verify(self, snapshot: Snapshot[object], property_: Property[object]) -> None:
        """Validate an exact binding; immutable proofs are covariant in their property tag."""
        _validate_property(property_)
        if (
            self.subject != snapshot.identity
            or self.property.tag is not property_.tag
            or self.property != property_
            or self.observation != observation_of(snapshot.body)
        ):
            raise ContractError("Evidence does not apply to this snapshot and property.")


@dataclass(frozen=True, slots=True)
class Proven[P]:
    evidence: Evidence[P]


def _bound_proof[P](proof: Proven[object], snapshot: Snapshot[object], property_: Property[P]) -> Proven[P]:
    """Restore a cache's erased tag only after checking the exact snapshot and property."""
    proof.evidence.verify(snapshot, property_)
    return cast(Proven[P], proof)


# Issued facts from completed, trusted preservation are construction metadata,
# not an analysis cache. The values retain no reference to their target snapshot.
_preserved = SnapshotRecords[dict[Property[object], Proven[object]]]()


def _preserved_proof[P](snapshot: Snapshot[object], property_: Property[P]) -> Proven[P] | None:
    facts = _preserved.get(snapshot)
    proof = None if facts is None else facts.get(property_)
    return None if proof is None else _bound_proof(proof, snapshot, property_)


@runtime_checkable
class EvidenceSource(Protocol):
    """A view explicitly carries proofs adopted by its caller, not new IR semantics."""

    @property
    def proofs(self) -> tuple[Evidence[object], ...]: ...


def _view_proofs(subject: object) -> tuple[Evidence[object], ...]:
    if not isinstance(subject, EvidenceSource):
        return ()
    proofs = subject.proofs
    if type(proofs) is not tuple or any(type(proof) is not Evidence for proof in proofs):
        raise ContractError("Evidence views must retain an immutable tuple of issued proofs.")
    return proofs


type _EvidenceFacts = dict[UUID, dict[Property[object], Proven[object]]]


def _evidence_facts(evaluation: Evaluation) -> Generator[Request[object], object, _EvidenceFacts]:
    yield from ()
    evaluation.consume(bytes=64)
    return {}


@dataclass(frozen=True, slots=True)
class Refuted[P]:
    property: Property[P]
    reason: str
    counterexample: object = None
    subject: UUID = field(kw_only=True)
    observation: Observation | None = field(kw_only=True)

    def verify(self, snapshot: Snapshot[object], property_: Property[object]) -> None:
        if (
            self.subject != snapshot.identity
            or self.property != property_
            or self.observation != observation_of(snapshot.body)
        ):
            raise ContractError("Refutation does not apply to this snapshot and property.")


class UnknownCause(Enum):
    """Operational classification, independent of extension-defined diagnostic codes."""

    INCONCLUSIVE = auto()
    UNSUPPORTED = auto()
    RESOURCE_LIMIT = auto()


@dataclass(frozen=True, slots=True)
class Unknown[P]:
    property: Property[P]
    reason: str
    diagnostic: Diagnostic | None = None
    cause: UnknownCause = field(default=UnknownCause.INCONCLUSIVE, kw_only=True)

    @staticmethod
    def from_error[T](property_: Property[T], error: MissingImplementation | ResourceLimit) -> Unknown[T]:
        error.raise_if_cleanup_failed()
        cause = UnknownCause.RESOURCE_LIMIT if isinstance(error, ResourceLimit) else UnknownCause.UNSUPPORTED
        return Unknown(property_, str(error), error.diagnostic, cause=cause)

    def raise_if_resource_limited(self) -> None:
        if self.cause is UnknownCause.RESOURCE_LIMIT:
            raise ResourceLimit(self.reason, diagnostic=self.diagnostic)


type CheckResult[P] = Proven[P] | Refuted[P] | Unknown[P]


def _validate_assumptions(assumptions: tuple[DefinitionKey, ...]) -> None:
    if type(assumptions) is not tuple or any(type(key) is not DefinitionKey for key in assumptions):
        raise ContractError("Evidence assumptions require an immutable tuple of definition keys.")


def _proven_for[P](
    snapshot: Snapshot[object],
    property_: Property[P],
    checker: DefinitionKey,
    assumptions: tuple[DefinitionKey, ...] = (),
    premises: tuple[UUID, ...] = (),
) -> Proven[P]:
    """Internal issuance boundary; the checker registry must establish trust first."""
    _validate_property(property_)
    _validate_assumptions(assumptions)
    if type(premises) is not tuple or any(type(subject) is not UUID for subject in premises):
        raise ContractError("Evidence premises require an immutable tuple of snapshot identities.")
    evidence = cast(Evidence[P], object.__new__(Evidence))
    object.__setattr__(evidence, "subject", snapshot.identity)
    object.__setattr__(evidence, "property", property_)
    object.__setattr__(evidence, "checker", checker)
    object.__setattr__(evidence, "assumptions", assumptions)
    object.__setattr__(evidence, "premises", premises)
    object.__setattr__(evidence, "observation", observation_of(snapshot.body))
    return Proven(evidence)


class Verdict(Enum):
    PROVEN = auto()
    REFUTED = auto()
    UNKNOWN = auto()


@dataclass(frozen=True, slots=True)
class Assessment:
    verdict: Verdict
    reason: str = ""
    counterexample: object = None
    assumptions: tuple[DefinitionKey, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        _validate_assumptions(self.assumptions)


@dataclass(frozen=True, slots=True)
class Derive:
    """A checker's explicit dependency on a registered, structurally validated derivation."""

    definition: DefinitionKey
    sources: tuple[Subject[object], ...]
    target: Subject[object]


@dataclass(frozen=True, slots=True)
class Checker[P]:
    definition: DefinitionKey
    property: Property[P]
    stage: Stage
    inspect: Callable[[Snapshot[object], Evaluation], Assessment | Proven[P] | Derive]
    supports: Callable[[Snapshot[object]], bool] = field(default=lambda _: True, kw_only=True)
    priority: int = field(default=0, kw_only=True)
    capabilities: tuple[Capability[object, object], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        validate_capabilities(self.capabilities)


@dataclass(frozen=True, slots=True)
class Certificate[P, C]:
    """An untrusted candidate, bound to an exact snapshot, observation, and property scope."""

    subject: UUID
    property: Property[P]
    observation: Observation | None
    payload: C


@dataclass(frozen=True, slots=True)
class CertificateVerifier[P, C]:
    definition: DefinitionKey
    property: Property[P]
    stage: Stage
    verify: Callable[[Snapshot[object], C, Evaluation], Assessment]


@dataclass(frozen=True, slots=True)
class Analysis[R]:
    """A reusable non-Boolean analysis; results must be immutable values."""

    definition: DefinitionKey
    stage: Stage
    compute: Callable[[Snapshot[object], Attributes, Evaluation], R | Generator[Request[object], object, R]]


@dataclass(frozen=True, slots=True)
class Premise:
    """Requirements and an optional observation transport for one derivation input."""

    stage: Stage
    properties: tuple[Property[object], ...]
    mapping: SemanticMapping | None = None

    def __post_init__(self) -> None:
        if type(self.properties) is not tuple or not self.properties:
            raise ContractError("A derivation input needs immutable, nonempty property requirements.")
        if self.mapping is not None and not self.mapping.requires <= {p.definition for p in self.properties}:
            raise ContractError("Observation preconditions must be bound to properties of the same input.")


@dataclass(frozen=True, slots=True)
class Derivation[P]:
    definition: DefinitionKey
    property: Property[P]
    stage: Stage
    premises: tuple[Premise, ...]
    validate: Callable[[tuple[Snapshot[object], ...], Snapshot[object], Evaluation], bool]
    repeated: bool = field(default=False, kw_only=True)


@dataclass(frozen=True, slots=True)
class _CallRule:
    operation: OperationContract
    definition: DefinitionKey
    priority: int
    repeated: bool

    def matches(self, contract: OperationContract) -> bool:
        if not self.repeated:
            return contract == self.operation
        return (
            bool(contract.inputs)
            and all(stage == self.operation.inputs[0] for stage in contract.inputs)
            and replace(self.operation, inputs=contract.inputs) == contract
        )


@dataclass(frozen=True, slots=True)
class Transformation[B]:
    contract: OptimizationContract
    run: Callable[[Snapshot[B], Evaluation], Snapshot[B]]
    requires: tuple[Property[object], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.contract), OptimizationContract) or not callable(self.run):
            raise ContractError("An optimization needs an optimization contract and an executable implementation.")
        if type(self.requires) is not tuple or any(
            not isinstance(cast(object, property_), Property) for property_ in self.requires
        ):
            raise ContractError("Optimization prerequisites require an immutable tuple of properties.")
        mapping = self.contract.semantic_mapping
        if mapping is None or not isinstance(cast(object, mapping), SemanticMapping):
            raise ContractError("An optimization requires an observation mapping.")
        if not mapping.requires <= {property_.definition for property_ in self.requires}:
            raise ContractError("Optimization semantic prerequisites must be bound to required properties.")


class _SnapshotCache[K: Hashable, V]:
    """Bounded analysis records indexed by their subject, with entry-level LRU eviction."""

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._entries: OrderedDict[tuple[UUID, K], V] = OrderedDict()
        self._subjects: dict[UUID, dict[K, V]] = {}

    def put(self, subject: UUID, key: K, value: V) -> None:
        if not self._limit:
            return
        entry = subject, key
        self._entries[entry] = value
        self._entries.move_to_end(entry)
        self._subjects.setdefault(subject, {})[key] = value
        while len(self._entries) > self._limit:
            (expired, old_key), _ = self._entries.popitem(last=False)
            records = self._subjects[expired]
            del records[old_key]
            if not records:
                del self._subjects[expired]

    def get(self, subject: UUID, key: K) -> V | None:
        entry = subject, key
        if entry not in self._entries:
            return None
        self._entries.move_to_end(entry)
        return self._entries[entry]

    def for_snapshot(self, subject: UUID) -> Mapping[K, V]:
        return self._subjects.get(subject, {})

    def keys(self) -> KeysView[tuple[UUID, K]]:
        return self._entries.keys()


class Checkers:
    """Trust is granted by the host at registration, not asserted by the checker."""

    def __init__(self, *, cache_size: int = 256) -> None:
        if cache_size < 0:
            raise ContractError("Analysis cache size cannot be negative.")
        self._verifiers: Registry[CertificateVerifier[object, object]] = Registry()
        self._trusted_verifiers: set[DefinitionKey] = set()
        self._definitions: Registry[Checker[object]] = Registry()
        self._routes: dict[tuple[Stage, Property[object]], list[DefinitionKey]] = {}
        self._trusted: set[DefinitionKey] = set()
        self._cache_size = cache_size
        self._cache = _SnapshotCache[tuple[DefinitionKey, Property[object]], CheckResult[object]](cache_size)
        self._analyses: dict[DefinitionKey, Analysis[object]] = {}
        self._results: OrderedDict[tuple[UUID, DefinitionKey, AttributeKey], object] = OrderedDict()
        self._derivations: Registry[Derivation[object]] = Registry()
        self._trusted_derivations: set[DefinitionKey] = set()
        self._derived = _SnapshotCache[Property[object], Proven[object]](cache_size)
        self._revision = 0
        self._inputs = Request((self, "adopted-evidence"), _evidence_facts)
        self._providers: dict[tuple[DefinitionKey, int, bool], list[Capability[object, object]]] = {}
        self._checker_families: dict[DefinitionKey, DefinitionKey] = {}
        self._call_rules: dict[tuple[DefinitionKey, Property[object]], list[_CallRule]] = {}
        self._call_rule_definitions: set[DefinitionKey] = set()

    def register_provider(
        self,
        family: DefinitionKey,
        capability: Capability[object, object],
        *,
        trusted: bool = False,
        priority: int = 0,
    ) -> DefinitionKey | None:
        """Allocate a stable analysis key for one implementation in a checker family.

        Installers iterate Capability.registrations and register their checkers
        with the same family. Ordered alternatives are tried for each requested
        property and scope, stopping at a conclusive result. A matching provider
        alone never excludes later alternatives. Existing callbacks/caches stay fixed.
        """
        if len(capability.registrations) != 1 or capability.registrations[0] is not capability:
            raise ContractError("Provider registration requires an individual capability registration.")
        providers = self._providers.setdefault((family, priority, trusted), [])
        if any(previous is capability for previous in providers):
            return None
        definition = family.derive(
            capability.definition,
            DefinitionKey("naughtynodes.provider", f"{priority}:{trusted}:{len(providers)}"),
        )
        providers.append(capability)
        return definition

    def adopt[P](
        self, subject: Subject[object] | Snapshot[object], evidence: Evidence[P], evaluation: Evaluation
    ) -> None:
        """Explicit host adoption for this request only; no registry cache retention is required."""
        snapshot = subject if isinstance(subject, Snapshot) else evaluation.snapshot(subject)
        if type(evidence) is not Evidence:
            raise ContractError("Adoption requires issued Evidence.")
        evidence.verify(snapshot, evidence.property)
        inputs = evaluation.resolve(self._inputs)
        facts = inputs.get(snapshot.identity)
        if facts is None or evidence.property not in facts:
            evaluation.consume(operations=1, bytes=96 if facts is None else 64)
            inputs.setdefault(snapshot.identity, {})[evidence.property] = Proven(evidence)
            evaluation.record(
                Diagnostic(
                    "adopted-evidence", str(evidence.property.definition), (("subject", str(snapshot.identity)),)
                )
            )

    def adopt_view(self, subject: Subject[object], evaluation: Evaluation) -> None:
        """Keep the explicit proofs of a view when its representation is unwrapped."""
        for evidence in _view_proofs(subject):
            self.adopt(subject, evidence, evaluation)

    def bind_inputs[I: Subject[object]](self, result: I, *sources: Subject[object]) -> I:
        """Retain explicit input proofs until a deferred Call checks its prerequisites.

        The representation, meaning and snapshot identities stay unchanged. The
        proofs are adopted for the actual input snapshots, never for the result.
        """
        if not isinstance(result, IRHandle):
            raise ContractError("Evidence inputs require a typed IR handle.")
        call = result.reference.plan
        bindings: list[tuple[IRHandle[object], tuple[Evidence[object], ...]]] = []
        for subject in sources:
            proofs = _view_proofs(subject)
            if not proofs:
                continue
            source = subject.ir if isinstance(subject, IRFacade) else subject
            if not isinstance(source, IRHandle) or call is None or source.reference not in call.inputs:
                raise ContractError("Retained evidence must belong to a declared input of a deferred Call.")
            bindings.append((source, proofs))
        if not bindings:
            return result
        assert call is not None
        retained = tuple(bindings)

        def adopt(evaluation: Evaluation) -> None:
            for source, proofs in retained:
                for evidence in proofs:
                    self.adopt(source, evidence, evaluation)

        bound = replace(call, prerequisites=(adopt, *call.prerequisites))
        return cast(I, replace(result, reference=Ref.deferred(bound)))

    def register_verifier[P, C](self, verifier: CertificateVerifier[P, C], *, trusted: bool = False) -> None:
        self._verifiers.register(verifier.definition, cast(CertificateVerifier[object, object], verifier))
        self._revision += 1
        if trusted:
            self._trusted_verifiers.add(verifier.definition)

    def contains_verifier(self, definition: DefinitionKey) -> bool:
        return self._verifiers.get(definition) is not None

    def verify[P, C](
        self,
        subject: Subject[object],
        *,
        verifier: CertificateVerifier[P, C],
        payload: C,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> CheckResult[P]:
        """Bind a proposed payload to the actual subject and this host's registered verifier."""
        request = Evaluation.request(budget, evaluation)
        if self._verifiers.get(verifier.definition) is not verifier:
            raise ContractError("Use the verifier object registered with this host; a name grants no authority.")
        try:
            self.adopt_view(subject, request)
            snapshot = request.snapshot(subject)
            request.consume(operations=1, bytes=64)
            candidate = Certificate(snapshot.identity, verifier.property, observation_of(snapshot.body), payload)
            return self.verify_certificate(verifier.definition, snapshot, candidate, request)
        except (MissingImplementation, ResourceLimit) as error:
            return Unknown.from_error(verifier.property, error)

    def verify_certificate[P, C](
        self,
        verifier: DefinitionKey,
        snapshot: Snapshot[object],
        certificate: Certificate[P, C],
        evaluation: Evaluation,
    ) -> CheckResult[P]:
        if type(certificate) is not Certificate or type(certificate.subject) is not UUID:
            raise ContractError("Certificate bindings require standard data and an exact snapshot identity.")
        _validate_property(certificate.property)
        observation = certificate.observation
        if observation is not None and (
            type(observation) is not Observation
            or type(observation.meaning) is not DefinitionKey
            or type(observation.input) is not Type
            or type(observation.result) is not Type
        ):
            raise ContractError("Certificate observation requires standard semantic identity data.")
        rule = self._verifiers.require(verifier)
        if (
            snapshot.identity != certificate.subject
            or snapshot.stage != rule.stage
            or certificate.property.tag is not rule.property.tag
            or certificate.property != rule.property
            or certificate.observation != observation_of(snapshot.body)
        ):
            raise ContractError("Certificate subject, observation, stage or property scope does not match.")
        evaluation.consume(operations=1)
        require_immutable(certificate.payload, evaluation)
        if verifier not in self._trusted_verifiers:
            return Unknown(certificate.property, "Certificate verifier is not trusted by this host.")
        try:
            assessment = rule.verify(snapshot, certificate.payload, evaluation)
        except MissingImplementation as error:
            return Unknown.from_error(certificate.property, error)
        evaluation.record(Diagnostic("verified-certificate", str(verifier), (("verdict", assessment.verdict.name),)))
        if assessment.verdict is not Verdict.PROVEN:
            # A bad proposed invariant is not a refutation of the claimed property itself.
            return Unknown(
                certificate.property, assessment.reason or "Certificate validation did not establish the claim."
            )
        # Publish the host's verified claim, not metadata owned by the proposal.
        result = _proven_for(snapshot, cast(Property[P], rule.property), verifier, assessment.assumptions)
        self._derived.put(snapshot.identity, result.evidence.property, result)
        return result

    def analyze[R](
        self, analysis: Analysis[R], snapshot: Snapshot[object], evaluation: Evaluation, *, options: Attributes = ()
    ) -> R:
        return evaluation.resolve(self.analysis_request(analysis, snapshot, evaluation, options=options))

    def analysis_request[R](
        self, analysis: Analysis[R], snapshot: Snapshot[object], evaluation: Evaluation, *, options: Attributes = ()
    ) -> Request[R]:
        """Yield this request from another analysis to share an iterative dependency evaluation."""
        if snapshot.stage != analysis.stage:
            raise ContractError("Analysis received the wrong IR stage.")
        require_immutable(options, evaluation)
        options_key = attribute_key(options, evaluation)
        self.register_analysis(analysis)
        key = snapshot.identity, analysis.definition, options_key
        evaluation.consume(operations=1, bytes=64)

        def compute(request: Evaluation) -> Generator[Request[object], object, R]:
            if key in self._results:
                self._results.move_to_end(key)
                result = cast(R, self._results[key])
            else:
                pending = analysis.compute(snapshot, options, request)
                if isinstance(pending, Generator):
                    result = yield from cast(Generator[Request[object], object, R], pending)
                else:
                    result = cast(R, pending)
            observe_immutable(result, request)
            if self._cache_size:
                if key not in self._results:
                    request.consume(bytes=48)
                self._results[key] = result
                while len(self._results) > self._cache_size:
                    self._results.popitem(last=False)
            return result

        return Request((self, "analysis", key), compute)

    def register_analysis[R](self, analysis: Analysis[R]) -> None:
        """Freeze a host-configured analysis so several consumers can share its exact implementation."""
        previous = self._analyses.setdefault(analysis.definition, analysis)
        if previous.stage != analysis.stage or previous.compute is not analysis.compute:
            raise ContractError("An analysis definition cannot change implementation within a registry.")

    def registered_analysis[R](self, declaration: Analysis[R]) -> Analysis[R] | None:
        implementation = self._analyses.get(declaration.definition)
        if implementation is not None and implementation.stage != declaration.stage:
            raise ContractError("Registered analysis and declaration have different stages.")
        return cast(Analysis[R] | None, implementation)

    def _remember[P](self, snapshot: Snapshot[object], checker: Checker[P], result: CheckResult[P]) -> None:
        if isinstance(result, Unknown) or not self._cache_size:
            return
        # The key retains the exact Property (including its tag); lookup restores P.
        self._cache.put(snapshot.identity, (checker.definition, checker.property), result)

    def _transfer(
        self, source: Snapshot[object], target: Snapshot[object], contract: OptimizationContract, evaluation: Evaluation
    ) -> None:
        """Called only after execution and validation by a host-trusted transformation."""
        candidates: dict[Property[object], Proven[object]] = {}

        def collect(property_: Property[object], result: CheckResult[object]) -> None:
            evaluation.consume(operations=1)
            if isinstance(result, Proven) and property_ not in candidates:
                evaluation.consume(bytes=32)
                candidates[property_] = result

        inputs = evaluation.completed(self._inputs)
        if inputs is not None:
            for property_, result in inputs.get(source.identity, {}).items():
                collect(property_, result)
        checked = evaluation.completed(self._checked_facts())
        if checked is not None:
            for property_, result in checked.get(source.identity, {}).items():
                collect(property_, result)
        for (_, property_), result in self._cache.for_snapshot(source.identity).items():
            collect(property_, result)
        for property_, result in self._derived.for_snapshot(source.identity).items():
            collect(property_, result)
        for property_, result in (_preserved.get(source) or {}).items():
            collect(property_, result)

        previous = _preserved.get(target) or {}
        evaluation.consume(bytes=32 * len(previous))
        retained = previous.copy()
        for property_, result in candidates.items():
            evaluation.consume(operations=1)
            stable = contract.preserves_dependencies(property_.dependencies)
            if property_.definition not in contract.preserves and not stable:
                continue
            result.evidence.verify(source, property_)
            if property_ not in retained:
                evaluation.consume(bytes=128 + 8 * len(result.evidence.assumptions))
                retained[property_] = (
                    result
                    if source is target
                    else _proven_for(
                        target,
                        property_,
                        result.evidence.checker,
                        (*result.evidence.assumptions, contract.definition),
                        (source.identity,),
                    )
                )
        if len(retained) != len(previous):
            # Publish only after every transfer and its resource accounting has
            # completed. Failed transformations cannot leave partial records.
            evaluation.consume(operations=1, bytes=64)
            _preserved.set(target, retained)

    def apply[B](
        self,
        transformation: Transformation[B],
        source: Subject[B],
        evaluation: Evaluation,
        validate: Callable[[Snapshot[B]], None],
        *,
        trusted: bool = False,
    ) -> Snapshot[B]:
        """Execute and validate before transferring evidence; trust belongs to the host."""
        contract = transformation.contract
        if source.stage != contract.output:
            raise ContractError("Transformation input has the wrong stage.")
        mapping = contract.semantic_mapping
        assert mapping is not None  # Construction binds every semantic prerequisite.
        before = evaluation.snapshot(source)
        self.adopt_view(source, evaluation)
        origin = observation_of(before.body)
        if not mapping.accepts(origin):
            raise ContractError("Optimization does not accept the source observation.")
        for property_ in transformation.requires:
            require(source, property_, self, evaluation)
        after = transformation.run(before, evaluation)
        if after.context is not before.context or after.stage != before.stage:
            raise ContractError("Transformation changed its context or IR stage.")
        after.stage.validate_body(after.body)
        validate(after)
        destination = observation_of(after.body)
        if origin is None or destination is None:
            raise ContractError("Optimizations require declared observation semantics.")
        mapping.bind(origin, destination)
        if trusted:
            self._transfer(before, after, contract, evaluation)
        return after

    def register[P](self, checker: Checker[P], *, trusted: bool = False, family: DefinitionKey | None = None) -> None:
        """A family declares ordered alternatives; unrelated trusted matches remain ambiguous."""
        route = (checker.stage, checker.property)
        for _, property_ in self._routes:
            if property_.definition == checker.property.definition and (
                property_.tag != checker.property.tag or property_.dependencies != checker.property.dependencies
            ):
                raise ContractError("Property identity was reused with different type or dependency contracts.")
        self._definitions.register(checker.definition, checker)
        self._revision += 1
        self._routes.setdefault(route, []).append(checker.definition)
        if family is not None:
            self._checker_families[checker.definition] = family
        if trusted:
            self._trusted.add(checker.definition)

    def find[P](self, stage: Stage, property_: Property[P]) -> Checker[P] | None:
        keys = self._routes.get((stage, property_), ())
        if not keys:
            return None
        if len(keys) != 1:
            raise ContractError("Several checkers match this property; selection requires a snapshot.")
        return cast(Checker[P], self._definitions.require(keys[0]))

    def contains(self, definition: DefinitionKey) -> bool:
        return any(definition in definitions for definitions in self._routes.values())

    def can_evaluate(self, stage: Stage, property_: Property[object]) -> bool:
        """Registry availability only; applicability and truth still require the actual snapshot."""
        return bool(self._routes.get((stage, property_))) or any(key[1] == property_ for key in self._derived.keys())

    def known[P](
        self, snapshot: Snapshot[object], property_: Property[P], evaluation: Evaluation | None = None
    ) -> Proven[P] | None:
        """Look up an existing proof without starting analysis or evaluating a plan."""
        inputs = None if evaluation is None else evaluation.completed(self._inputs)
        accepted = None if inputs is None else inputs.get(snapshot.identity, {}).get(property_)
        if accepted is not None:
            return _bound_proof(accepted, snapshot, property_)
        preserved = _preserved_proof(snapshot, property_)
        if preserved is not None:
            return preserved
        checked = None if evaluation is None else evaluation.completed(self._checked_facts())
        result = None if checked is None else checked.get(snapshot.identity, {}).get(property_)
        if result is not None:
            return _bound_proof(result, snapshot, property_)
        derived = self._derived.get(snapshot.identity, property_)
        if derived is not None:
            return _bound_proof(derived, snapshot, property_)
        for (_, cached_property), result in self._cache.for_snapshot(snapshot.identity).items():
            if cached_property == property_ and isinstance(result, Proven):
                return _bound_proof(result, snapshot, property_)
        return None

    def evaluate[P](self, subject: Subject[object], property_: Property[P], evaluation: Evaluation) -> CheckResult[P]:
        try:
            # Resolving the subject may complete a trusted preservation even
            # when this registry has no checker for the resulting snapshot.
            return evaluation.resolve(self._request(subject, property_, evaluation))
        except (MissingImplementation, ResourceLimit) as error:
            return Unknown.from_error(property_, error)

    def _checked_facts(self) -> Request[_EvidenceFacts]:
        return Request((self, self._revision, "checked-evidence"), _evidence_facts)

    def _request[P](
        self, subject: Subject[object], property_: Property[P], evaluation: Evaluation
    ) -> Request[CheckResult[P]]:
        self.adopt_view(subject, evaluation)
        snapshot = evaluation.snapshot(subject)
        inputs = evaluation.completed(self._inputs)
        accepted = (None if inputs is None else inputs.get(snapshot.identity, {}).get(property_)) or _preserved_proof(
            snapshot, property_
        )
        call_checkers = (
            ()
            if self.known(snapshot, property_, evaluation) is not None
            else self._for_call(subject, property_, evaluation)
        )

        def inspect(request: Evaluation) -> Generator[Request[object], object, CheckResult[P]]:
            result = yield from self._inspect(snapshot, property_, request, call_checkers)
            if isinstance(result, Proven):
                checked = request.resolve(self._checked_facts())
                facts = checked.get(snapshot.identity)
                if facts is None or property_ not in facts:
                    request.consume(operations=1, bytes=96 if facts is None else 64)
                    checked.setdefault(snapshot.identity, {})[property_] = result
            return result

        return Request(
            (self, self._revision, snapshot.identity, property_, accepted),
            inspect,
            lambda result: not isinstance(result, Unknown),
        )

    def _inspect[P](
        self,
        snapshot: Snapshot[object],
        property_: Property[P],
        evaluation: Evaluation,
        call_checkers: tuple[Checker[P], ...] = (),
    ) -> Generator[Request[object], object, CheckResult[P]]:
        try:
            inputs = evaluation.completed(self._inputs)
            accepted = None if inputs is None else inputs.get(snapshot.identity, {}).get(property_)
            if accepted is not None:
                return _bound_proof(accepted, snapshot, property_)
            preserved = _preserved_proof(snapshot, property_)
            if preserved is not None:
                return preserved
            derived = self._derived.get(snapshot.identity, property_)
            if derived is not None:
                return _bound_proof(derived, snapshot, property_)
            candidates = [
                cast(Checker[P], self._definitions.require(key))
                for key in self._routes.get((snapshot.stage, property_), ())
            ]
            candidates.extend(call_checkers)
            reasons: list[str] = []
            causes: set[UnknownCause] = set()

            def inconclusive(checker: Checker[P], reason: str, cause: UnknownCause = UnknownCause.INCONCLUSIVE) -> None:
                reasons.append(reason)
                causes.add(cause)
                evaluation.record(
                    Diagnostic(
                        "inconclusive-checker",
                        reason,
                        (
                            ("checker", str(checker.definition)),
                            ("property", str(property_.definition)),
                            ("scope", property_.scope.name),
                        ),
                    )
                )

            for priority in sorted({checker.priority for checker in candidates}, reverse=True):
                # Resolve this rank before testing ambiguity, without consulting
                # lower-ranked providers that a conclusive result never needs.
                group: list[Checker[P]] = []
                for checker in candidates:
                    if checker.priority != priority:
                        continue
                    try:
                        if checker.supports(snapshot) and all(
                            capability.resolve(snapshot) is not None for capability in checker.capabilities
                        ):
                            group.append(checker)
                    except (MissingImplementation, PreconditionError) as error:
                        error.raise_if_cleanup_failed()
                        inconclusive(
                            checker,
                            str(error),
                            UnknownCause.INCONCLUSIVE
                            if isinstance(error, PreconditionError)
                            else UnknownCause.UNSUPPORTED,
                        )
                trusted = [checker for checker in group if checker.definition in self._trusted]
                families = {
                    (True, self._checker_families[checker.definition])
                    if checker.definition in self._checker_families
                    else (False, checker.definition)
                    for checker in trusted
                }
                if len(families) > 1:
                    raise ContractError("Ambiguous trusted checkers at the same priority.")
                for checker in trusted or group:
                    cached = self._cache.get(snapshot.identity, (checker.definition, property_))
                    if cached is not None:
                        if isinstance(cached, Refuted):
                            observe_immutable(cached.counterexample, evaluation)
                        return cast(CheckResult[P], cached)
                    evaluation.consume(operations=1)
                    evaluation.record(
                        Diagnostic(
                            "selected-checker",
                            str(checker.definition),
                            (
                                ("property", str(property_.definition)),
                                ("scope", property_.scope.name),
                            ),
                        )
                    )
                    try:
                        assessment = checker.inspect(snapshot, evaluation)
                        if checker.definition in self._trusted and isinstance(assessment, Derive):
                            derived = yield from self._derivation_request(assessment, evaluation)
                            if not isinstance(derived, Proven):
                                if isinstance(derived, Unknown):
                                    derived.raise_if_resource_limited()
                                inconclusive(
                                    checker,
                                    derived.reason,
                                    derived.cause if isinstance(derived, Unknown) else UnknownCause.INCONCLUSIVE,
                                )
                                continue
                            assessment = _bound_proof(derived, snapshot, property_)
                    except MissingImplementation as error:
                        error.raise_if_cleanup_failed()
                        inconclusive(checker, str(error), UnknownCause.UNSUPPORTED)
                        continue
                    if checker.definition not in self._trusted:
                        inconclusive(checker, f"Checker is not trusted: {checker.definition}.")
                        continue
                    assert not isinstance(assessment, Derive)
                    if isinstance(assessment, Proven):
                        # Derivation/certificate results carry their own premises. Reuse
                        # the issued evidence explicitly, independently of cache retention.
                        assessment.evidence.verify(snapshot, property_)
                        self._remember(snapshot, checker, assessment)
                        return assessment
                    match assessment.verdict:
                        case Verdict.PROVEN:
                            result = _proven_for(snapshot, property_, checker.definition, assessment.assumptions)
                        case Verdict.REFUTED:
                            observe_immutable(assessment.counterexample, evaluation)
                            result = Refuted(
                                property_,
                                assessment.reason,
                                assessment.counterexample,
                                subject=snapshot.identity,
                                observation=observation_of(snapshot.body),
                            )
                        case Verdict.UNKNOWN:
                            inconclusive(checker, assessment.reason)
                            continue
                    self._remember(snapshot, checker, result)
                    return result
            message = (
                "; ".join(reasons)
                or f"No checker capabilities match {property_.definition} at {snapshot.stage.definition}."
            )
            return Unknown(
                property_,
                message,
                Diagnostic("unresolved-property", message, (("scope", property_.scope.name),)),
                cause=UnknownCause.INCONCLUSIVE if UnknownCause.INCONCLUSIVE in causes else UnknownCause.UNSUPPORTED,
            )
        except (MissingImplementation, ResourceLimit) as error:
            return Unknown.from_error(property_, error)

    def register_rule[P](
        self,
        operation: OperationContract,
        *,
        proves: Property[P],
        requires: tuple[tuple[Property[object], ...], ...],
        correspondence: Callable[[tuple[Snapshot[object], ...], Snapshot[object], Evaluation], bool],
        mappings: tuple[SemanticMapping | None, ...] | None = None,
        definition: DefinitionKey | None = None,
        trusted: bool = False,
        priority: int = 50,
        repeated: bool = False,
    ) -> DefinitionKey:
        """Derive a property from the actual inputs of a successfully evaluated Call.

        Registration never executes the Call or grants trust. The ordinary
        checker dispatcher handles priority/fallback, and the request DAG checks
        premises without recursive traversal or enumerating combinations of rules.
        """
        if (
            operation.output is None
            or not operation.inputs
            or any(stage is None for stage in operation.inputs)
            or type(requires) is not tuple
            or len(requires) != len(operation.inputs)
            or repeated
            and (len(requires) != 1 or type(operation) is not OperationContract)
        ):
            raise ContractError("Call rules require one premise per IR input and an IR output.")
        if mappings is None:
            mapping = operation.semantic_mapping if isinstance(operation, LoweringContract) else None
            mappings = (mapping,) * len(requires)
        if type(mappings) is not tuple or len(mappings) != len(requires):
            raise ContractError("Call rules need an observation mapping entry for each input.")
        premises = tuple(
            Premise(stage, claims, mapping)
            for stage, claims, mapping in zip(operation.inputs, requires, mappings, strict=True)
            if stage is not None
        )
        if definition is None:
            definition = operation.definition.derive(
                proves.definition,
                DefinitionKey("naughtynodes.scope", proves.scope.name),
                DefinitionKey("naughtynodes.parameters", repr(proves.parameters_key)),
            )
        if self.contains(definition) or self.contains_derivation(definition):
            raise ContractError("A call rule needs an unused checker and derivation definition.")
        self.register_derivation(
            Derivation(definition, proves, operation.output, premises, correspondence, repeated=repeated),
            trusted=trusted,
        )
        # The enabled instance is bound in _for_call, never from a matching name
        # or body type alone. Keep ordinary host trust and checker family policy.
        self.register(
            Checker(
                definition,
                proves,
                operation.output,
                lambda _s, _e: Assessment(Verdict.UNKNOWN, "No matching Call is bound."),
                supports=lambda _: False,
                priority=priority,
            ),
            trusted=trusted,
            family=operation.definition,
        )
        self._call_rules.setdefault((operation.definition, proves), []).append(
            _CallRule(operation, definition, priority, repeated)
        )
        self._call_rule_definitions.add(definition)
        return definition

    def _for_call[P](
        self, subject: Subject[object], property_: Property[P], evaluation: Evaluation
    ) -> tuple[Checker[P], ...]:
        handle = subject.ir if isinstance(subject, IRFacade) else subject
        if not isinstance(handle, IRHandle):
            return ()
        call = handle.reference.plan
        if call is None:
            return ()
        rules = self._call_rules.get((call.contract.definition, property_), ())
        result: list[Checker[P]] = []
        for rule in rules:
            evaluation.consume(operations=1)
            if not rule.matches(call.contract):
                continue
            evaluation.consume(bytes=64)

            def inspect(
                _snapshot: Snapshot[object], request: Evaluation, *, definition: DefinitionKey = rule.definition
            ) -> Derive:
                # Bind operands only for the selected candidate. Lower-priority
                # rules do not allocate their own duplicate operand lists.
                request.consume(operations=len(call.inputs), bytes=128 + 32 * len(call.inputs))
                sources: list[Subject[object]] = []
                for dependency in call.inputs:
                    if not isinstance(dependency, Ref) or dependency.stage is None:
                        raise ContractError("A call rule requires explicit IR references for its premises.")
                    sources.append(IRHandle(cast(Ref[Snapshot[object]], dependency)))
                return Derive(definition, tuple(sources), handle)

            result.append(Checker(rule.definition, property_, handle.stage, inspect, priority=rule.priority))
        return tuple(result)

    def register_derivation[P](self, derivation: Derivation[P], *, trusted: bool = False) -> None:
        if type(derivation.premises) is not tuple or not derivation.premises:
            raise ContractError("A derivation must name its evidence premises.")
        if derivation.repeated and len(derivation.premises) != 1:
            raise ContractError("A repeated derivation requires one premise contract for every source.")
        for premise in derivation.premises:
            if not isinstance(cast(object, premise), Premise):
                raise ContractError("Derivations require one premise contract per input.")
            if premise.stage != derivation.stage and premise.mapping is None:
                raise ContractError("Cross-stage evidence requires an explicit observation mapping.")
        self._derivations.register(derivation.definition, derivation)
        self._revision += 1
        if trusted:
            self._trusted_derivations.add(derivation.definition)

    def register_implication[P, Q](
        self,
        definition: DefinitionKey,
        premise: Property[P],
        conclusion: Property[Q],
        stage: Stage,
        *,
        trusted: bool = False,
        priority: int = -100,
    ) -> None:
        """An explicitly granted implication on the same snapshot, using ordinary derivation machinery.

        No scope ordering is inferred. A missing or refuted premise is inconclusive
        for the conclusion, and other checkers can still establish it independently.
        """
        if self.contains(definition) or self.contains_derivation(definition):
            raise ContractError("An implication needs an unused checker and derivation definition.")

        def same_snapshot(
            sources: tuple[Snapshot[object], ...], target: Snapshot[object], evaluation: Evaluation
        ) -> bool:
            evaluation.consume(operations=1)
            return sources[0] is target

        def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Derive:
            evaluation.consume(operations=1, bytes=32)
            target = IRHandle(Ref.ready(snapshot.context, snapshot.stage, snapshot, lambda _: None))
            return Derive(definition, (target,), target)

        self.register_derivation(
            Derivation(definition, conclusion, stage, (Premise(stage, (premise,)),), same_snapshot),
            trusted=trusted,
        )
        self.register(Checker(definition, conclusion, stage, inspect, priority=priority), trusted=trusted)

    def contains_derivation(self, definition: DefinitionKey) -> bool:
        return self._derivations.get(definition) is not None

    def derive(
        self,
        definition: DefinitionKey,
        sources: tuple[Subject[object], ...],
        target: Subject[object],
        evaluation: Evaluation,
    ) -> CheckResult[object]:
        result = evaluation.resolve(self._derivation_request(Derive(definition, sources, target), evaluation))
        if isinstance(result, Proven):
            self.adopt(target, result.evidence, evaluation)
        return result

    def _derivation_request(self, request: Derive, evaluation: Evaluation) -> Request[CheckResult[object]]:
        self._derivations.require(request.definition)
        evaluation.consume(operations=len(request.sources), bytes=16 * len(request.sources))
        after = evaluation.snapshot(request.target)
        sources = tuple(evaluation.snapshot(source) for source in request.sources)
        return Request(
            (self, self._revision, request.definition, tuple(s.identity for s in sources), after.identity),
            lambda evaluation: self._derive(request, evaluation),
            lambda result: not isinstance(result, Unknown),
        )

    def _derive(
        self, request: Derive, evaluation: Evaluation
    ) -> Generator[Request[object], object, CheckResult[object]]:
        definition, sources, target = request.definition, request.sources, request.target
        rule = self._derivations.require(definition)
        if definition not in self._trusted_derivations:
            return Unknown(rule.property, "Derivation is not trusted.")
        if target.stage != rule.stage or (not sources if rule.repeated else len(sources) != len(rule.premises)):
            raise ContractError("Derivation stages or arity do not match.")
        evaluation.consume(operations=len(sources), bytes=32 * len(sources))
        required = rule.premises * len(sources) if rule.repeated else rule.premises
        premises: list[Snapshot[object]] = []
        assumptions: list[DefinitionKey] = [definition]
        for source, premise in zip(sources, required, strict=True):
            if source.stage != premise.stage or source.context is not target.context:
                raise ContractError("Derivation input context or stage does not match.")
            before = evaluation.snapshot(source)
            for property_ in premise.properties:
                result = yield from self._request(source, property_, evaluation)
                if not isinstance(result, Proven):
                    return Unknown(
                        rule.property,
                        f"Unproven derivation premise: {result.reason}",
                        result.diagnostic if isinstance(result, Unknown) else None,
                        cause=result.cause if isinstance(result, Unknown) else UnknownCause.INCONCLUSIVE,
                    )
                result.evidence.verify(before, property_)
                assumptions.extend(result.evidence.assumptions)
            if premise.mapping is not None:
                validate_mapping(premise.mapping, source, target)
            premises.append(before)
        after = evaluation.snapshot(target)
        try:
            matches = rule.validate(tuple(premises), after, evaluation)
        except MissingImplementation as error:
            return Unknown.from_error(rule.property, error)
        if not matches:
            return Unknown(rule.property, "The result does not satisfy the derivation's structural correspondence.")
        result = _proven_for(
            after,
            rule.property,
            definition,
            tuple(dict.fromkeys(assumptions)),
            tuple(item.identity for item in premises),
        )
        if definition in self._call_rule_definitions:
            # A checked construction rule establishes a stable result fact. Its
            # lifetime follows the snapshot, not the query/analysis cache or Call.
            previous = _preserved.get(after) or {}
            evaluation.consume(operations=1, bytes=192 + 32 * len(previous))
            retained = previous.copy()
            retained.setdefault(rule.property, result)
            _preserved.set(after, retained)
        self._derived.put(after.identity, rule.property, result)
        return result


class Passes[B]:
    """Append-only host registration; a component cannot declare itself trusted."""

    def __init__(self) -> None:
        self._definitions: Registry[Transformation[B]] = Registry()
        self._trusted: set[DefinitionKey] = set()

    def register(self, transformation: Transformation[B], *, trusted: bool = False) -> None:
        self._definitions.register(transformation.contract.definition, transformation)
        if trusted:
            self._trusted.add(transformation.contract.definition)

    def plan(
        self,
        source: IRHandle[B],
        definition: DefinitionKey,
        validate: Callable[[Snapshot[B]], None],
        *,
        checkers: Checkers | None = None,
    ) -> Ref[Snapshot[B]]:
        transformation = self._definitions.require(definition)
        trusted = definition in self._trusted
        analyses = checkers if checkers is not None else default_checkers()
        return Ref.deferred(
            Call(
                source.context,
                transformation.contract,
                (source.reference,),
                lambda evaluation: analyses.apply(transformation, source, evaluation, validate, trusted=trusted),
                validate,
                obligations=tuple(
                    Obligation(
                        property_.definition,
                        lambda evaluation, property_=property_: require(source, property_, analyses, evaluation),
                    )
                    for property_ in transformation.requires
                ),
            )
        )


@cache
def default_checkers() -> Checkers:
    """Host registry; each concrete stage installs its own trusted built-ins."""
    return Checkers()


def check[P](
    subject: Subject[object],
    property_: Property[P],
    *,
    checkers: Checkers | None = None,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
) -> CheckResult[P]:
    evaluation = Evaluation.request(budget, evaluation)
    analyses = checkers if checkers is not None else default_checkers()
    return analyses.evaluate(subject, property_, evaluation)


def require[P](subject: Subject[object], property_: Property[P], checkers: Checkers, evaluation: Evaluation) -> None:
    result = checkers.evaluate(subject, property_, evaluation)
    if isinstance(result, Unknown):
        result.raise_if_resource_limited()
    if not isinstance(result, Proven):
        raise PreconditionError(f"Required property is not proven: {property_.definition}: {result.reason}")
    result.evidence.verify(evaluation.snapshot(subject), property_)
