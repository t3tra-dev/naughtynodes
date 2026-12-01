"""Shared declarations and evidence binding; model-specific observations remain in their facades."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from naughtynodes.foundation import Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import IRFacade
from naughtynodes.machine.repr import MachineIR
from naughtynodes.properties import Checkers, CheckResult, Evidence, Property, Proven, Unknown, UnknownCause
from naughtynodes.transition import MachineSchema

type Meaning = Callable[[MachineSchema, Type[object]], None]


@dataclass(frozen=True, slots=True)
class Declaration:
    requirements: frozenset[Property[object]]
    meanings: frozenset[Meaning]


@dataclass(frozen=True, slots=True)
class ModelCheck[M: IRFacade]:
    """Individual outcomes and a typed view factory, sharing the original request.

    Resource exhaustion stops further checks. No view is created until require()
    verifies success; the factory still enforces every declared model atom.
    """

    outcomes: tuple[CheckResult[object], ...]
    _build: Callable[[tuple[Evidence[object], ...], Evaluation], M] = field(repr=False, compare=False)
    _evaluation: Evaluation = field(repr=False, compare=False)

    def require(self) -> M:
        for outcome in self.outcomes:
            if isinstance(outcome, Unknown):
                outcome.raise_if_resource_limited()
        self._evaluation.consume(operations=len(self.outcomes), bytes=32 + 8 * len(self.outcomes))
        proofs: list[Evidence[object]] = []
        for outcome in self.outcomes:
            if not isinstance(outcome, Proven):
                claim = outcome.property
                raise PreconditionError(
                    f"Required model property is not proven: {claim.definition} ({claim.scope.name}): {outcome.reason}"
                )
            proofs.append(outcome.evidence)
        return self._build(tuple(proofs), self._evaluation)


def check_model[M: IRFacade](
    declaration: Declaration,
    source: MachineIR,
    domain: Type[object],
    proofs: tuple[Evidence[object], ...],
    checkers: Checkers,
    evaluation: Evaluation,
    build: Callable[[tuple[Evidence[object], ...], Evaluation], M],
) -> ModelCheck[M]:
    """Check model requirements without planning a transformation or changing the source."""
    for validate in declaration.meanings:
        validate(source.schema, domain)
    for proof in proofs:
        checkers.adopt(source, proof, evaluation)
    evaluation.consume(operations=len(declaration.requirements), bytes=64 + 16 * len(declaration.requirements))
    # Stable declaration order makes diagnostics repeatable. Dependencies between
    # checks belong to registered derivations and the iterative request evaluator.
    required = sorted(
        declaration.requirements,
        key=lambda p: (p.definition.namespace, p.definition.name, p.scope.value, repr(p.parameters_key)),
    )
    outcomes: list[CheckResult[object]] = []
    for claim in required:
        evaluation.consume(operations=1, bytes=16)
        outcome = checkers.evaluate(source, claim, evaluation)
        outcomes.append(outcome)
        if isinstance(outcome, Unknown) and outcome.cause is UnknownCause.RESOURCE_LIMIT:
            break
    return ModelCheck(tuple(outcomes), build, evaluation)


class ModelType(type):
    """Declaration comparison only; Python's MRO still determines method lookup."""

    __model__: Declaration

    def __new__(
        cls: type[ModelType],
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, object],
        *,
        requires: tuple[Property[object], ...] = (),
        _meanings: tuple[Meaning, ...] = (),
    ) -> ModelType:
        if type(requires) is not tuple or any(type(claim) is not Property for claim in requires):
            raise ContractError("Model requirements must be an immutable tuple of Property declarations.")
        if "requires" in namespace:
            raise ContractError("Declare model requirements with the requires= class keyword.")
        # dataclass(slots=True) reconstructs the class with its normalized metadata.
        previous = namespace.get("__model__")
        if previous is not None and not isinstance(previous, Declaration):
            raise ContractError("Model metadata must be an immutable declaration.")
        requirements = set[Property[object]]() if previous is None else set(previous.requirements)
        meanings = set[Meaning]() if previous is None else set(previous.meanings)
        for base in bases:
            if isinstance(base, ModelType):
                requirements.update(base.requires)
                meanings.update(base.__model__.meanings)
        requirements.update(requires)
        meanings.update(_meanings)
        namespace["__model__"] = Declaration(frozenset(requirements), frozenset(meanings))
        return super().__new__(cls, name, bases, namespace)

    def __setattr__(cls, name: str, value: object) -> None:
        if name in ("requires", "__model__"):
            raise TypeError("Model declarations are immutable; declare a refinement instead.")
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        if name in ("requires", "__model__"):
            raise TypeError("Model declarations are immutable; declare a refinement instead.")
        super().__delattr__(name)

    @property
    def requires(cls) -> frozenset[Property[object]]:
        return cls.__model__.requirements

    def refines(cls, other: type) -> bool:
        """Whether the declaration guarantees every semantic atom required by other."""
        if isinstance(other, ModelType):
            return other.__model__.meanings <= cls.__model__.meanings and other.requires <= cls.requires
        return type.__subclasscheck__(other, cls)

    def __subclasscheck__(cls, subclass: type) -> bool:
        if isinstance(subclass, ModelType):
            return subclass.refines(cls)
        return type.__subclasscheck__(cls, subclass)

    def __instancecheck__(cls, instance: object) -> bool:
        return cls.__subclasscheck__(type(instance))


def bind_proofs(
    declaration: Declaration,
    source: MachineIR,
    domain: Type[object],
    proofs: tuple[Evidence[object], ...],
    evaluation: Evaluation | None,
) -> tuple[Evidence[object], ...]:
    for validate in declaration.meanings:
        validate(source.schema, domain)
    if type(proofs) is not tuple or any(type(proof) is not Evidence for proof in proofs):
        raise ContractError("Model views require an immutable tuple of issued Evidence.")
    request = evaluation if evaluation is not None else Evaluation()
    facts: dict[Property[object], Evidence[object]] = {}
    if proofs:
        snapshot = request.snapshot(source)
        for proof in proofs:
            request.consume(operations=1, bytes=64)
            proof.verify(snapshot, proof.property)
            facts.setdefault(proof.property, proof)
    for required in declaration.requirements:
        request.consume(operations=1)
        if required not in facts:
            raise ContractError(
                f"Model view needs evidence for this snapshot and property: {required.definition} "
                f"({required.scope.name}); construct it with view(..., proofs=...)."
            )
    return tuple(facts.values())
