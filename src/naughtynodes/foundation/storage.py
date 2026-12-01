"""Publication and ownership of immutable values and host-authorized native storage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum, auto
from typing import Generic, cast, final
from uuid import UUID, uuid4

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ConstructionError, ContractError
from naughtynodes.foundation.evaluation import Evaluation, Ref
from naughtynodes.foundation.ir import OpSchema, Region, Snapshot, Value
from naughtynodes.foundation.registry import DefinitionKey, PureFunction


def _immutable_children(value: object, evaluation: Evaluation | None) -> tuple[object, ...] | frozenset[object]:
    """The structural value boundary, shared by publication and resource observation.

    Container subclasses can change traversal or keep hidden mutable state. A
    record must itself declare frozen dataclass semantics and account for every
    instance attribute, including storage inherited from non-dataclass bases.
    """
    kind = type(value)
    if kind in (tuple, frozenset):
        children = cast(tuple[object, ...] | frozenset[object], value)
        if evaluation is not None:
            evaluation.consume(bytes=8 * len(children))
        return children
    if isinstance(value, Enum):
        # Enum identity is a control atom; its value is still published data.
        # Custom instance storage or opaque mixins need an ownership contract.
        if any(
            (base not in (object, int, str) and not issubclass(base, Enum)) or vars(base).get("__slots__", ())
            for base in kind.__mro__
        ) or any(name not in ("_value_", "_name_", "__objclass__", "_sort_order_") for name in vars(value)):
            raise ContractError(f"Mutable or opaque published storage: {kind.__name__}.")
        if evaluation is not None:
            evaluation.consume(operations=len(kind.__mro__) + len(vars(value)), bytes=8)
        return (value.value,)
    if not is_dataclass(value) or isinstance(value, type):
        raise ContractError(f"Mutable or opaque published storage: {kind.__name__}.")
    params: object = vars(kind).get("__dataclass_params__")
    if getattr(params, "frozen", False) is not True:
        raise ContractError("Published records must declare frozen dataclass semantics on their concrete class.")
    members = fields(value)
    if evaluation is not None:
        evaluation.consume(operations=len(members), bytes=40 * len(members))
    names = {member.name for member in members}
    attributes = cast(dict[str, object], getattr(value, "__dict__", {}))
    for name in attributes:
        if evaluation is not None:
            evaluation.consume(operations=1)
        if name not in names:
            raise ContractError(f"Published record has an undeclared instance attribute: {name}.")
    for base in kind.__mro__:
        if evaluation is not None:
            evaluation.consume(operations=1)
        slots = cast(str | tuple[str, ...], vars(base).get("__slots__", ()))
        for name in (slots,) if isinstance(slots, str) else slots:
            if evaluation is not None:
                evaluation.consume(operations=1)
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{base.__name__.lstrip('_')}{name}"
            if name not in names and name not in ("__dict__", "__weakref__"):
                raise ContractError(f"Published record has an undeclared instance slot: {name}.")
        if (
            base not in (object, Generic)
            and getattr(vars(base).get("__dataclass_params__"), "frozen", False) is not True
        ):
            raise ContractError(f"Mutable or opaque published storage base: {base.__name__}.")
    return tuple(getattr(value, member.name) for member in members)


def require_immutable(value: object, evaluation: Evaluation | None = None) -> None:
    """Reject mutable containers even inside frozen dataclasses. Opaque native owners need explicit host trust."""
    if evaluation is not None:
        evaluation.consume(bytes=8)
    pending = [value]
    seen: set[int] = set()
    while pending:
        if evaluation is not None:
            evaluation.consume(operations=1)
        item = pending.pop()
        if id(item) in seen:
            continue
        if evaluation is not None:
            evaluation.consume(bytes=16)
        seen.add(id(item))
        kind = type(item)
        if item is None or kind in (bool, int, float, str, bytes, object, UUID):
            continue
        if kind is Ref:
            reference = cast(Ref[object], item)
            if reference.stage is None or not reference.pure:
                raise ContractError("Published factors may retain only pure IR references.")
            continue  # Memoization may change; the published IR value and its declared meaning do not.
        if kind is Snapshot:
            if evaluation is not None:
                evaluation.consume(bytes=8)
            pending.append(cast(Snapshot[object], item).body)
            continue  # Context and stage are publication metadata; the retained body must be immutable.
        if kind in (Context, Type, Region, Value, OpSchema, OwnedStorage, PureFunction):
            continue  # These atoms have controlled construction/publication boundaries.
        pending.extend(_immutable_children(item, evaluation))


@dataclass(frozen=True, slots=True, eq=False)
class _ValueIdentity:
    # Retain the value for the request, so a collected object's id cannot be reused.
    value: object

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ValueIdentity) and self.value is other.value


def observe_immutable(value: object, evaluation: Evaluation) -> None:
    """Validate and observe an immutable value DAG, sharing residents by object identity.

    Sizes are logical scalar, record and reference storage, not Python heap measurements.
    Regions and owned storage report their payloads; type and executable atoms remain references.
    """
    root = _ValueIdentity(value)
    if evaluation.has_observed(root):
        return
    evaluation.consume(operations=1, bytes=64)
    pending: list[tuple[_ValueIdentity, int | None]] = [(root, None)]
    active: set[_ValueIdentity] = set()
    while pending:
        identity, size = pending.pop()
        if evaluation.has_observed(identity):
            continue
        evaluation.consume(operations=1)
        if size is not None:
            evaluation.observe(identity, bytes=size)
            active.remove(identity)
            continue
        if identity in active:
            raise ContractError("Immutable value ownership cannot contain a cycle.")
        item = identity.value
        kind = type(item)
        children: tuple[object, ...] | frozenset[object] = ()
        size = 16
        if type(item) is int:
            size += 4 * max(1, (item.bit_length() + 31) // 32)
        elif type(item) is str:
            size += 4 * len(item)
        elif type(item) is bytes:
            size += len(item)
        elif item is None or type(item) in (bool, float, object, UUID):
            pass
        elif kind is OwnedStorage:
            cast(OwnedStorage[object, object], item).observe(evaluation)
        elif kind is Snapshot:
            children = (cast(Snapshot[object], item).body,)
        elif kind is Region:
            cast(Region, item).observe(evaluation)
        elif kind is Ref:
            reference = cast(Ref[object], item)
            if reference.stage is None or not reference.pure:
                raise ContractError("Published factors may retain only pure IR references.")
        elif kind in (Context, Type, Value, OpSchema, PureFunction):
            pass
        else:
            children = _immutable_children(item, evaluation)
        evaluation.consume(bytes=48 + 40 * len(children))
        active.add(identity)
        pending.append((identity, size + 8 * len(children)))
        pending.extend((_ValueIdentity(child), None) for child in children)


class Ownership(Enum):
    IMMUTABLE_VALUE = auto()
    SHARED_NATIVE = auto()


@dataclass(frozen=True, slots=True)
class Resident:
    identity: object
    states: int = 0
    transitions: int = 0
    bytes: int = 0

    def __post_init__(self) -> None:
        if min(self.states, self.transitions, self.bytes) < 0:
            raise ContractError("Resident resources cannot be negative.")


@dataclass(frozen=True, slots=True)
class StorageContract[B, P]:
    definition: DefinitionKey
    payload_type: type[P]
    validate: Callable[[B, P], None]
    measure: Callable[[P], tuple[Resident, ...]]
    ownership: Ownership = Ownership.IMMUTABLE_VALUE
    children: Callable[[P], tuple[OwnedStorage[object, object], ...]] = field(default=lambda _: (), kw_only=True)

    def publish(self, binding: B, payload: P, *, trusted_native: bool = False) -> OwnedStorage[B, P]:
        """Native immutability is a host trust boundary, never a claim inferred from an extension's flag."""
        require_immutable(binding)
        if not isinstance(payload, self.payload_type):
            raise ContractError("Storage payload has the wrong representation type.")
        if self.ownership is Ownership.SHARED_NATIVE:
            if not trusted_native:
                raise ContractError("Opaque native storage needs host authorization of ownership and immutability.")
        else:
            require_immutable(payload)
        self.validate(binding, payload)
        residents = self.measure(payload)
        require_immutable(residents)
        if type(residents) is not tuple or any(not isinstance(cast(object, r), Resident) for r in residents):
            raise ContractError("Storage measurement must return immutable resident records.")
        children = self.children(payload)
        if type(children) is not tuple or any(not isinstance(cast(object, c), OwnedStorage) for c in children):
            raise ContractError("Storage dependencies must be completed immutable owners.")
        result = cast(OwnedStorage[B, P], object.__new__(OwnedStorage))
        object.__setattr__(result, "contract", self)
        object.__setattr__(result, "binding", binding)
        object.__setattr__(result, "payload", payload)  # Strong owner, not a borrowed pointer or memoryview.
        object.__setattr__(result, "residents", residents)
        object.__setattr__(result, "children", children)
        object.__setattr__(result, "identity", uuid4())
        return result


@final
@dataclass(frozen=True, slots=True, init=False)
class OwnedStorage[B, P]:
    contract: StorageContract[object, object]
    binding: B
    payload: P
    residents: tuple[Resident, ...]
    children: tuple[OwnedStorage[object, object], ...] = field(repr=False)
    identity: UUID

    def __init__(self) -> None:
        raise ConstructionError("Storage is published through a storage contract.")

    def __init_subclass__(cls) -> None:
        raise ConstructionError("OwnedStorage is an issued value; extend its payload through a storage contract.")

    def observe(self, evaluation: Evaluation) -> None:
        """Visit the ownership DAG once per request; mark a node only after its children complete."""
        if evaluation.has_observed(("storage", self.identity)):
            return
        evaluation.consume(bytes=16)
        pending: list[tuple[OwnedStorage[object, object], bool]] = [(self, False)]
        while pending:
            owner, complete = pending.pop()
            key = ("storage", owner.identity)
            if evaluation.has_observed(key):
                continue
            evaluation.consume(operations=1)
            if complete:
                for resident in owner.residents:
                    evaluation.consume(operations=1)
                    evaluation.observe(
                        resident.identity,
                        states=resident.states,
                        transitions=resident.transitions,
                        bytes=resident.bytes,
                    )
                evaluation.observe(key)
            else:
                evaluation.consume(bytes=16 * (1 + len(owner.children)))
                pending.append((owner, True))
                pending.extend((child, False) for child in reversed(owner.children))
