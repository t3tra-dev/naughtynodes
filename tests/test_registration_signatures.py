"""Python representation annotations drive dispatch; semantic contracts remain explicit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial, wraps
from typing import Any, cast

import pytest

from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import LegalizationContract
from naughtynodes.machine import MachineIR
from naughtynodes.machine.opt import DETERMINIZE, determinization_kernels, determinize
from naughtynodes.machine.repr import STAGE, MachineBody, validate_snapshot
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Deterministic,
    Passes,
    Property,
    Transformation,
    Unknown,
    Verdict,
    default_checkers,
)
from naughtynodes.target_contracts import Support, SupportReport


def test_functions_methods_and_bound_options_infer_types_without_execution(acceptor: ExistentialAcceptor[str]) -> None:
    events: list[str] = []

    def lower(source: MachineIR, *, label: str) -> EncodedIR:
        events.append(label)
        return from_machine.lower(source)

    class Encoder:
        def lower(self, source: MachineIR) -> EncodedIR:
            return lower(source, label="method")

        def __call__(self, source: MachineIR) -> EncodedIR:
            return lower(source, label="callable")

    @wraps(lower)
    def decorated(source: MachineIR, *, label: str) -> EncodedIR:
        return lower(source, label=label)

    callbacks = (partial(lower, label="function"), Encoder().lower, Encoder(), partial(decorated, label="wrapped"))
    for callback in callbacks:
        planner = Planner()
        before = len(events)
        planner.register(from_machine.CONTRACT, callback, supports=from_machine.supports)
        assert len(events) == before
        pending = planner.lower(acceptor.ir, EncodedIR)
        assert len(events) == before + 1 and not pending.reference.cached
        assert Evaluation().snapshot(pending).body.schema == acceptor.ir.schema
    assert events == ["function", "method", "callable", "wrapped"]
    planner = Planner()
    with pytest.raises(ContractError, match="signature"):
        planner.register(from_machine.CONTRACT, cast(Callable[[MachineIR], EncodedIR], lower))
    # A rejected declaration leaves the registry unchanged.
    planner.register(from_machine.CONTRACT, partial(lower, label="bound"))


@pytest.mark.parametrize("invalid", ("input", "return", "union", "generic", "any", "unresolved", "lambda"))
def test_missing_or_ambiguous_dispatch_annotations_are_rejected(invalid: str) -> None:
    def lower(source: MachineIR) -> EncodedIR:
        pytest.fail("Registration must never execute a lowering.")

    if invalid in ("input", "return"):
        lower.__annotations__.pop("source" if invalid == "input" else "return")
    elif invalid == "union":
        lower.__annotations__["source"] = MachineIR | EncodedIR
    elif invalid == "generic":
        lower.__annotations__["return"] = list[EncodedIR]
    elif invalid == "any":
        lower.__annotations__["source"] = Any
    elif invalid == "unresolved":
        lower.__annotations__["source"] = "MissingRuntimeIR"
    untyped: dict[str, Callable[[MachineIR], EncodedIR]] = {"lambda": lambda source: from_machine.lower(source)}
    callback = untyped.get(invalid, lower)
    planner = Planner()
    with pytest.raises(ContractError, match="annotation|signature"):
        planner.register(from_machine.CONTRACT, callback)
    planner.register(from_machine.CONTRACT, from_machine.lower)


def test_preparation_annotations_do_not_conceal_a_representation_change() -> None:
    planner = Planner()
    with pytest.raises(ContractError, match="preserve the representation"):
        planner.register_preparation(
            DETERMINIZE,
            cast(Callable[[MachineIR], MachineIR], from_machine.lower),
            establishes=(Deterministic,),
        )


def test_operation_extensions_are_stage_local_and_freeze_registered_candidates() -> None:
    host = Planner()
    extension = Kernels[MachineBody, None, Snapshot[MachineBody]](DETERMINIZE.definition, STAGE)
    first = Kernel[MachineBody, None, Snapshot[MachineBody]](
        DefinitionKey("tests.registration", "first"), lambda _: False, lambda snapshot, _argument, _request: snapshot
    )
    extension.register(first)
    host.kernels.register(extension)
    extension.register(replace(first, definition=DefinitionKey("tests.registration", "later")))
    defaults = determinization_kernels()
    bound = host.kernels.extend(defaults)
    assert first in bound.implementations and first not in defaults.implementations
    assert not any(k.definition.name == "later" for k in bound.implementations)
    with pytest.raises(ContractError, match="already registered"):
        host.kernels.register(extension)
    encoded = Kernels[EncodedBody, None, Snapshot[EncodedBody]](DETERMINIZE.definition, ENCODED_STAGE)
    assert not host.kernels.extend(encoded).implementations
    wrong = Kernels[MachineBody, None, Snapshot[MachineBody]](
        DETERMINIZE.definition, STAGE, inputs=DefinitionKey("tests.registration", "incompatible-input")
    )
    with pytest.raises(ContractError, match="representation"):
        host.kernels.extend(wrong)


def test_provider_bindings_preserve_stage_interface_and_bound_registrations(acceptor: ExistentialAcceptor[str]) -> None:
    planner, other = Planner(), Planner()
    interface = Capability[object, str](DefinitionKey("tests.providers", "read"), lambda _: None)
    first = Capability[object, str](DefinitionKey("tests.providers", "first"), lambda _: "first")
    second = Capability[object, str](DefinitionKey("tests.providers", "second"), lambda _: "second")
    planner.providers.register(STAGE, interface, first)
    bound = planner.providers.extend(STAGE, interface)
    planner.providers.register(STAGE, interface, second)
    planner.providers.register(STAGE, interface, first)
    request = Evaluation()
    snapshot = request.snapshot(acceptor)
    assert bound.require(snapshot) == "first"
    assert len(bound.registrations) == 2  # The default and one registered provider.
    assert len(planner.providers.extend(STAGE, interface).registrations) == 3
    assert planner.providers.extend(ENCODED_STAGE, interface) is interface
    assert other.providers.extend(STAGE, interface) is interface
    forged = Capability[object, str](interface.definition, lambda _: "different interface")
    with pytest.raises(ContractError, match="same capability"):
        planner.providers.register(STAGE, forged, second)
    with pytest.raises(ContractError, match="same capability"):
        planner.providers.extend(STAGE, forged)
    assert len(planner.providers.extend(STAGE, interface).registrations) == 3


class RefinedMachine(MachineIR):
    pass


def test_preparation_can_return_a_subtype_with_the_same_stage_and_contract(acceptor: ExistentialAcceptor[str]) -> None:
    def refine(source: MachineIR) -> RefinedMachine:
        result = determinize(source)
        return RefinedMachine(result.reference, result.schema)

    planner = Planner()
    planner.register_preparation(DETERMINIZE, refine, establishes=(Deterministic,))
    request = Evaluation()
    candidates = next(planner.search(acceptor.ir, RefinedMachine, request, requirements=(Deterministic,)))
    assert len(candidates) == 1 and isinstance(candidates[0].target, RefinedMachine)
    candidates[0].verify(acceptor.ir, default_checkers(), request)
    assert request.snapshot(candidates[0].target).stage == acceptor.ir.stage


@pytest.mark.parametrize("condition", ("proven", "refuted", "unknown", "untrusted"))
def test_transformation_declaration_binds_preconditions_without_granting_trust(
    acceptor: ExistentialAcceptor[str], condition: str
) -> None:
    request = Evaluation()
    original = request.snapshot(acceptor)
    required = Property(DefinitionKey("tests.registration", "required"), bool)
    established = Property(DefinitionKey("tests.registration", "established"), bool)
    checks = Checkers()
    calls: list[str] = []

    def prerequisite(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert evaluation is request
        evaluation.consume(operations=3)
        verdict = (
            Verdict.UNKNOWN
            if snapshot.identity != original.identity or condition == "unknown"
            else Verdict.REFUTED
            if condition == "refuted"
            else Verdict.PROVEN
        )
        return Assessment(verdict)

    checks.register(Checker(required.definition, required, STAGE, prerequisite), trusted=condition != "untrusted")
    checks.register(
        Checker(
            established.definition,
            established,
            STAGE,
            lambda snapshot, _: Assessment(
                Verdict.REFUTED if snapshot.identity == original.identity else Verdict.PROVEN
            ),
        ),
        trusted=True,
    )

    def run(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        assert evaluation is request and snapshot is original
        calls.append("transform")
        return evaluation.snapshot(MachineIR.from_relation(snapshot.body.relation))

    assert DETERMINIZE.semantic_mapping is not None
    contract = replace(
        DETERMINIZE,
        definition=DefinitionKey("tests.registration", "rebuild"),
        semantic_mapping=replace(DETERMINIZE.semantic_mapping, requires=frozenset({required.definition})),
        preserves=frozenset({required.definition}),
    )
    declaration = Transformation(contract, run, (required,))
    passes = Passes[MachineBody]()
    passes.register(declaration)

    def transform(source: MachineIR) -> MachineIR:
        return MachineIR(
            passes.plan(
                source,
                contract.definition,
                lambda value: validate_snapshot(value, source.context, source.schema),
                checkers=checks,
            ),
            source.schema,
        )

    planner = Planner()
    with pytest.raises(ContractError, match="already declares"):
        planner.register_preparation(declaration, transform, requires=(), establishes=(established,))
    planner.register_preparation(declaration, transform, establishes=(established,))
    assert calls == []
    if condition != "proven":
        with pytest.raises(PreconditionError):
            planner.prepare(acceptor.ir, (established,), checks, request)
        assert calls == []
    else:
        result = planner.prepare(acceptor.ir, (established,), checks, request)
        assert calls == ["transform"] and result.reference.cached
        # Reusing a declaration never grants the pass permission to transport evidence.
        assert isinstance(checks.evaluate(result, required, request), Unknown)


@pytest.mark.parametrize("invalid", ("support-input", "emit-input", "evaluation"))
def test_backend_method_annotations_must_connect_before_planning(
    acceptor: ExistentialAcceptor[str], invalid: str
) -> None:
    events: list[str] = []

    class Backend:
        legalization = LegalizationContract(
            from_machine.CONTRACT.definition,
            from_machine.CONTRACT.inputs,
            from_machine.CONTRACT.output,
            from_machine.CONTRACT.semantic_mapping,
        )

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            events.append("analyze")
            return SupportReport(Support.SUPPORTED)

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            events.append("lower")
            return from_machine.lower(source)

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> str:
            events.append("emit")
            return "artifact"

    if invalid == "support-input":
        Backend.analyze_support.__annotations__["source"] = EncodedIR
    elif invalid == "emit-input":
        Backend.emit.__annotations__["target"] = MachineIR
    else:
        Backend.lower.__annotations__["evaluation"] = str
    with pytest.raises(ContractError, match="Backend annotations"):
        Compiler().compile(acceptor, target=Backend())
    assert events == []
