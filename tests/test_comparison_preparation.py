"""Binary consumers plan their actual operand contracts, including external representations."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import BinaryKernel, Kernels
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, PreconditionError
from naughtynodes.foundation.evaluation import Call, OptimizationContract, Ref
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.analysis import (
    OUTPUT_EQUIVALENT,
    EquivalenceUnknown,
    Equivalent,
    OutputInequivalent,
    equivalent_transducers,
    output_equivalence_kernels,
)
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR, validate_snapshot
from naughtynodes.models import FunctionalWordTransducer
from naughtynodes.planning import Planner
from naughtynodes.properties import Assessment, Checker, Checkers, Property, Verdict
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class Wrapped:
    inner: MachineIR
    role: str

    @property
    def schema(self) -> MachineSchema:
        return self.inner.schema


@dataclass(frozen=True, slots=True)
class ExternalIR(MachineIR):
    role: str


def wrap(inner: MachineIR) -> ExternalIR:
    ready = MachineIR.from_relation(Wrapped(inner, "raw"))
    return ExternalIR(ready.reference, ready.schema, "raw")


def capability(role: str) -> Capability[object, Wrapped]:
    return Capability(
        DefinitionKey("tests.comparison", role),
        lambda s: (
            s.body.relation
            if isinstance(s.body, MachineBody) and isinstance(s.body.relation, Wrapped) and s.body.relation.role == role
            else None
        ),
    )


LEFT, RIGHT = capability("left"), capability("right")
RIGHT_READY = Property(DefinitionKey("tests.comparison", "right-ready"), Wrapped)
type Result = Equivalent | OutputInequivalent[object, object]


def host(
    *, proven: bool = True
) -> tuple[Planner, Checkers, Kernels[MachineBody, Snapshot[MachineBody], Result], list[str]]:
    planner, checks, calls = Planner(), Checkers(), list[str]()
    checks.register(
        Checker(
            DefinitionKey("tests.comparison", "check-right"),
            RIGHT_READY,
            STAGE,
            lambda s, _e: Assessment(Verdict.PROVEN if proven and RIGHT.resolve(s) is not None else Verdict.UNKNOWN),
        ),
        trusted=True,
    )

    def install(role: str, cap: Capability[object, Wrapped]) -> None:
        contract = OptimizationContract(
            DefinitionKey("tests.comparison", "prepare-" + role),
            (STAGE,),
            STAGE,
            semantic_mapping=SemanticMapping.preserve(WORD_FUNCTION),
        )

        def prepare(source: ExternalIR) -> ExternalIR:
            def execute(evaluation: Evaluation) -> Snapshot[MachineBody]:
                inner = evaluation.snapshot(source).body.relation
                assert isinstance(inner, Wrapped)
                calls.append("prepare-" + role)
                return evaluation.snapshot(MachineIR.from_relation(Wrapped(inner.inner, role)))

            return ExternalIR(
                Ref.deferred(
                    Call(
                        source.context,
                        contract,
                        (source.reference,),
                        execute,
                        lambda s: validate_snapshot(s, source.context, source.schema),
                        observation=source.observation,
                    )
                ),
                source.schema,
                role,
            )

        planner.register_preparation(
            contract,
            prepare,
            provides=(cap,),
            supports=lambda s: s.role == "raw",
        )

    install("left", LEFT)
    install("right", RIGHT)
    native = output_equivalence_kernels()

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], evaluation: Evaluation) -> Result:
        calls.append("compare")
        lhs, rhs = LEFT.require(left), RIGHT.require(right)
        result = native.run(lhs.inner, evaluation.snapshot(rhs.inner), evaluation)
        return (
            replace(result, subjects=(left.identity, right.identity))
            if isinstance(result, OutputInequivalent)
            else result
        )

    kernels = Kernels[MachineBody, Snapshot[MachineBody], Result](OUTPUT_EQUIVALENT, STAGE)
    kernels.register(
        BinaryKernel(
            DefinitionKey("tests.comparison", "external"),
            lambda _: True,
            run,
            capabilities=(LEFT,),
            right_capabilities=(RIGHT,),
            right_requires=(RIGHT_READY,),
        )
    )
    return planner, checks, kernels, calls


def source(domain: FiniteSymbols[str], final: bool) -> ExternalIR:
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        if final:
            b.set_final(q)
        return wrap(b.finish().ir)


def test_external_comparison_prepares_both_operands_and_rebinds_counterexample() -> None:
    domain = FiniteSymbols[str](("a",))
    left, right = source(domain, True), source(domain, False)
    planner, checks, kernels, calls = host()
    request = Evaluation()
    result = equivalent_transducers(left, right, planner=planner, checkers=checks, kernels=kernels, evaluation=request)
    assert isinstance(result, OutputInequivalent)
    result.verify(request.snapshot(left), request.snapshot(right))
    decoded = result.decode(Evaluation())
    assert decoded.counterexample == () and decoded.left_output == () and decoded.right_output is None
    assert calls.count("compare") == 1
    assert any(d.code == "selected-binary-kernel" for d in request.diagnostics)
    assert isinstance(equivalent_transducers(left, left, planner=planner, checkers=checks, kernels=kernels), Equivalent)


def test_binary_prerequisites_apply_to_direct_and_planned_calls() -> None:
    domain = FiniteSymbols[str](("a",))
    original = source(domain, True)
    planner, checks, kernels, calls = host(proven=False)
    result = equivalent_transducers(original, original, planner=planner, checkers=checks, kernels=kernels)
    assert isinstance(result, EquivalenceUnknown) and "compare" not in calls
    inner = Evaluation().snapshot(original).body.relation
    assert isinstance(inner, Wrapped)
    left, right = (MachineIR.from_relation(Wrapped(inner.inner, role)) for role in ("left", "right"))
    with pytest.raises(PreconditionError):
        kernels.run(left, Evaluation().snapshot(right), Evaluation(), checkers=checks)
    limited = Evaluation(ResourceBudget(max_operations=15))
    assert isinstance(
        equivalent_transducers(
            original,
            original,
            planner=planner,
            checkers=checks,
            kernels=kernels,
            evaluation=limited,
        ),
        EquivalenceUnknown,
    )
    assert limited.usage.operations > 0 and "compare" not in calls


def test_two_prepared_kernels_are_ambiguous_and_selected_failure_is_not_retried() -> None:
    domain = FiniteSymbols[str](("a",))
    original = source(domain, True)
    planner, checks, kernels, calls = host()
    entry = kernels.implementations[0]
    kernels.register(replace(entry, definition=DefinitionKey("tests.comparison", "duplicate")))
    with pytest.raises(ContractError, match="Ambiguous"):
        equivalent_transducers(original, original, planner=planner, checkers=checks, kernels=kernels)
    assert "compare" not in calls

    def fail(_l: Snapshot[MachineBody], _r: Snapshot[MachineBody], _e: Evaluation) -> Result:
        calls.append("fail")
        raise ContractError("selected failure")

    broken = Kernels[MachineBody, Snapshot[MachineBody], Result](OUTPUT_EQUIVALENT, STAGE)
    broken.register(replace(entry, run=fail))
    with pytest.raises(ContractError, match="selected failure"):
        equivalent_transducers(original, original, planner=planner, checkers=checks, kernels=broken)
    assert calls.count("fail") == 1
