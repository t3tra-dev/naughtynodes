"""Native candidates for the same exact partial-DFA minimum, with query-owned preparation."""

from collections.abc import Callable, Generator

from naughtynodes._native import DfaMinimization, Limits, StorageResult
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation.cost import CostEstimate
from naughtynodes.foundation.diagnostics import Diagnostic
from naughtynodes.foundation.evaluation import Evaluation, Request
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.opt import MINIMIZE
from naughtynodes.machine.predicate_product import finite_product, materialize_finite
from naughtynodes.machine.repr import STAGE, FiniteRelation, MachineBody, MachineIR
from naughtynodes.properties import Deterministic

PREPARE = DefinitionKey("naughtynodes.machine", "prepare-dfa-minimization")


def prepare(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> DfaMinimization:
    def build(request: Evaluation) -> Generator[Request[object], object, DfaMinimization]:
        yield from ()
        relation = snapshot.body.relation
        storage = relation.storage if isinstance(relation, FiniteRelation) else materialize_finite(snapshot, request)
        with native_errors(request):
            prepared = DfaMinimization(storage, limits(request))
        charge(request, prepared.usage)
        request.record(
            Diagnostic(
                "prepared-minimization",
                str(PREPARE),
                (
                    ("states", str(prepared.state_count)),
                    ("transitions", str(prepared.transition_count)),
                    ("operations", str(prepared.usage.operations)),
                    ("bytes", str(prepared.usage.bytes)),
                ),
            )
        )
        return prepared

    # Candidate preflight, estimates and execution share the same actual graph.
    # A failed build is not reusable, and nothing outlives this Evaluation.
    return evaluation.resolve(Request((PREPARE, snapshot.identity), build))


def native_kernels() -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    kernels = Kernels[MachineBody, None, Snapshot[MachineBody]](MINIMIZE.definition, STAGE)

    def install(
        name: str,
        accepts: Callable[[DfaMinimization], bool],
        run: Callable[[DfaMinimization, Limits], StorageResult],
        estimate: Callable[[DfaMinimization], CostEstimate],
    ) -> None:
        definition = DefinitionKey("naughtynodes.native", f"minimize-{name}")

        def applicable(snapshot: Snapshot[MachineBody], _argument: None, evaluation: Evaluation) -> bool:
            valid = accepts(prepare(snapshot, evaluation))
            if not valid:
                evaluation.record(
                    Diagnostic(
                        "excluded-kernel",
                        str(definition),
                        (("reason", "prepared graph does not meet the algorithm's structural condition"),),
                    )
                )
            return valid

        def execute(snapshot: Snapshot[MachineBody], _argument: None, evaluation: Evaluation) -> Snapshot[MachineBody]:
            prepared = prepare(snapshot, evaluation)
            with native_errors(evaluation):
                result = run(prepared, limits(evaluation))
            charge(evaluation, result.usage)
            return evaluation.snapshot(MachineIR.from_storage(snapshot.body.schema.input, result.storage))

        def cost(snapshot: Snapshot[MachineBody], _argument: None, evaluation: Evaluation) -> CostEstimate:
            evaluation.consume(operations=1)
            return estimate(prepare(snapshot, evaluation))

        kernels.register(
            Kernel(
                definition,
                lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation) or finite_product(snapshot),
                execute,
                requires=(Deterministic,),
                supports_argument=applicable,
                estimate=cost,
            )
        )

    install(
        "hopcroft",
        lambda _: True,
        DfaMinimization.hopcroft,
        lambda p: CostEstimate(
            0,
            4 * (p.state_count + p.transition_count) * p.state_count.bit_length() + 6,
            64 * p.state_count + 32 * p.transition_count,
        ),
    )
    install(
        "unary",
        lambda p: p.alphabet_size == 1,
        DfaMinimization.unary,
        lambda p: CostEstimate(
            0, 4 * p.state_count + 2 * p.transition_count + 8, 48 * p.state_count + 16 * p.transition_count
        ),
    )
    install(
        "acyclic",
        lambda p: p.is_acyclic,
        DfaMinimization.acyclic,
        lambda p: CostEstimate(
            0, 6 * p.state_count + 2 * p.transition_count + 8, 64 * p.state_count + 24 * p.transition_count
        ),
    )
    return kernels
