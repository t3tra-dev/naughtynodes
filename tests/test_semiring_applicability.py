"""Undeclared algebraic laws mean unavailable analysis, not an invalid weighted model."""

from dataclasses import dataclass, replace

import pytest
from tests.test_output_properties import branching

from naughtynodes.algebra.semiring import NATURAL, SEMIRING, Semiring
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.machine.output_analysis import OutputSource, install, support_graph
from naughtynodes.machine.repr import MachineBody
from naughtynodes.machine.weighted_output import WeightedOutputRelation, install_output_checkers, path_graph
from naughtynodes.properties import Checkers, Functional, Proven, Refuted, Unknown, UnknownCause
from naughtynodes.word_analysis import OutputGraph


@dataclass(frozen=True)
class Support:
    relation: WeightedOutputRelation
    algebra: Semiring[int]
    invalid: bool = False

    def read(self, evaluation: Evaluation) -> OutputGraph:
        r = self.relation
        graph = path_graph(r, evaluation)
        if self.invalid:
            graph = replace(graph, finals=((((), -1),), *graph.finals[1:]))
        return support_graph(r.domain, r.output_domain, r.initial, graph, self.algebra, evaluation)


def capability(weights: Semiring[int], *, invalid: bool = False) -> Capability[object, OutputSource]:
    def resolve(snapshot: Snapshot[object]) -> OutputSource | None:
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, WeightedOutputRelation):
            return Support(snapshot.body.relation, weights, invalid)
        return None

    return Capability(DefinitionKey("tests.semiring", "support"), resolve)


@pytest.mark.parametrize("different", (False, True))
def test_missing_laws_are_unknown_or_defer_to_another_checker(different: bool) -> None:
    source = branching(different=different)
    weights = replace(NATURAL, laws=frozenset({SEMIRING}))
    checks = Checkers()
    install(checks, capability(weights), trusted=True)
    request = Evaluation()
    result = checks.evaluate(source, Functional, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.UNSUPPORTED
    assert checks.known(request.snapshot(source), Functional) is None
    assert request.usage.operations > 0 and request.usage.bytes > 0
    before = request.usage
    install_output_checkers(checks)
    result = checks.evaluate(source, Functional, request)
    assert isinstance(result, Refuted if different else Proven)
    assert request.usage.operations > before.operations and request.usage.bytes >= before.bytes


def test_direct_law_requirement_reports_the_unavailable_algebra_and_laws() -> None:
    partial = replace(NATURAL, laws=frozenset())
    with pytest.raises(MissingImplementation) as failed:
        partial.coalesce((("x", 1),), Evaluation())
    assert failed.value.diagnostic.code == "missing-algebraic-laws"
    assert dict(failed.value.diagnostic.details) == {"semiring": str(NATURAL.definition), "laws": str(SEMIRING)}
    with pytest.raises(ContractError, match="nonnegative"):
        NATURAL.add(-1, 0, Evaluation())


def test_invalid_weights_do_not_fall_back_and_resource_exhaustion_remains_distinct() -> None:
    source = branching(different=False)
    checks = Checkers()
    install(checks, capability(NATURAL, invalid=True), trusted=True)
    install_output_checkers(checks)
    request = Evaluation()
    with pytest.raises(ContractError, match="nonnegative"):
        checks.evaluate(source, Functional, request)
    assert checks.known(request.snapshot(source), Functional) is None
    assert sum(d.code == "selected-checker" for d in request.diagnostics) == 1
    exhausted = Evaluation()
    exhausted.snapshot(source)
    with exhausted.allowance(ResourceBudget(max_bytes=0)):
        result = checks.evaluate(source, Functional, exhausted)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.RESOURCE_LIMIT
