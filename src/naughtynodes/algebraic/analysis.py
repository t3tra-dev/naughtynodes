"""Structural properties of algebraic expressions."""

from naughtynodes.algebraic.repr import STAGE, AlgebraicBody
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.properties import Assessment, Checker, Checkers, Property, Verdict

SYNTAX = DefinitionKey("naughtynodes.algebraic", "syntax")


class ClosedExpressionTag:
    """An expression region has no free arguments."""


ClosedExpression = Property(
    DefinitionKey("naughtynodes.algebraic", "closed-expression"), ClosedExpressionTag, frozenset({SYNTAX})
)


def _closed(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
    if not isinstance(snapshot.body, AlgebraicBody):
        return Assessment(Verdict.UNKNOWN, "Not an algebraic expression.")
    evaluation.consume(operations=1)
    return Assessment(Verdict.REFUTED if snapshot.body.region.arguments else Verdict.PROVEN, "Free arguments.")


def install_checkers(registry: Checkers) -> None:
    if not registry.contains(DefinitionKey("naughtynodes.algebraic", "closed")):
        registry.register(
            Checker(DefinitionKey("naughtynodes.algebraic", "closed"), ClosedExpression, STAGE, _closed), trusted=True
        )
