"""Observation of exact rational path sums, independently of any finite layout."""

from naughtynodes.algebra.rational import RATIONAL, Rational
from naughtynodes.foundation import DefinitionKey, Evaluation, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.semantics import Observation, ResultContract
from naughtynodes.semantics.weights import WEIGHTED_RELATION
from naughtynodes.transition import MachineSchema

RATIONAL_WEIGHT = DefinitionKey("naughtynodes", "rational-weight")


def _validate(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    evaluation.consume(operations=1)
    if domain.definition != RATIONAL_WEIGHT or domain.parameters or type(value) is not Rational:
        raise ContractError("Rational observation requires a canonical nonnegative rational result.")


RATIONAL_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "rational-weight"), _validate)


def rational_schema(domain: Type[object]) -> MachineSchema:
    context = domain.context
    result = context.intern_type(RATIONAL_WEIGHT, Rational)
    return MachineSchema(
        context.intern_type(DefinitionKey("naughtynodes", "control-location"), int),
        domain,
        result,
        DefinitionKey("naughtynodes", "nondeterministic-choice"),
        DefinitionKey("naughtynodes", "sum-final-weights"),
        aggregation=RATIONAL.definition,
        observation=Observation(WEIGHTED_RELATION, domain, result, (("semiring", str(RATIONAL.definition)),)),
    )
