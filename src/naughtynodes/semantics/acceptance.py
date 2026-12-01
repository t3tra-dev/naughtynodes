"""Acceptance observation and configuration contracts, independent of IR stages."""

from __future__ import annotations

from naughtynodes.algebra.semiring import BOOLEAN
from naughtynodes.foundation.context import Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import Observation, ResultContract
from naughtynodes.semantics.config import config_type, selection_key
from naughtynodes.transition import MachineSchema, Selection

LANGUAGE = DefinitionKey("naughtynodes.observation", "accepted-language")


def _boolean(domain: Type[object], value: object, evaluation: Evaluation) -> None:
    if domain.definition != DefinitionKey("naughtynodes", "boolean") or domain.parameters or type(value) is not bool:
        raise ContractError("Acceptance must publish a Boolean result in its declared domain.")


BOOLEAN_RESULT = ResultContract(DefinitionKey("naughtynodes.results", "boolean"), _boolean)


def register_schema(
    domain: Type[object], count: int, selection: Selection, *, fields: tuple[Type[object], ...] = ()
) -> MachineSchema:
    context = domain.context
    return MachineSchema(
        config_type(domain, count, fields),
        domain,
        context.intern_type(DefinitionKey("naughtynodes", "unit"), type(None)),
        selection_key(selection),
        DefinitionKey("naughtynodes", "finite-register-final"),
        aggregation=BOOLEAN.definition,
        observation=Observation(LANGUAGE, domain, context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool)),
    )


def acceptor_schema(input_domain: Type[object]) -> MachineSchema:
    """Existence of a finite run accepting the complete word; epsilon steps are permitted.

    Complete config handles impose no finiteness or enumeration guarantee.
    """
    context = input_domain.context
    return MachineSchema(
        context.intern_type(DefinitionKey("naughtynodes", "boolean-config"), int),
        input_domain,
        context.intern_type(DefinitionKey("naughtynodes", "unit"), type(None)),
        DefinitionKey("naughtynodes", "nondeterministic-choice"),
        DefinitionKey("naughtynodes", "boolean-final-config"),
        aggregation=BOOLEAN.definition,
        observation=Observation(
            LANGUAGE, input_domain, context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool)
        ),
    )


def existential_acceptance(schema: MachineSchema) -> bool:
    """Finite-word existential semantics, independently of the configuration representation.

    The relation's construction contract supplies initialization and its Boolean
    terminal predicate. Priority and positive/alternating branching are distinct.
    """
    base = acceptor_schema(schema.input)
    return (
        schema.observation == base.observation
        and schema.output == base.output
        and schema.selection in (base.selection, selection_key(Selection.EXISTENTIAL))
        and schema.aggregation == base.aggregation
        and schema.output_monoid is None
    )
