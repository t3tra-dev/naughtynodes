"""Type bindings for the Encoded scalar instruction language."""

from naughtynodes._native import ScalarProgram
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR, ScalarEncoding
from naughtynodes.foundation import DefinitionKey, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.native import from_integer
from naughtynodes.transition import MachineSchema


def domain_types(schema: MachineSchema, output: Type[object] | None = None) -> tuple[Type[object], ...]:
    context = schema.input.context
    natural = context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
    boolean = context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool)
    return tuple(
        dict.fromkeys(
            (schema.input,)
            + tuple(t for t in schema.config.parameters if t not in (natural, boolean))
            + (() if output is None else (output,))
        )
    )


def field_kinds(schema: MachineSchema, domains: tuple[Type[object], ...]) -> tuple[int, ...]:
    boolean = schema.input.context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool)
    return tuple(2 + domains.index(t) if t in domains else 1 if t == boolean else 0 for t in schema.config.parameters)


def bindings(
    schema: MachineSchema, program: ScalarProgram, output: Type[object] | None = None
) -> tuple[ScalarEncoding, ...]:
    domains = domain_types(schema, output)
    if tuple(program.kinds) != field_kinds(schema, domains) or len(program.domains) != len(domains):
        raise ContractError("Encoded scalar bindings do not match the declared field types.")
    result: list[ScalarEncoding] = []
    for type_, domain in zip(domains, program.domains, strict=True):
        value = ScalarEncoding(
            type_,
            None if domain.minimum is None else from_integer(domain.minimum),
            None if domain.maximum is None else from_integer(domain.maximum),
            interpretation=CANONICAL_SCALAR,
        )
        value.require_complete()
        result.append(value)
    return tuple(result)
