"""The sole adapter from Machine expressions to the shared Encoded scalar program."""

from naughtynodes._native import ScalarDomain, ScalarInstruction, ScalarOpcode, ScalarProgram
from naughtynodes.algebra.symbol_spaces import CANONICAL_SCALAR
from naughtynodes.encoded.repr import STAGE
from naughtynodes.foundation import Evaluation, Type, Value
from naughtynodes.foundation.diagnostics import ExpressionOrigin, MissingImplementation
from naughtynodes.foundation.native import to_integer
from naughtynodes.machine import config as ops
from naughtynodes.machine.configuration import ConfigProgram


def encode(
    program: ConfigProgram,
    evaluation: Evaluation,
    output: Type[object] | None = None,
    *,
    terminal: Value[bool] | None,
) -> tuple[ScalarProgram, dict[int, int], int, tuple[ExpressionOrigin, ...], int]:
    """Return instructions, mapped roots, literal bytes, origins and the layout's terminal index."""
    program.require_scalars()
    integer, boolean = ops.expression_types(program.domain.context)
    domains = tuple(
        dict.fromkeys(
            (program.domain,)
            + tuple(t for t in program.field_types if t not in (integer, boolean))
            + (() if output is None else (output,))
        )
    )
    for domain in domains:
        evaluation.consume(operations=1)
        if program.scalar(domain).interpretation != CANONICAL_SCALAR:
            raise MissingImplementation("Native scalar programs require an explicit adapter to canonical values.")
    kinds = tuple(0 if t == integer else 1 if t == boolean else 2 + domains.index(t) for t in program.field_types)
    instructions: list[ScalarInstruction] = []
    registers: dict[int, int] = {}
    integer_bytes = 0
    origins: list[ExpressionOrigin] = []

    def emit(code: ScalarOpcode, a: int = 0, b: int = 0, literal: int = 0) -> int:
        nonlocal integer_bytes
        limbs = 4 * ((literal.bit_length() + 31) // 32)
        evaluation.consume(operations=1, bytes=40 + limbs)
        integer_bytes += limbs
        instructions.append(ScalarInstruction(code, a, b, to_integer(literal, evaluation)))
        evaluation.consume(bytes=8)
        origins.append(op.origin)
        return len(instructions) - 1

    codes = {
        ops.ADD: ScalarOpcode.ADD,
        ops.SUBTRACT: ScalarOpcode.SUBTRACT,
        ops.LESS: ScalarOpcode.LESS,
        ops.EQUAL: ScalarOpcode.EQUAL,
        ops.SYMBOL_EQUAL: ScalarOpcode.EQUAL,
        ops.BOTH: ScalarOpcode.AND,
        ops.EITHER: ScalarOpcode.OR,
        ops.NOT: ScalarOpcode.NOT,
    }
    for op in program.region.operations:
        kind = ops.expression_kind(op.definition)
        if kind in (ops.WORD_EMPTY, ops.WORD_SINGLE, ops.WORD_CONCAT):
            # The value-output adapter lowers word construction into output-root
            # lists. Word nodes are not scalar instructions in this stage.
            continue
        value = op.attributes[0][1] if op.attributes else 0
        assert isinstance(value, int)
        if any(i not in registers for i in op.operands):
            raise MissingImplementation("Scalar instructions cannot consume structured word expressions.")
        args = tuple(registers[i] for i in op.operands) + (0, 0)
        if kind == ops.SYMBOL_VALUE and program.region.value_types[op.result] not in domains:
            raise MissingImplementation("Native scalar bindings require a domain used by input, fields, or output.")
        if kind in (ops.INTEGER, ops.SYMBOL_VALUE, ops.INPUT_VALUE):
            code = (
                ScalarOpcode.INTEGER
                if kind == ops.INTEGER
                else ScalarOpcode.SYMBOL_VALUE
                if kind == ops.SYMBOL_VALUE
                else ScalarOpcode.INPUT_VALUE
            )
            register = emit(
                code,
                a=2 + domains.index(program.region.value_types[op.result]) if kind == ops.SYMBOL_VALUE else 0,
                literal=int(value),
            )
        elif kind == ops.BOOLEAN:
            register = emit(ScalarOpcode.BOOLEAN, int(value))
        elif kind in (ops.FIELD, ops.TYPED_FIELD, ops.BOOL_FIELD):
            code = (
                ScalarOpcode.FIELD
                if kind == ops.FIELD
                else ScalarOpcode.SYMBOL_FIELD
                if kind == ops.TYPED_FIELD
                else ScalarOpcode.BOOLEAN_FIELD
            )
            register = emit(code, int(value))
        elif kind == ops.AT_END:
            register = emit(ScalarOpcode.AT_END)
        elif kind == ops.EVENT_IS:
            read = emit(ScalarOpcode.INPUT_VALUE, literal=int(value))
            constant = emit(ScalarOpcode.SYMBOL_VALUE, a=2, literal=int(value))
            equal = emit(ScalarOpcode.EQUAL, read, constant)
            end = emit(ScalarOpcode.AT_END)
            present = emit(ScalarOpcode.NOT, end)
            register = emit(ScalarOpcode.AND, equal, present)
        elif kind in codes:
            register = emit(codes[kind], args[0], args[1])
        else:
            raise MissingImplementation(f"No scalar instruction for {op.definition}.")
        registers[op.result] = register
    if terminal is None:
        # The layouts require an instruction index even with no final rows.
        # This is an Encoded constant, not a demanded Machine expression.
        evaluation.consume(operations=1, bytes=48)
        terminal_index = len(instructions)
        instructions.append(ScalarInstruction(ScalarOpcode.BOOLEAN, 0, 0, to_integer(0, evaluation)))
        origins.append(
            ExpressionOrigin(str(STAGE.definition), str(program.identity), terminal_index, "absent-terminal")
        )
    else:
        terminal_index = registers[terminal.index]
    encoded_domains: list[ScalarDomain] = []
    for domain in domains:
        binding = program.scalar(domain)
        minimum = None if binding.minimum is None else to_integer(binding.minimum, evaluation)
        maximum = None if binding.maximum is None else to_integer(binding.maximum, evaluation)
        # Two optional arbitrary precision values, including their representation overhead.
        integer_bytes += 64 + sum(4 * len(v.limbs) for v in (minimum, maximum) if v is not None)
        encoded_domains.append(ScalarDomain(minimum, maximum))
    return ScalarProgram(kinds, instructions, encoded_domains), registers, integer_bytes, tuple(origins), terminal_index
