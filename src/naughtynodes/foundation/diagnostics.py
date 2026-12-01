"""Failures at construction, execution, and resource boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    message: str
    details: tuple[tuple[str, str], ...] = ()
    path: tuple[str, ...] = ()
    # Cleanup failure is operational, including when its original exception is Undefined.
    cleanup_failed: bool = field(default=False, kw_only=True)

    def with_context(self, **details: str) -> Diagnostic:
        """Add wrapper context without replacing the original failure or its coordinates."""
        return replace(self, details=tuple((details | dict(self.details)).items()))


class DiagnosticError(Exception):
    def __init__(self, message: str, *, diagnostic: Diagnostic | None = None) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic or Diagnostic(type(self).__name__, message)

    def raise_if_cleanup_failed(self) -> None:
        """An operational cleanup failure cannot become fallback or an unknown observation."""
        if self.diagnostic.cleanup_failed:
            raise self


class ContractError(DiagnosticError, ValueError):
    """A type, stage, or semantic contract was violated."""


class Undefined(DiagnosticError):
    """A partial semantic operation has no result at this input or config.

    The observation's interpreter decides whether another path or an upstream
    rejection makes this outcome irrelevant. Diagnostic codes describe the cause;
    they never determine this classification. A failure marked cleanup_failed
    must propagate even when an interpreter could discard the semantic outcome.
    """


class ContextMismatch(ContractError):
    """Values from independent contexts were combined."""


class ConstructionError(ContractError):
    """A draft cannot be used or committed in its current state."""


class MissingImplementation(DiagnosticError, NotImplementedError):
    """A declared operation or route has no executable implementation."""


class PreconditionError(ContractError):
    """An operation's semantic preconditions have not been proven."""


class ResourceLimit(DiagnosticError, RuntimeError):
    """Evaluation stopped without publishing a partial result."""


@dataclass(frozen=True, slots=True)
class ExpressionOrigin:
    stage: str
    region: str
    expression: int
    operation: str


@dataclass(frozen=True, slots=True)
class SourceMap:
    """Nonsemantic adapter metadata. It grants no evidence or executable meaning."""

    instructions: tuple[ExpressionOrigin, ...]
    rules: tuple[int, ...]
    fields: tuple[str, ...]

    def describe(self, details: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
        result = dict(details)
        instruction = result.get("instruction")
        if instruction is not None and 0 <= int(instruction) < len(self.instructions):
            origin = self.instructions[int(instruction)]
            result.update(
                stage=origin.stage, region=origin.region, expression=str(origin.expression), op=origin.operation
            )
        rule = result.get("rule")
        if rule is not None and 0 <= int(rule) < len(self.rules):
            result["rule"] = str(self.rules[int(rule)])
        field = result.get("field")
        if field is not None and 0 <= int(field) < len(self.fields):
            result["field_name"] = self.fields[int(field)]
        return tuple(result.items())
