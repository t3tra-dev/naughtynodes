"""Explicit extension bundles, checked dependencies and isolated host construction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import cast

from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, DiagnosticError
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.registry import DefinitionKey, Registry


@dataclass(frozen=True, slots=True)
class Export:
    kind: str
    definition: DefinitionKey

    def __post_init__(self) -> None:
        if type(self.kind) is not str or not self.kind or type(self.definition) is not DefinitionKey:
            raise ContractError("An extension export needs a nonempty registration kind.")


@dataclass(frozen=True, slots=True)
class Registration[H]:
    """A manifest entry paired with installation and an actual-registry check."""

    export: Export
    install: Callable[[H, Evaluation], None]
    present: Callable[[H, Evaluation], bool]

    def __post_init__(self) -> None:
        if type(self.export) is not Export or not callable(self.install) or not callable(self.present):
            raise ContractError("Registrations require an export, installer and registry predicate.")


@dataclass(frozen=True, slots=True)
class Extension[H]:
    definition: DefinitionKey
    requires: tuple[DefinitionKey, ...]
    exports: tuple[Export, ...]
    install: Callable[[H, Evaluation], None]
    verify: Callable[[H, Evaluation], None]

    def __post_init__(self) -> None:
        if type(self.requires) is not tuple or type(self.exports) is not tuple:
            raise ContractError("Extension dependencies and exports must be immutable tuples.")
        if (
            type(self.definition) is not DefinitionKey
            or any(type(key) is not DefinitionKey for key in self.requires)
            or any(type(export) is not Export for export in self.exports)
            or not callable(cast(object, self.install))
            or not callable(cast(object, self.verify))
        ):
            raise ContractError("Extensions require definition keys, exports and executable installers/verifiers.")
        if len(set(self.requires)) != len(self.requires) or len(set(self.exports)) != len(self.exports):
            raise ContractError("Extension dependencies and exports must be distinct.")

    @classmethod
    def from_registrations(
        cls,
        definition: DefinitionKey,
        requires: tuple[DefinitionKey, ...],
        registrations: tuple[Registration[H], ...],
        *,
        verify: Callable[[H, Evaluation], None] | None = None,
    ) -> Extension[H]:
        if type(registrations) is not tuple or any(
            not isinstance(cast(object, item), Registration) for item in registrations
        ):
            raise ContractError("Extension registrations must be immutable.")

        def install(host: H, evaluation: Evaluation) -> None:
            for registration in registrations:
                evaluation.consume(operations=1)
                registration.install(host, evaluation)

        def check(host: H, evaluation: Evaluation) -> None:
            for registration in registrations:
                evaluation.consume(operations=1)
                answer = registration.present(host, evaluation)
                if type(answer) is not bool or not answer:
                    raise ContractError(f"Extension did not publish its declared export: {registration.export}.")
            if verify is not None:
                verify(host, evaluation)

        return cls(definition, requires, tuple(item.export for item in registrations), install, check)


@dataclass(frozen=True, slots=True)
class Installation[H]:
    host: H
    extensions: tuple[DefinitionKey, ...]
    exports: tuple[Export, ...]


class Extensions[H]:
    """No auto-imports or implicit trust grants. Installers configure a fresh host.

    The factory must return a new host; callbacks must confine registration to it.
    A failed installation is not published. External side effects of arbitrary
    Python callbacks are outside this transaction and cannot be rolled back.
    """

    def __init__(self) -> None:
        self._registry = Registry[Extension[H]]()

    def register(self, extension: Extension[H]) -> None:
        self._registry.register(extension.definition, extension)

    def resolve(self, requested: tuple[DefinitionKey, ...], evaluation: Evaluation) -> tuple[Extension[H], ...]:
        if type(requested) is not tuple:
            raise ContractError("Requested extensions must be an immutable tuple.")
        ordered: list[Extension[H]] = []
        active: set[DefinitionKey] = set()
        complete: set[DefinitionKey] = set()
        owners: dict[Export, DefinitionKey] = {}
        pending = [(key, False) for key in reversed(requested)]
        evaluation.consume(bytes=24 * len(pending))
        while pending:
            evaluation.consume(operations=1)
            key, ready = pending.pop()
            if key in complete:
                continue
            extension = self._registry.require(key)
            if not ready:
                if key in active:
                    raise ContractError(f"Cyclic extension dependency at {key}.")
                active.add(key)
                evaluation.consume(bytes=48 + 24 * len(extension.requires))
                pending.append((key, True))
                pending.extend((dependency, False) for dependency in reversed(extension.requires))
                continue
            for export in extension.exports:
                evaluation.consume(operations=1, bytes=48)
                if export in owners:
                    raise ContractError(f"Extension export conflict for {export}: {owners[export]} and {key}.")
                owners[export] = key
            active.remove(key)
            complete.add(key)
            ordered.append(extension)
        return tuple(ordered)

    def build(
        self,
        requested: tuple[DefinitionKey, ...],
        factory: Callable[[], H],
        evaluation: Evaluation,
        *,
        discard: Callable[[H], None] | None = None,
    ) -> Installation[H]:
        ordered = self.resolve(requested, evaluation)
        host = factory()
        try:
            for extension in ordered:
                evaluation.consume(operations=1)
                extension.install(host, evaluation)
            # Verify the final combined host, catching interference from later installers.
            for extension in ordered:
                evaluation.consume(operations=1)
                extension.verify(host, evaluation)
                evaluation.record(Diagnostic("verified-extension", str(extension.definition)))
        except BaseException as error:
            if discard is not None:
                try:
                    discard(host)
                except BaseException as cleanup:
                    error.add_note(f"Discarding an extension host failed: {cleanup}")
                    evaluation.record(Diagnostic("extension-cleanup-failed", str(cleanup), cleanup_failed=True))
                    if isinstance(error, DiagnosticError):
                        error.diagnostic = replace(error.diagnostic, cleanup_failed=True)
            raise
        return Installation(host, tuple(e.definition for e in ordered), tuple(x for e in ordered for x in e.exports))
