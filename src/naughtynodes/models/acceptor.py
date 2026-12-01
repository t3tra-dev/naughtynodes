"""Finite-word recognition with explicit branching and property refinements.

Recognizer and acceptor are conventional names for language-recognizing machines;
the Existential qualifier, rather than the word acceptor, restricts branching.
NFA and DFA here are generalized finite-configuration models: neither requires a
finite alphabet, and DFA permits missing transitions. CompleteDFA adds transition totality.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from dataclasses import InitVar, dataclass, field
from typing import ClassVar, Self, final

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.symbol_spaces import InputDomain
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import Snapshot, Stage
from naughtynodes.machine.builders import MachineBuilder
from naughtynodes.machine.repr import SUCCESSORS, MachineBody, MachineIR
from naughtynodes.models.query import InputRuntime, WordQuery, acceptance_query
from naughtynodes.models.refinement import Declaration, ModelCheck, ModelType, bind_proofs, check_model
from naughtynodes.properties import Checkers, Complete, Deterministic, EpsilonFree, Evidence, FiniteConfigurations
from naughtynodes.semantics.acceptance import acceptor_schema, existential_acceptance
from naughtynodes.standard import acceptance
from naughtynodes.transition import MachineSchema, Transition, TransitionSource


def _language(schema: MachineSchema, domain: Type[object]) -> None:
    if schema.observation != acceptor_schema(domain).observation:
        raise ContractError("Language recognition requires the declared finite-word Boolean observation.")


def _existential(schema: MachineSchema, _domain: Type[object]) -> None:
    if not existential_acceptance(schema):
        raise ContractError(
            "ExistentialAcceptor requires finite-word existential acceptance without output or path weights."
        )


@dataclass(frozen=True, slots=True)
class LanguageRecognizer[S: Hashable](metaclass=ModelType, _meanings=(_language,)):
    """Boolean observation on finite words, without imposing a branching strategy.

    This declares language membership semantics, not a total decision procedure.
    Configuration finiteness, enumeration and terminating execution are separate
    contracts. An unsupported query or exhausted budget is not a rejection.
    """

    __model__: ClassVar[Declaration]

    input_domain: InputDomain[S]
    ir: MachineIR
    runtime: InputRuntime[S, bool] | None = field(default=None, kw_only=True, repr=False, compare=False)
    proofs: tuple[Evidence[object], ...] = field(default=(), kw_only=True, repr=False)
    evaluation: InitVar[Evaluation | None] = field(default=None, kw_only=True)
    _query: WordQuery[S, bool] = field(init=False, repr=False, compare=False)

    @final
    def __post_init__(self, evaluation: Evaluation | None) -> None:
        object.__setattr__(
            self, "proofs", bind_proofs(self.__model__, self.ir, self.input_domain.type, self.proofs, evaluation)
        )
        runtime = self.runtime or acceptance()
        object.__setattr__(self, "_query", acceptance_query(self.ir, self.input_domain, runtime))

    @classmethod
    def view(
        cls,
        source: LanguageRecognizer[S],
        *,
        proofs: tuple[Evidence[object], ...] = (),
        evaluation: Evaluation | None = None,
    ) -> Self:
        """Bind supplied facts to the same IR; do not run checkers or change its meaning."""
        return cls(
            source.input_domain,
            source.ir,
            runtime=source.runtime,
            proofs=(*source.proofs, *proofs),
            evaluation=evaluation,
        )

    @classmethod
    def check(
        cls,
        source: LanguageRecognizer[S],
        *,
        checkers: Checkers | None = None,
        budget: ResourceBudget | None = None,
        evaluation: Evaluation | None = None,
    ) -> ModelCheck[Self]:
        request = Evaluation.request(budget, evaluation)
        checks = checkers if checkers is not None else (source.runtime or acceptance()).checkers
        return check_model(
            cls.__model__,
            source.ir,
            source.input_domain.type,
            source.proofs,
            checks,
            request,
            lambda proofs, e: cls.view(source, proofs=proofs, evaluation=e),
        )

    @property
    def context(self) -> Context:
        return self.ir.context

    @property
    def stage(self) -> Stage:
        return self.ir.stage

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[MachineBody]:
        return evaluation.snapshot(self.ir)

    def transitions(
        self,
        state: int,
        *,
        budget: ResourceBudget | None = None,
        capability: Capability[object, TransitionSource] = SUCCESSORS,
    ) -> Iterator[Transition]:
        return iter(self.ir.successors(state, Evaluation(budget), capability=capability))

    def accepts(
        self, word: Iterable[S], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        evaluation = Evaluation.request(budget, evaluation)
        if self.proofs:
            (self.runtime or acceptance()).checkers.adopt_view(self, evaluation)
        return self._query.run(word, evaluation)


class ExistentialAcceptor[S: Hashable](LanguageRecognizer[S], _meanings=(_existential,)):
    """Existence of a finite accepting run over the complete input word; epsilon is allowed.

    Neither configuration finiteness, alphabet finiteness nor enumeration follows
    from this semantic family. Those are separate properties and capabilities.
    """

    __slots__ = ()

    @classmethod
    def builder[T: Hashable](
        cls, *, input_domain: FiniteSymbols[T], runtime: InputRuntime[T, bool] | None = None
    ) -> MachineBuilder[T, ExistentialAcceptor[T]]:
        if cls is not ExistentialAcceptor:
            raise ContractError("Build an ExistentialAcceptor first, then bind the declared model with view().")
        return MachineBuilder(input_domain, lambda ir: ExistentialAcceptor(input_domain, ir, runtime=runtime))


class FiniteAcceptor[S: Hashable](ExistentialAcceptor[S], requires=(FiniteConfigurations,)):
    """Existential acceptor with finitely many complete configurations; also named NFA.

    Epsilon transitions and infinite input domains are permitted. Enumeration is
    a separate capability, and the recognized language need not be finite.
    """

    __slots__ = ()


class DFA[S: Hashable](FiniteAcceptor[S], requires=(Deterministic, EpsilonFree)):
    """Generalized partial DFA: finite configurations, deterministic, epsilon-free.

    A missing transition rejects the input; completeness is not required. The
    input domain may be infinite. FiniteAlphabet and Complete are additional
    requirements for the classical finite-alphabet, total-transition convention.
    """

    __slots__ = ()


class CompleteDFA[S: Hashable](DFA[S], requires=(Complete,)):
    """A generalized DFA with a transition for every configuration/input pair.

    Completeness covers the entire declared domain, which may still be infinite.
    """

    __slots__ = ()


# Semantic alias: permits epsilon and deterministic machines, not just machines
# that exhibit nondeterminism. The alphabet is not required to be finite.
NFA = FiniteAcceptor
