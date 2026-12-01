"""Algorithm views retain the nominal input and observation of their exact subject."""

from dataclasses import dataclass, replace

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import Word
from naughtynodes.algebra.predicates import FinitePredicate, PredicateAlgebra
from naughtynodes.algorithms import Kernels
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.machine.analysis import EQUIVALENT, Equivalent, Inequivalent, equivalent
from naughtynodes.machine.labels import (
    BooleanBuilder,
    BooleanEnumeration,
    BooleanSource,
    LabelGraph,
    install_determinizer,
    install_equivalence,
    install_label_checkers,
    install_minimizer,
    install_product,
)
from naughtynodes.machine.operations import PRODUCT
from naughtynodes.machine.opt import DETERMINIZE, MINIMIZE
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.machine.weighted_output import WeightedOutputRelation
from naughtynodes.models import ExistentialAcceptor, WeightedTransducer
from naughtynodes.properties import (
    Checkers,
    Complete,
    Deterministic,
    FiniteConfigurations,
    FiniteControl,
    Functional,
    Property,
    Proven,
    Refuted,
    Scope,
    Unknown,
    UnknownCause,
    check,
)
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True)
class Labels:
    domain: Type[object]

    def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
        algebra = FinitePredicate.algebra(self.domain, evaluation)
        return LabelGraph(algebra, 0, (((algebra.universe, 0),),), ((),))


@dataclass
class Cursor:
    algebra: PredicateAlgebra[FinitePredicate[object]]
    epsilon_free: bool = True
    initial = 0

    def close(self) -> None:
        pass

    def accepting(self, state: int) -> bool:
        return True

    def successors(self, state: int) -> tuple[tuple[FinitePredicate[object], int], ...]:
        return ((self.algebra.universe, 0),)


@pytest.mark.parametrize("property_", (Complete, Deterministic, FiniteConfigurations, FiniteControl))
@pytest.mark.parametrize("foreign_context", (False, True))
def test_label_checkers_reject_foreign_input_before_issuing_or_caching_evidence(
    acceptor: ExistentialAcceptor[str], property_: Property[object], foreign_context: bool
) -> None:
    domain = FiniteSymbols(("0",), context=Context() if foreign_context else acceptor.context)
    provider = Capability[object, Labels](
        DefinitionKey("tests.bindings", "foreign-labels"), lambda _s: Labels(domain.type)
    )
    checks = Checkers()
    install_label_checkers(checks, provider, trusted=True)
    for _ in range(2):
        request = Evaluation()
        with pytest.raises(ContractError, match="input domain"):
            checks.evaluate(acceptor, property_, request)
        assert checks.known(request.snapshot(acceptor), property_, request) is None


def test_wrong_alphabet_cannot_establish_completeness_or_equivalence(alphabet: FiniteSymbols[str]) -> None:
    machines: list[ExistentialAcceptor[str]] = []
    for symbols in (("0",), ("0", "1")):
        with ExistentialAcceptor.builder(input_domain=alphabet) as b:
            q = b.state()
            b.set_initial(q)
            b.set_final(q)
            for symbol in symbols:
                b.transition(source=q, target=q, input=b.symbol(symbol))
            machines.append(b.finish())
    left, right = machines
    assert isinstance(equivalent(left.ir, right.ir), Inequivalent)
    labels = Labels(FiniteSymbols(("0",), context=alphabet.context).type)
    checks = Checkers()
    install_label_checkers(
        checks, Capability(DefinitionKey("tests.bindings", "projection"), lambda _s: labels), trusted=True
    )
    with pytest.raises(ContractError, match="input domain"):
        checks.evaluate(left, Complete, Evaluation())
    assert isinstance(check(left, Complete), Refuted)
    kernels = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(
        kernels,
        Capability(
            DefinitionKey("tests.bindings", "projected-source"),
            lambda _s: BooleanSource(lambda e: Cursor(labels.graph(e).algebra), total=True),
        ),
    )
    with pytest.raises(ContractError, match="input domain"):
        equivalent(left.ir, right.ir, kernels=kernels)


@dataclass(frozen=True)
class Relation:
    schema: MachineSchema


@pytest.mark.parametrize("scope", tuple(Scope))
def test_label_coverage_cannot_prove_uniqueness_of_output_transitions(scope: Scope) -> None:
    domain = FiniteSymbols[str](("a",))
    output = FiniteSymbols[str](("x", "y"), context=domain.context)
    with WeightedTransducer.builder(input_domain=domain, output_domain=output) as builder:
        first, last = builder.state(), builder.state()
        builder.set_initial(first)
        builder.set_final(last)
        for symbol in output.symbols:
            builder.transition(source=first, input=builder.symbol("a"), target=last, output=builder.word((symbol,)))
        source = builder.finish()

    @dataclass(frozen=True)
    class OutputLabels:
        relation: WeightedOutputRelation

        def graph(self, evaluation: Evaluation) -> LabelGraph[FinitePredicate[object]]:
            self.relation.observe(evaluation)
            algebra = FinitePredicate.algebra(self.relation.domain, evaluation)
            rows = tuple(tuple((algebra.universe, arc.target) for arc in row) for row in self.relation.rows)
            return LabelGraph(algebra, self.relation.initial, rows, tuple(() for _ in rows))

    def resolve(snapshot: Snapshot[object]) -> OutputLabels | None:
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, WeightedOutputRelation):
            return OutputLabels(snapshot.body.relation)
        return None

    checks = Checkers()
    install_label_checkers(checks, Capability(DefinitionKey("tests.bindings", "output-labels"), resolve), trusted=True)
    request = Evaluation()
    property_ = Deterministic.within(scope)
    result = checks.evaluate(source, property_, request)
    assert isinstance(result, Unknown) and result.cause is UnknownCause.UNSUPPORTED
    assert "complete transition outcomes" in result.reason
    assert checks.known(request.snapshot(source), property_, request) is None
    # Coverage is sufficient for finiteness and the existence of an enabled
    # successor, although it cannot distinguish the two emissions.
    for property_ in (FiniteControl, FiniteConfigurations):
        proof = checks.evaluate(source, property_.within(scope), request)
        assert isinstance(proof, Proven)
        proof.evidence.verify(request.snapshot(source), property_.within(scope))
    assert isinstance(checks.evaluate(source, Complete.within(scope), request), Refuted)
    assert isinstance(check(source, Functional), Refuted)
    assert source.transduce(("a",)) == {Word(output.type, (0,)): 1, Word(output.type, (1,)): 1}


@pytest.mark.parametrize("component", ("output", "aggregation", "selection", "output_monoid"))
def test_language_observation_does_not_erase_other_transition_semantics(
    acceptor: ExistentialAcceptor[str], component: str
) -> None:
    schema = acceptor.ir.schema
    unknown = DefinitionKey("tests.bindings", "unsupported")
    match component:
        case "output":
            schema = replace(schema, output=schema.input)
        case "aggregation":
            schema = replace(schema, aggregation=unknown)
        case "selection":
            schema = replace(schema, selection=unknown)
        case _:
            schema = replace(schema, output_monoid=unknown)
    source = MachineIR.from_relation(Relation(schema))
    checks = Checkers()
    install_label_checkers(
        checks,
        Capability(DefinitionKey("tests.bindings", "projected-labels"), lambda _s: Labels(schema.input)),
        trusted=True,
    )
    assert isinstance(checks.evaluate(source, Deterministic, Evaluation()), Unknown)
    for property_ in (FiniteConfigurations, FiniteControl, Complete):
        assert isinstance(checks.evaluate(source, property_, Evaluation()), Proven)


@pytest.mark.parametrize("operation", ("determinize", "minimize", "equivalent", "product"))
@pytest.mark.parametrize("mismatch", ("domain", "meaning", "parameters", "result"))
def test_boolean_consumers_bind_views_before_computing_or_publishing(
    acceptor: ExistentialAcceptor[str], operation: str, mismatch: str
) -> None:
    schema = acceptor.ir.schema
    assert schema.observation is not None
    observation = schema.observation
    if mismatch == "meaning":
        observation = replace(observation, meaning=DefinitionKey("tests.bindings", "other-observation"))
    elif mismatch == "parameters":
        observation = replace(observation, parameters=(("mode", "search"),))
    elif mismatch == "result":
        observation = replace(observation, result=schema.input)
    source = MachineIR.from_relation(Relation(replace(schema, observation=observation)))
    domain = FiniteSymbols(("0",), context=acceptor.context).type if mismatch == "domain" else schema.input
    labels = Labels(domain)
    checks = Checkers()
    # Finite config coverage remains independent of the terminal observation;
    # target-only determinism is restricted to the supported Boolean semantics.
    install_label_checkers(
        checks,
        Capability(DefinitionKey("tests.bindings", "source-labels"), lambda _s: Labels(schema.input)),
        trusted=True,
    )
    assert isinstance(checks.evaluate(source, FiniteConfigurations, Evaluation()), Proven)
    assert isinstance(checks.evaluate(source, Deterministic, Evaluation()), Proven if mismatch == "domain" else Unknown)
    enumeration = Capability[object, BooleanEnumeration[FinitePredicate[object]]](
        DefinitionKey("tests.bindings", "enumeration"),
        lambda _s: BooleanEnumeration(lambda e: (labels.graph(e), frozenset({0}))),
    )
    provider = Capability[object, BooleanSource[FinitePredicate[object]]](
        DefinitionKey("tests.bindings", "cursor"),
        lambda _s: BooleanSource(lambda e: Cursor(labels.graph(e).algebra), total=True),
    )

    def publish(
        graph: LabelGraph[FinitePredicate[object]], finals: frozenset[int], evaluation: Evaluation
    ) -> Snapshot[MachineBody]:
        raise AssertionError("A foreign view cannot reach the destination builder.")

    builder = Capability[object, BooleanBuilder[FinitePredicate[object]]](
        DefinitionKey("tests.bindings", "builder"), lambda _s: BooleanBuilder(publish, accepts=lambda _a, _e: True)
    )
    request = Evaluation()
    message = "input domain" if mismatch == "domain" else "acceptance observation"
    with pytest.raises(ContractError, match=message):
        if operation in ("determinize", "minimize"):
            contract, install = (
                (DETERMINIZE, install_determinizer) if operation == "determinize" else (MINIMIZE, install_minimizer)
            )
            unary = Kernels[MachineBody, None, Snapshot[MachineBody]](contract.definition, STAGE)
            install(unary, enumeration, builder)
            unary.run(source, None, request, checkers=checks)
        elif operation == "equivalent":
            comparison = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
                EQUIVALENT.definition, STAGE
            )
            install_equivalence(comparison, provider)
            comparison.run(source, request.snapshot(source), request, checkers=checks)
        else:
            product = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](PRODUCT, STAGE)
            install_product(product, provider)
            product.run(source, request.snapshot(source), request, checkers=checks)


def test_epsilon_enumerator_cannot_replace_a_valid_cursor_with_a_foreign_domain(
    acceptor: ExistentialAcceptor[str],
) -> None:
    foreign = Labels(FiniteSymbols(("0",), context=acceptor.context).type)
    kernels = Kernels[MachineBody, Snapshot[MachineBody], Equivalent | Inequivalent[object]](
        EQUIVALENT.definition, STAGE
    )
    install_equivalence(
        kernels,
        Capability[object, BooleanSource[FinitePredicate[object]]](
            DefinitionKey("tests.bindings", "epsilon-cursor"),
            lambda _s: BooleanSource(
                lambda e: Cursor(FinitePredicate.algebra(acceptor.ir.schema.input, e), False), total=True
            ),
        ),
        enumeration=Capability[object, BooleanEnumeration[FinitePredicate[object]]](
            DefinitionKey("tests.bindings", "foreign-epsilon-graph"),
            lambda _s: BooleanEnumeration(lambda e: (foreign.graph(e), frozenset({0}))),
        ),
    )
    with pytest.raises(ContractError, match="input domain"):
        equivalent(acceptor.ir, acceptor.ir, kernels=kernels)
