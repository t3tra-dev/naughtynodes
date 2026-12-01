"""Surface queries and extension adapters share requests, registrations and publication contracts."""

from collections.abc import Iterator
from dataclasses import replace
from typing import assert_type

import pytest
from nn_demo import language_rules, twice
from nn_demo.symbolic import END_INT, IntegerInputs, SymbolicBuilder, integer_domain
from nn_demo.symbolic import execution as symbolic_execution
from nn_demo.symbolic import install as install_symbolic_algorithms
from nn_demo.symbolic_lowering import ENCODE, IntervalBackend, encode, encoded_kernels
from nn_demo.symbolic_lowering import install as install_symbolic
from nn_demo.word_adapter import install, wrap
from tests.test_captures import matcher
from tests.test_register_transducer import delayed
from tests.test_scalar_interpretations import Symbols
from tests.test_symbolic_extension import sample as symbolic_sample
from tests.test_weighted_output import machine as weighted_machine

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.acceptor import FINITE_TABLE
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.encoded.operations import accepts
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.evaluation import LegalizationContract, Obligation
from naughtynodes.machine.repr import STAGE, MachineIR
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer, Lexer, RankedRewriter
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Checker,
    Checkers,
    Deterministic,
    Property,
    Proven,
    Verdict,
    check,
    require,
)
from naughtynodes.standard import acceptance, capturing, tokenization, transduction
from naughtynodes.target_contracts import Support, SupportReport


def test_one_shot_input_and_analysis_share_one_request(acceptor: ExistentialAcceptor[str]) -> None:
    received: list[str] = []

    def word() -> Iterator[str]:
        for symbol in "010":
            received.append(symbol)
            yield symbol

    request = Evaluation()
    assert acceptor.accepts(word(), evaluation=request)
    assert received == list("010")
    before = request.usage
    observed = Property(DefinitionKey("tests.api", "shared-request"), bool)
    checks = Checkers()

    def inspect(_snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
        assert evaluation is request
        evaluation.consume(operations=7)
        return Assessment(Verdict.PROVEN)

    checks.register(Checker(observed.definition, observed, STAGE, inspect), trusted=True)
    proven = check(acceptor, observed, checkers=checks, evaluation=request)
    assert isinstance(proven, Proven)
    proven.evidence.verify(request.snapshot(acceptor), observed)
    assert request.usage.operations > before.operations
    encoded = Compiler().lower(acceptor, to=EncodedIR, evaluation=request)
    assert accepts(encoded, (0, 1, 0), evaluation=request)
    assert request.usage.bytes > before.bytes

    with pytest.raises(ContractError, match="either"):
        acceptor.accepts(word(), budget=ResourceBudget(), evaluation=request)
    with pytest.raises(ContractError, match="either"):
        check(acceptor, Deterministic, budget=ResourceBudget(), evaluation=request)
    assert received == list("010")


@pytest.mark.parametrize("kind", ("capture", "lexer", "ranked", "weighted"))
def test_reference_queries_reuse_the_callers_budget_and_accept_iterators(kind: str) -> None:
    word = "ab"
    if kind == "capture":
        captured = matcher()
        reference, expected = captured.reference_match, captured.match(word)
    elif kind == "lexer":
        with Lexer.builder(input_domain=FiniteSymbols(tuple(word))) as builder:
            builder.rule("word", (word,))
            lexer = builder.finish()
        reference, expected = lexer.reference_tokenize, lexer.tokenize(word)
    elif kind == "ranked":
        ranked = RankedRewriter.from_rules(vocabulary=FiniteSymbols(tuple("abX")), rules=(("a", "b", "X", 0),))
        reference, expected = ranked.reference_rewrite, ranked.rewrite(word)
    else:
        weighted = weighted_machine()
        word = "a"
        reference, expected = weighted.reference_transduce, weighted.transduce(word)
    request = Evaluation()
    assert reference(iter(word), evaluation=request) == expected
    assert request.usage.operations > 0 and request.usage.bytes > 0
    with pytest.raises(ResourceLimit):
        reference(iter(word), budget=ResourceBudget(max_operations=0))
    with pytest.raises(ContractError, match="either"):
        reference(iter(word), budget=ResourceBudget(), evaluation=request)


@pytest.mark.parametrize("semantic_input", (False, True))
def test_rational_query_binds_input_representation_and_accounts_for_collection(semantic_input: bool) -> None:
    from naughtynodes.algebra.rational import Rational
    from naughtynodes.algorithms import Kernel, Kernels
    from naughtynodes.execution import Execution
    from naughtynodes.machine.rational import RationalArc, RationalRelation
    from naughtynodes.machine.repr import MachineBody
    from naughtynodes.models import RationalMachine
    from naughtynodes.semantics.rational import RATIONAL_RESULT
    from naughtynodes.semantics.weights import WEIGHTED_RELATION
    from naughtynodes.semantics.words import SYMBOL_WORD_INPUT

    domain = FiniteSymbols[int]((5, 0))
    ir = MachineIR.from_relation(
        RationalRelation(
            domain.type, 0, (Rational(1),), ((RationalArc(0, 0, Rational(2)), RationalArc(1, 0, Rational(3))),)
        )
    )
    model = RationalMachine(domain, ir)
    executed: list[tuple[int, ...]] = []
    if semantic_input:
        runtime = Execution[tuple[int, ...], Rational](
            WEIGHTED_RELATION, Planner(), inputs=SYMBOL_WORD_INPUT, result=RATIONAL_RESULT.definition
        )
        kernels = Kernels[MachineBody, tuple[int, ...], Rational](
            DefinitionKey("tests.query", "rational-symbols"), STAGE, inputs=SYMBOL_WORD_INPUT, result=RATIONAL_RESULT
        )

        def run(_snapshot: Snapshot[MachineBody], word: tuple[int, ...], request: Evaluation) -> Rational:
            assert word == (5, 0)
            request.consume(operations=len(word))
            executed.append(word)
            return Rational(6)

        kernels.register(Kernel(kernels.operation, lambda _: True, run))
        runtime.register(kernels.operation, MachineIR, kernels)
        model = replace(model, runtime=runtime)
    received: list[int] = []

    def word() -> Iterator[int]:
        for symbol in (5, 0):
            received.append(symbol)
            yield symbol

    request = Evaluation()
    assert model.weight(word(), evaluation=request) == Rational(6)
    assert received == [5, 0] and request.usage.bytes > 0
    assert executed == ([(5, 0)] if semantic_input else [])
    with pytest.raises(ResourceLimit):
        model.weight(iter((5, 0)), budget=ResourceBudget(max_bytes=0))
    assert len(executed) == int(semantic_input)


@pytest.mark.parametrize("semantic_input", (False, True))
def test_ranked_query_keeps_total_output_and_input_representation(semantic_input: bool) -> None:
    from naughtynodes.algorithms import Kernel, Kernels
    from naughtynodes.execution import Execution
    from naughtynodes.ranked import STAGE, RankedBody, RankedIR
    from naughtynodes.semantics.rewrite import RANKED_REWRITE
    from naughtynodes.semantics.words import SYMBOL_WORD_INPUT, TOTAL_WORD_RESULT

    vocabulary = FiniteSymbols[int]((5, 0, 17))
    model = RankedRewriter.from_rules(vocabulary=vocabulary, rules=((5, 0, 17, 0),))
    executed: list[tuple[int, ...]] = []
    if semantic_input:
        runtime = Execution[tuple[int, ...], tuple[int, ...]](
            RANKED_REWRITE, Planner(), inputs=SYMBOL_WORD_INPUT, result=TOTAL_WORD_RESULT.definition
        )
        kernels = Kernels[RankedBody, tuple[int, ...], tuple[int, ...]](
            DefinitionKey("tests.query", "ranked-symbols"), STAGE, inputs=SYMBOL_WORD_INPUT, result=TOTAL_WORD_RESULT
        )

        def run(_snapshot: Snapshot[RankedBody], word: tuple[int, ...], request: Evaluation) -> tuple[int, ...]:
            assert word in ((), (5, 0))
            request.consume(operations=1 + len(word))
            executed.append(word)
            return (2,) if word else ()

        kernels.register(Kernel(kernels.operation, lambda _: True, run))
        runtime.register(kernels.operation, RankedIR, kernels)
        model = replace(model, runtime=runtime)
    received: list[int] = []

    def word() -> Iterator[int]:
        for symbol in (5, 0):
            received.append(symbol)
            yield symbol

    request = Evaluation()
    assert model.rewrite(word(), evaluation=request) == model.reference_rewrite((5, 0)) == (17,)
    assert received == [5, 0] and request.usage.bytes > 0
    assert model.rewrite(()) == ()
    assert executed == ([(5, 0), ()] if semantic_input else [])
    with pytest.raises(ResourceLimit):
        model.rewrite(iter((5, 0)), budget=ResourceBudget(max_bytes=0))
    assert len(executed) == 2 * int(semantic_input)


def test_custom_routes_are_shared_by_compilation_and_semantic_execution(alphabet: FiniteSymbols[str]) -> None:
    host = Compiler(checkers=Checkers(), language_rules=language_rules(alphabet))
    runtime = host.runtime(acceptance)
    assert_type(runtime, Execution[tuple[int, ...], bool])
    source = twice(alphabet, "0")
    query = runtime.plan(source)
    request = Evaluation()
    assert query.run((0, 0), request)
    assert not query.run((0,), request)
    artifact = host.lower(source, to=EncodedIR, evaluation=request)
    assert accepts(artifact, (0, 0), evaluation=request)
    assert runtime.planner is host.planner and runtime.checkers is host.checkers
    # Sharing the same registrations never installs the standard routes twice.
    for other in (host.runtime(transduction), host.runtime(tokenization), host.runtime(capturing)):
        assert other.planner is host.planner and other.checkers is host.checkers
    isolated = acceptance(planner=Planner(), checkers=Checkers())
    with pytest.raises(MissingImplementation):
        isolated.plan(source).run((0, 0), Evaluation())


@pytest.mark.parametrize("detached", ("planner", "checkers"))
def test_host_runtime_factory_cannot_replace_the_shared_registries(detached: str) -> None:
    host = Compiler(checkers=Checkers())

    def factory(*, planner: Planner, checkers: Checkers) -> Execution[tuple[int, ...], bool]:
        return acceptance(
            planner=Planner() if detached == "planner" else planner,
            checkers=Checkers() if detached == "checkers" else checkers,
        )

    with pytest.raises(ContractError, match="preserve the host"):
        host.runtime(factory)
    runtime = host.runtime(acceptance)
    assert runtime.planner is host.planner and runtime.checkers is host.checkers


def test_host_runtime_binds_provider_registrations_at_creation_without_merging_instances() -> None:
    from nn_demo.weighted_configs import CONFIGS, Periodic

    from naughtynodes.machine.weighted_output import WEIGHTED_CONFIGS
    from naughtynodes.models import WeightedTransducer
    from naughtynodes.semantics.weights import WeightedOutputs
    from naughtynodes.standard import weighted_transduction

    # An explicit empty planner makes this a traversal-only host, with no alternate lowering routes.
    host = Compiler(planner=Planner(), checkers=Checkers())
    before = host.runtime(weighted_transduction)
    host.planner.providers.register(STAGE, WEIGHTED_CONFIGS, CONFIGS)
    after = host.runtime(weighted_transduction)
    assert_type(after, Execution[tuple[int, ...], WeightedOutputs])
    assert before is not after
    domain = FiniteSymbols[str](("a",))
    source = MachineIR.from_relation(Periodic(domain.type, 2))
    with pytest.raises(MissingImplementation):
        before.plan(source).run((), Evaluation())
    assert after.plan(source).run((), Evaluation()).entries == (((), 1),)
    left = WeightedTransducer(domain, domain, source, runtime=after)
    right = WeightedTransducer(domain, domain, source, runtime=after)
    assert left.compose(right).transduce(("a", "a"))
    # Even the same host can bind different execution candidates. Share the returned runtime explicitly.
    independently_bound = replace(right, runtime=host.runtime(weighted_transduction))
    with pytest.raises(ContractError, match="shared execution"):
        left.compose(independently_bound)


def test_shared_routes_keep_external_step_providers_at_each_representation() -> None:
    domain = FiniteSymbols(tuple("ab"))
    source = wrap(delayed(domain, "a").ir, Evaluation())
    host = Compiler(checkers=Checkers())
    install(host.planner)
    runtime = host.runtime(transduction)
    model = FunctionalWordTransducer(domain, domain, source, runtime=runtime)
    request = Evaluation()
    assert model.transduce(iter("ab"), evaluation=request) == ("a", "b")
    encoded = host.lower(source, to=EncodedIR, evaluation=request)
    assert runtime.plan(encoded).run((0, 1), request) == (0, 1)


def test_word_composition_selects_host_kernels_below_the_surface_and_keeps_terminal_outputs() -> None:
    from tests.test_word_configs import finite_identity

    from naughtynodes.algorithms import BinaryKernel, Kernels
    from naughtynodes.machine.operations import COMPOSE, compose, composition_kernels
    from naughtynodes.machine.repr import MachineBody, TransducerRelation

    host = Compiler(checkers=Checkers())
    runtime = host.runtime(transduction)
    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain, runtime=runtime) as builder:
        state = builder.state()
        builder.set_initial(state)
        builder.set_final(state, output=builder.word(("b",)))
        builder.transition(source=state, target=state, input=builder.symbol("a"), output=builder.word(("a",)))
        source = builder.finish()
    identity = replace(finite_identity(domain), runtime=runtime)
    required = Property(DefinitionKey("tests.host", "native-composition-input"), bool)
    host.checkers.register(
        Checker(required.definition, required, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
    )
    called: list[Evaluation] = []
    defaults = composition_kernels()

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], request: Evaluation) -> MachineBody:
        called.append(request)
        assert left is request.snapshot(source)
        return defaults.run(source.ir, right, request, checkers=host.checkers)

    extensions = Kernels[MachineBody, Snapshot[MachineBody], MachineBody](COMPOSE, STAGE)
    extensions.register(
        BinaryKernel(
            DefinitionKey("tests.host", "native-composition"),
            lambda snapshot: isinstance(snapshot.body.relation, TransducerRelation),
            run,
            requires=(required,),
            right_requires=(required,),
            priority=10,
        )
    )
    host.planner.kernels.register(extensions)
    combined = automata.compose(source, identity)
    assert not called and not combined.ir.reference.cached
    request = Evaluation()
    assert combined.transduce(("a",), evaluation=request) == ("a", "b")
    assert called == [request]
    assert isinstance(request.snapshot(combined).body.relation, TransducerRelation)
    assert combined.transduce(()) == ("b",)
    assert combined.transduce(("b",)) is None
    # The same Machine entry accepts config factors; their own terminal semantics remain a pipeline.
    delayed_identity = replace(delayed(domain, "a"), runtime=runtime)
    for composed in (
        automata.compose(source, delayed_identity),
        FunctionalWordTransducer(
            domain,
            domain,
            compose(source.ir, delayed_identity.ir, planner=host.planner, checkers=host.checkers),
            runtime=runtime,
        ),
    ):
        assert composed.transduce(("a",)) == ("a", "b")
        assert composed.transduce(()) == ("b",)
        assert composed.transduce(("b",)) is None
    assert called == [request]


def test_weighted_providers_and_operation_kernels_share_one_compilation_host() -> None:
    from nn_demo.weighted_configs import Periodic, install

    from naughtynodes.algorithms import BinaryKernel, Kernels
    from naughtynodes.encoded.lowering.from_weighted_output import lower
    from naughtynodes.machine.repr import MachineBody
    from naughtynodes.machine.weighted_output import (
        COMPOSE,
        WEIGHTED_CONFIGS,
        WEIGHTED_ENUMERATION,
        composition_kernels,
    )
    from naughtynodes.models import WeightedTransducer
    from naughtynodes.standard import weighted_transduction

    domain = FiniteSymbols(("a",))
    host = Compiler(checkers=Checkers())
    install(host.planner)
    runtime = host.runtime(weighted_transduction)
    first, second = (
        WeightedTransducer(domain, domain, MachineIR.from_relation(Periodic(domain.type, n)), runtime=runtime)
        for n in (2, 3)
    )
    called: list[Evaluation] = []
    required = Property(DefinitionKey("tests.providers", "composition-input"), bool)
    host.checkers.register(
        Checker(required.definition, required, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
    )
    defaults = composition_kernels(
        host.planner.providers.extend(STAGE, WEIGHTED_CONFIGS),
        host.planner.providers.extend(STAGE, WEIGHTED_ENUMERATION),
    )

    def run(left: Snapshot[MachineBody], right: Snapshot[MachineBody], e: Evaluation) -> Snapshot[MachineBody]:
        called.append(e)
        e.consume(operations=3)
        assert left is e.snapshot(first)
        return defaults.run(first.ir, right, e, checkers=host.checkers)

    extensions = Kernels[MachineBody, Snapshot[MachineBody], Snapshot[MachineBody]](COMPOSE, STAGE)
    extensions.register(
        BinaryKernel(
            DefinitionKey("tests.providers", "weighted-compose"),
            lambda _: True,
            run,
            requires=(required,),
            right_requires=(required,),
            priority=10,
        )
    )
    host.planner.kernels.register(extensions)
    result = automata.compose(first, second)
    assert result.runtime is runtime and not result.ir.reference.cached and not called
    request = Evaluation()
    expected = result.transduce(("a",) * 6, evaluation=request)
    assert called == [request] and len(expected) == 1
    assert next(iter(expected)).symbols == ("a",) * 6
    assert tuple(expected.values()) == (1,)
    assert result.transduce(("a",) * 2) == {}
    # The same registration also supplies finite enumeration for a single external factor.
    for source, word in ((first, (0, 0)), (result, (0,) * 6)):
        encoded = host.lower(source, to=EncodedIR, evaluation=request)
        assert runtime.plan(encoded).run(word, request).entries == ((word, 1),)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(lower(first.ir))


def test_external_boolean_model_reuses_the_standard_surface_and_shared_host(acceptor: ExistentialAcceptor[str]) -> None:
    host = Compiler(checkers=Checkers())
    install_symbolic_algorithms(host.planner, host.checkers, trusted=True)
    install_symbolic(host)
    runtime = host.runtime(symbolic_execution)
    original = symbolic_sample(acceptor.context)
    domain = IntegerInputs(integer_domain(acceptor.context))
    symbolic = ExistentialAcceptor(domain, original.ir, runtime=runtime)
    finite = replace(acceptor, runtime=runtime)
    request = Evaluation()
    assert finite.accepts(iter("010"), evaluation=request)
    assert symbolic.accepts(iter((99,)), evaluation=request)
    assert not symbolic.accepts(iter((999,)), evaluation=request)
    assert not symbolic.accepts((), evaluation=request)
    assert request.usage.operations > 0 and request.usage.bytes > 0
    assert runtime.planner is host.planner and runtime.checkers is host.checkers
    assert isinstance(check(symbolic, Deterministic, checkers=host.checkers, evaluation=request), Proven)
    assert host.compile(symbolic, target=IntervalBackend(), evaluation=request).accepts((99,))
    for derived in (
        automata.determinize(symbolic),
        automata.minimize(symbolic),
        automata.product(symbolic, symbolic),
    ):
        assert derived.runtime is runtime
        assert derived.accepts((99,), evaluation=request)
        assert not derived.accepts((999,), evaluation=request)
    independent = ExistentialAcceptor(domain, original.ir, runtime=symbolic_execution())
    with pytest.raises(ContractError, match="shared execution"):
        automata.product(symbolic, independent)
    with pytest.raises(ContractError, match="shared execution"):
        automata.equivalent(symbolic, independent)

    consumed: list[int] = []

    def invalid() -> Iterator[int]:
        for value in (99, END_INT, 0):
            consumed.append(value)
            yield value

    before = request.usage
    with pytest.raises(ContractError) as error:
        symbolic.accepts(invalid(), evaluation=request)
    assert consumed == [99, END_INT]
    assert dict(error.value.diagnostic.details)["position"] == "1"
    assert request.usage.operations > before.operations and request.usage.bytes > before.bytes
    with pytest.raises(ContractError, match="either"):
        symbolic.accepts(invalid(), budget=ResourceBudget(), evaluation=request)
    assert consumed == [99, END_INT]
    with pytest.raises(ResourceLimit):
        symbolic.accepts((99,), budget=ResourceBudget(max_bytes=0))


def test_boolean_surface_binds_the_codec_interpretation_instead_of_just_integer_values() -> None:
    domain = FiniteSymbols[str](("x", "y"))
    with ExistentialAcceptor.builder(input_domain=domain) as builder:
        start, final = builder.state(), builder.state()
        builder.set_initial(start)
        builder.set_final(final)
        builder.transition(source=start, target=final, input=builder.symbol("x"))
        source = builder.finish()
    assert source.accepts("x") and not source.accepts("y")
    # Swapping integer codes without a registered correspondence must not change the language silently.
    rebound = replace(source, input_domain=Symbols(domain.type, True))
    with pytest.raises(MissingImplementation, match="representation"):
        rebound.accepts("y")


@pytest.mark.parametrize("trusted", (False, True))
def test_compiler_prepares_external_boolean_models_with_host_algorithms(
    acceptor: ExistentialAcceptor[str], trusted: bool
) -> None:
    host = Compiler(checkers=Checkers())
    install_symbolic_algorithms(host.planner, host.checkers, trusted=trusted)
    runtime = host.runtime(symbolic_execution)
    with SymbolicBuilder(acceptor.context, runtime=runtime) as b:
        start, a, c = b.state(), b.state(), b.state()
        b.set_initial(start)
        b.set_final(a)
        b.set_final(c)
        b.transition(source=start, input=b.guard(0, 3), target=a)
        b.transition(source=start, input=b.guard(1, 4), target=c)
        source = b.finish()
    emitted: list[EncodedIR] = []

    class Backend:
        legalization = LegalizationContract(ENCODE.definition, ENCODE.inputs, ENCODE.output, ENCODE.semantic_mapping)

        def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
            return SupportReport(Support.REQUIRES_PROPERTIES, requires=(Deterministic,))

        def lower(self, source: MachineIR, evaluation: Evaluation) -> EncodedIR:
            return encode(source)

        def emit(self, target: EncodedIR, evaluation: Evaluation) -> EncodedIR:
            emitted.append(target)
            return target

    request = Evaluation()
    if not trusted:
        with pytest.raises((PreconditionError, MissingImplementation)):
            host.compile(source, target=Backend(), evaluation=request)
        assert not emitted
        return
    result = host.compile(source, target=Backend(), evaluation=request)
    assert emitted == [result]
    assert any(d.code == "selected-preparation" and "determinize" in d.message for d in request.diagnostics)
    for word in ((), (0,), (1,), (3,), (4,), (1, 2)):
        assert accepts(result, word, kernels=encoded_kernels()) == source.accepts(word)


def test_encoded_plan_retains_requirements_and_does_not_publish_before_they_pass(
    acceptor: ExistentialAcceptor[str],
) -> None:
    events: list[str] = []
    required = Property(DefinitionKey("tests.api", "required"), bool)
    checks = Checkers()
    contract = replace(
        from_machine.CONTRACT,
        semantic_mapping=replace(from_machine.CONTRACT.semantic_mapping, requires=frozenset({required.definition})),
    )
    prepared = from_machine.lower(acceptor.ir)

    def execute(evaluation: Evaluation) -> Snapshot[EncodedBody]:
        events.append("execute")
        return evaluation.snapshot(prepared)

    def obligation(evaluation: Evaluation) -> None:
        require(acceptor, required, checks, evaluation)

    with pytest.raises(ContractError, match="prerequisites"):
        EncodedIR.plan(acceptor.ir, contract, execute, schema=acceptor.ir.schema, layout=FINITE_TABLE)
    target = EncodedIR.plan(
        acceptor.ir,
        contract,
        execute,
        schema=acceptor.ir.schema,
        layout=FINITE_TABLE,
        preparations=(prepared.reference,),
        obligations=(Obligation(required.definition, obligation),),
    )
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(target)
    assert not target.reference.cached and not prepared.reference.cached and events == []
    checks.register(
        Checker(required.definition, required, STAGE, lambda _s, _e: Assessment(Verdict.PROVEN)), trusted=True
    )
    request = Evaluation()
    request.snapshot(target)
    assert accepts(target, (0,), evaluation=request) and events == ["execute"]


@pytest.mark.parametrize("wrong", ("layout", "schema", "context"))
def test_encoded_plan_validates_the_actual_publication(acceptor: ExistentialAcceptor[str], wrong: str) -> None:
    prepared = from_machine.lower(acceptor.ir)
    if wrong == "context":
        with ExistentialAcceptor.builder(input_domain=FiniteSymbols(("other",))) as builder:
            state = builder.state()
            builder.set_initial(state)
            foreign = builder.finish()
        prepared = from_machine.lower(foreign.ir)
    target = EncodedIR.plan(
        acceptor.ir,
        from_machine.CONTRACT,
        lambda evaluation: evaluation.snapshot(prepared),
        schema=replace(acceptor.ir.schema, terminal=DefinitionKey("tests.api", "wrong"))
        if wrong == "schema"
        else acceptor.ir.schema,
        layout=DefinitionKey("tests.api", "wrong") if wrong == "layout" else FINITE_TABLE,
    )
    with pytest.raises(ContractError):
        Evaluation().snapshot(target)
    assert not target.reference.cached
