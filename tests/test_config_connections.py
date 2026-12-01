"""Config publication, host policy, word expansion and facade runtime must agree."""

from dataclasses import dataclass, field, replace
from itertools import product as words
from typing import Literal

import pytest
from nn_demo.config import double_rule
from tests.test_config_extension import machine
from tests.test_register_transducer import delayed

from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.automata import Equivalent, compose, determinize, equivalent, minimize, product
from naughtynodes.encoded.lowering.from_machine import lower as lower_finite
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.operations import transduce
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget, Value
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError, ResourceLimit
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.machine.config import ADD, AbstractValue, ConfigField, ConfigRule, Interval, expression_schemas
from naughtynodes.machine.config_analysis import (
    BOUNDS_VERIFIER,
    FINITE_REACHABLE,
    ConfigBounds,
    ConfigExplorer,
    ConfigTrust,
    install,
    install_bounds_verifier,
)
from naughtynodes.machine.operations import acceptance_kernels, transduction_kernels
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import SUBSEQUENTIAL, MachineIR, TransducerRelation
from naughtynodes.machine.unfold import unfold_output
from naughtynodes.models import DFA, ExistentialAcceptor, RegisterMachine, RegisterTransducer
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Certificate,
    Checkers,
    Deterministic,
    EpsilonFree,
    FiniteConfigurations,
    FiniteControl,
    Proven,
    Refuted,
    Unknown,
    check,
)
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, WORD_FUNCTION
from naughtynodes.standard import acceptance, install_checkers, install_routes, transduction
from naughtynodes.transition import Selection


def test_publication_rejects_a_boolean_symbol_as_a_logical_guard() -> None:
    domain = FiniteSymbols[bool]((True, False))
    with RegisterMachine.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        symbol = b.symbol_value(False)  # Runtime encoding is 1, not the Boolean False.
        b.transition(source=q, target=q, guard=b.boolean(True), updates={"n": b.field("n")})
        source = b.finish(accept=b.boolean(True))
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, RegisterRelation)
    with pytest.raises(ContractError, match="types"):
        replace(relation.program, rules=(replace(relation.program.rules[0], guard=symbol),))
    assert source.accepts((False,)) == source.reference_accepts((False,)) is True


def test_facades_preserve_runtime_through_composition_and_optimization(acceptor: ExistentialAcceptor[str]) -> None:
    runtime = acceptance(checkers=Checkers())
    key = DefinitionKey("tests", "host-acceptance")
    runtime.register(key, MachineIR, acceptance_kernels(), priority=100)
    original = replace(acceptor, runtime=runtime)
    deterministic = determinize(original)
    proof = runtime.checkers.evaluate(deterministic, Deterministic, Evaluation())
    assert isinstance(proof, Proven)
    finite = runtime.checkers.evaluate(deterministic, FiniteConfigurations, Evaluation())
    assert isinstance(finite, Proven)
    epsilon = runtime.checkers.evaluate(deterministic, EpsilonFree, Evaluation())
    assert isinstance(epsilon, Proven)
    dfa = DFA[str].view(deterministic, proofs=(proof.evidence, finite.evidence, epsilon.evidence))
    for result in (product(original, acceptor), product(dfa, original), determinize(dfa), minimize(dfa)):
        assert result.runtime is runtime
        request = Evaluation()
        assert result.accepts(("0", "1"), evaluation=request)
        assert any(d.code == "selected-execution" and d.message == str(key) for d in request.diagnostics)
    with pytest.raises(ContractError, match="shared execution"):
        product(original, replace(acceptor, runtime=acceptance()))

    domain = FiniteSymbols[str](("a", "b"))
    finite = delayed(domain, "a").to_transducer()
    word_runtime = transduction(checkers=Checkers())
    word_key = DefinitionKey("tests", "host-transduction")
    from naughtynodes.machine.words import batch_cost

    word_runtime.register(word_key, MachineIR, transduction_kernels(), priority=100, estimate=batch_cost)
    customized = replace(finite, runtime=word_runtime)
    for result in (compose(customized, finite), compose(finite, customized)):
        assert result.runtime is word_runtime
        request = Evaluation()
        assert result.transduce(("b", "a"), evaluation=request) == ("b", "a")
        assert any(d.code == "selected-execution" and d.message == str(word_key) for d in request.diagnostics)
    with pytest.raises(ContractError, match="shared execution"):
        compose(customized, replace(finite, runtime=transduction()))


def test_config_trust_is_explicit_frozen_and_shared_by_inference_and_certificate_validation() -> None:
    domain = FiniteSymbols[str](("a",))
    rule = double_rule(domain.context)
    source = machine(domain, rule)
    policy = ConfigTrust(abstract=(rule,))
    checks = Checkers()
    install_checkers(checks)
    for register in (install, install_bounds_verifier):
        with pytest.raises(ContractError, match="Conflicting config trust"):
            register(checks, trust=policy)
    assert isinstance(checks.evaluate(source, FINITE_REACHABLE, Evaluation()), Unknown)
    runtime = acceptance(config_trust=policy)
    configured = install(runtime.checkers, trust=policy)
    install_checkers(runtime.checkers)
    assert install(runtime.checkers) is configured
    install_bounds_verifier(runtime.checkers, trust=policy)
    with pytest.raises(ContractError, match="Conflicting config trust"):
        install_bounds_verifier(runtime.checkers, trust=ConfigTrust())
    assert isinstance(runtime.checkers.evaluate(source, FINITE_REACHABLE, Evaluation()), Proven)


@pytest.mark.parametrize("mode", ("abstract", "normalize"))
def test_config_trust_binds_rule_identity_even_when_callbacks_compare_equal(
    mode: Literal["abstract", "normalize"],
) -> None:
    domain = FiniteSymbols[str](("a",))
    base = double_rule(domain.context)
    addition = expression_schemas(domain.context)[ADD]
    unauthorized_calls: list[bool] = []

    @dataclass(frozen=True)
    class Abstract:
        collapse: bool = field(compare=False)

        def __call__(self, args: tuple[AbstractValue, ...], _attrs: Attributes, request: Evaluation) -> AbstractValue:
            request.consume(operations=1)
            value = args[0]
            assert isinstance(value, Interval)
            if self.collapse:
                unauthorized_calls.append(True)
                return Interval(1, 1)
            return Interval(
                None if value.low is None else 2 * value.low, None if value.high is None else 2 * value.high
            )

    @dataclass(frozen=True)
    class Normalize:
        collapse: bool = field(compare=False)

        def __call__(
            self, rw: RegionRewriter, args: tuple[Value[object], ...], _attrs: Attributes, request: Evaluation
        ) -> Value[object]:
            request.consume(operations=1)
            if self.collapse:
                unauthorized_calls.append(True)
                return args[0]
            return rw.op(addition, args[0], args[0])

    def rule(collapse: bool) -> ConfigRule:
        return replace(
            base,
            abstract=Abstract(collapse) if mode == "abstract" else None,
            normalize=Normalize(collapse) if mode == "normalize" else None,
        )

    trusted, ungranted = rule(False), rule(True)
    assert trusted is not ungranted and trusted == ungranted

    def policy(value: ConfigRule) -> ConfigTrust:
        return ConfigTrust(abstract=(value,)) if mode == "abstract" else ConfigTrust(normalize=(value,))

    def subject(value: ConfigRule) -> RegisterMachine[str]:
        with RegisterMachine.builder(input_domain=domain, fields=("x",), expressions=(value,)) as b:
            q = b.state()
            b.set_initial(q, values=(1,))
            b.set_final(q)
            b.transition(
                source=q, target=q, guard=b.boolean(True), updates={"x": b.expression(value.schema, b.field("x"))}
            )
            return b.finish(accept=b.boolean(True))

    checks = Checkers()
    install(checks, trust=policy(trusted))
    install_bounds_verifier(checks, trust=policy(trusted))  # A new policy with the exact same grant is idempotent.
    assert isinstance(checks.evaluate(subject(trusted), FINITE_REACHABLE, Evaluation()), Unknown)
    source = subject(ungranted)
    snapshot = Evaluation().snapshot(source)
    assert isinstance(checks.evaluate(source, FINITE_REACHABLE, Evaluation()), Unknown)
    candidate = Certificate(
        snapshot.identity, FINITE_REACHABLE, source.ir.observation, ConfigBounds(((Interval(1, 1),),))
    )
    assert isinstance(checks.verify_certificate(BOUNDS_VERIFIER, snapshot, candidate, Evaluation()), Unknown)
    assert checks.known(snapshot, FINITE_REACHABLE) is None and unauthorized_calls == []
    for register in (install, install_bounds_verifier):
        with pytest.raises(ContractError, match="Conflicting config trust"):
            register(checks, trust=policy(ungranted))

    relation = snapshot.body.relation
    assert isinstance(relation, RegisterRelation)
    explorer = ConfigExplorer(relation.program, relation.selection)
    config = relation.program.initial
    for value in (2, 4, 8, 16):
        _, successors = explorer.successors(config, 0, Evaluation())
        config = successors[0][1]
        assert config.values == (value,)


def bounded_output(domain: FiniteSymbols[str], limit: int | None = 2) -> RegisterTransducer[str, str]:
    with RegisterTransducer.builder(input_domain=domain, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q, output=b.emit(b.symbol_value("b")))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True) if limit is None else b.less(b.field("n"), b.integer(limit)),
            updates={"n": b.add(b.field("n"), b.integer(1))},
            output=b.emit(b.input_value(at_end="a")),
        )
        return b.finish(accept=b.equal(b.field("n"), b.integer(2)))


def test_value_layout_evidence_preserves_scope_observation_and_lifetime() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    sources = (delayed(domain, "a"), bounded_output(domain), delayed(IntegerSymbols(), 0))
    for source in sources:
        target = lower(source.ir)
        for property_ in (FiniteControl, FiniteConfigurations, FINITE_REACHABLE):
            fresh = Checkers(cache_size=0)
            install_checkers(fresh)
            before = fresh.evaluate(source, property_, Evaluation())
            after = fresh.evaluate(target, property_, Evaluation())
            assert type(before) is type(after)
            if isinstance(after, Proven):
                assert after.evidence.observation is not None
                assert after.evidence.observation.meaning == WORD_FUNCTION
    source = bounded_output(domain)
    target = lower(source.ir)
    original = Evaluation().snapshot(source)
    for _ in range(260):
        Evaluation().snapshot(lower(bounded_output(domain).ir))
    fresh = Checkers(cache_size=0)
    install_checkers(fresh)
    proof = fresh.evaluate(target, FINITE_REACHABLE, Evaluation())
    assert isinstance(proof, Proven) and proof.evidence.premises == (original.identity,)
    assert isinstance(fresh.evaluate(target, FiniteConfigurations, Evaluation()), Refuted)


def test_output_expansion_preserves_words_rejection_and_terminal_flush_and_serves_planner() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    for source in (delayed(domain, "a"), bounded_output(domain)):
        finite = source.to_transducer()
        assert not finite.ir.reference.cached
        encoded = lower_finite(finite.ir)
        for length in range(4):
            for word in words(domain.symbols, repeat=length):
                expected = source.reference_transduce(word)
                assert finite.transduce(word) == source.transduce(word) == expected
                observed = transduce(encoded, tuple(domain.index(s) for s in word))
                assert observed == (None if expected is None else tuple(domain.index(s) for s in expected))
        assert isinstance(check(finite, FiniteConfigurations), Proven)
        assert isinstance(Evaluation().snapshot(finite).body.relation, TransducerRelation)
        assert isinstance(equivalent(compose(finite, delayed(domain, "a").to_transducer()), finite), Equivalent)

        checks, planner = Checkers(), Planner()
        install_checkers(checks)
        install_routes(planner, checks, meaning=WORD_FUNCTION)
        selected = planner.satisfy(source.ir, MachineIR, (), checks, Evaluation(), capabilities=(SUBSEQUENTIAL,))
        assert isinstance(Evaluation().snapshot(selected).body.relation, TransducerRelation)
        runtime = Execution[tuple[int, ...], tuple[int, ...] | None](
            WORD_FUNCTION, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
        )
        runtime.register(DefinitionKey("tests", "finite-only"), MachineIR, transduction_kernels())
        expected = (0, 1, 1) if source.fields == ("n",) else (0, 1)
        assert runtime.plan(source.ir).run((0, 1), Evaluation()) == expected


def test_output_expansion_rejects_missing_proofs_and_failed_transactions_stay_private() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    pending = bounded_output(domain, None).to_transducer().ir
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(pending)
    assert not pending.reference.cached
    for budget in (ResourceBudget(max_states=1), ResourceBudget(max_bytes=0)):
        pending = bounded_output(domain).to_transducer().ir
        request = Evaluation(budget)
        with pytest.raises(ResourceLimit):
            request.snapshot(pending)
        assert not pending.reference.cached
        if budget.max_bytes != 0:
            assert request.usage.operations > 0
    with pytest.raises(MissingImplementation, match="enumerated"):
        unfold_output(delayed(IntegerSymbols(minimum=0, maximum=1), 0).ir)

    for selection in (Selection.UNIQUE, Selection.PRIORITY):
        with RegisterTransducer.builder(input_domain=domain, fields=("n",), selection=selection) as b:
            q = b.state()
            b.set_initial(q, values=(0,))
            b.set_final(q)
            for symbol in ("a", "b"):
                b.transition(
                    source=q,
                    target=q,
                    guard=b.boolean(True),
                    updates={"n": b.field("n")},
                    output=b.emit(b.symbol_value(symbol)),
                )
            source = b.finish(accept=b.boolean(True))
        finite = source.to_transducer()
        if selection is Selection.UNIQUE:
            with pytest.raises(ContractError, match="overlap"):
                finite.transduce(("a",))
            assert not finite.ir.reference.cached
        else:
            assert finite.transduce(("b",)) == source.reference_transduce(("b",)) == ("a",)


def test_finite_output_config_updates_and_emissions_share_the_old_config() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    left, right = ConfigField("left", domain.type), ConfigField("right", domain.type)
    seen = ConfigField.boolean("seen", domain.context)
    with RegisterTransducer.builder(input_domain=domain, fields=(left, right, seen)) as b:
        q = b.state()
        b.set_initial(q, values=("a", "b", False))
        b.set_final(q, output=b.emit(b.field(left), b.field(right)))
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"left": b.field(right), "right": b.field(left), "seen": b.boolean(True)},
            output=b.emit(b.field(left), b.field(right)),
        )
        source = b.finish(accept=b.field(seen))
    finite = source.to_transducer()
    assert finite.transduce(()) is None
    assert finite.transduce(("a",)) == ("a", "b", "b", "a")
    for size in range(5):
        assert finite.transduce(("b",) * size) == source.reference_transduce(("b",) * size)
