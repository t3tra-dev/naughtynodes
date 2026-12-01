"""Word composition derives scoped facts from retained factors, including after cache eviction."""

from tests.test_register_transducer import delayed
from tests.test_word_configs import RepeatWords, finite_identity, repeat_provider, word_runtime

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.reindex_transducer import lower_steps
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.encoded.word_pipeline import WordPipeline
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.machine.config_analysis import FINITE_REACHABLE
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import FunctionalWordTransducer, RegisterTransducer
from naughtynodes.properties import Checkers, FiniteConfigurations, FiniteControl, Functional, Proven, Scope, Unknown
from naughtynodes.standard import install_checkers


def checks() -> Checkers:
    registry = Checkers(cache_size=0)
    install_checkers(registry)
    return registry


def test_finite_word_factors_and_relabelling_prove_properties_without_enumeration() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    native = finite_identity(domain)
    combined = delayed(domain, "a").compose(native)
    encoded = Compiler().lower(combined, to=EncodedIR)
    relabelled = lower_steps(native.ir)
    properties = (Functional, *(p.within(s) for p in (FiniteConfigurations, FiniteControl) for s in Scope))
    for target in (combined.ir, encoded, loads(dumps(encoded)), relabelled, loads(dumps(relabelled))):
        registry = checks()
        for property_ in properties:
            request = Evaluation(ResourceBudget(max_states=20))
            proof = registry.evaluate(target, property_, request)
            assert isinstance(proof, Proven), proof
            proof.evidence.verify(request.snapshot(target), property_)
            # No retained analysis cache is needed to repeat this derivation.
            assert isinstance(registry.evaluate(target, property_, Evaluation()), Proven)
        if isinstance(target, EncodedIR):
            payload = Evaluation().snapshot(target).body.data
            if isinstance(payload, WordPipeline):
                proof = registry.evaluate(target, Functional, Evaluation())
                assert isinstance(proof, Proven)
                assert proof.evidence.premises == tuple(f.identity for f in payload.factors)


def test_pipeline_retains_actual_factor_provenance_without_promoting_scope() -> None:
    domain = FiniteSymbols[str](("a",))
    with RegisterTransducer.builder(input_domain=domain, fields=("zero",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"zero": b.integer(0)},
            output=b.emit(b.input_value(at_end="a")),
        )
        registers = b.finish(accept=b.boolean(True))
    source = registers.compose(finite_identity(domain))
    encoded = Compiler().lower(source, to=EncodedIR)
    for target in (source.ir, encoded):
        registry = checks()
        assert isinstance(registry.evaluate(target, FINITE_REACHABLE, Evaluation()), Proven)
        assert isinstance(registry.evaluate(target, FiniteConfigurations, Evaluation()), Unknown)
    # Loading creates validated factors but does not invent Machine lowering origins.
    data = dumps(encoded)
    for loaded in (loads(data), loads(data, domains={0: domain.type})):
        registry = checks()
        assert isinstance(registry.evaluate(loaded, FiniteControl, Evaluation()), Proven)
        assert isinstance(registry.evaluate(loaded, Functional, Evaluation()), Proven)
        assert isinstance(registry.evaluate(loaded, FINITE_REACHABLE, Evaluation()), Unknown)


def test_schema_and_word_execution_capability_do_not_issue_factor_evidence() -> None:
    domain = IntegerSymbols()
    external = FunctionalWordTransducer(
        domain,
        domain,
        MachineIR.from_relation(RepeatWords(domain, 2)),
        runtime=word_runtime(Capability(DefinitionKey("tests.words", "external"), repeat_provider)),
    )
    source = automata.compose(external, delayed(domain, 0))
    assert source.transduce((3,)) == (3, 3)
    registry = checks()
    for property_ in (Functional, FiniteConfigurations, FiniteControl, FINITE_REACHABLE):
        assert isinstance(registry.evaluate(source, property_, Evaluation()), Unknown)
