"""Host installation of standard parts into the same registries used by extensions."""

from functools import partial

from naughtynodes.algebra.rational import Rational
from naughtynodes.algebra.symbol_spaces import intrinsic_encoding
from naughtynodes.algebraic import analysis as algebraic_analysis
from naughtynodes.algebraic.repr import STAGE as ALGEBRAIC_STAGE
from naughtynodes.encoded import analysis as encoded_analysis
from naughtynodes.encoded import captures, lexer, word_pipeline
from naughtynodes.encoded import operations as encoded_operations
from naughtynodes.encoded import ranked as ranked_layout
from naughtynodes.encoded.lowering import (
    config_evidence,
    from_lexical,
    from_machine,
    from_ranked,
    from_register_output,
    from_registers,
    from_weighted_output,
    from_words,
    output_evidence,
)
from naughtynodes.encoded.lowering import from_capture as capture_artifact
from naughtynodes.encoded.repr import STAGE as ENCODED_STAGE
from naughtynodes.encoded.repr import EncodedIR
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.semantics import SemanticMapping, observation_of
from naughtynodes.machine import alternating, buchi, config_opt, rational, registers, stack, unfold, words
from naughtynodes.machine import analysis as machine_analysis
from naughtynodes.machine import operations as machine_operations
from naughtynodes.machine.config_analysis import ConfigTrust, install_bounds_verifier
from naughtynodes.machine.config_analysis import install as install_config_analysis
from naughtynodes.machine.lowering import from_algebraic, from_capture
from naughtynodes.machine.lowering.from_algebraic.rules import LanguageLowerings
from naughtynodes.machine.opt import (
    DETERMINIZE,
    MATERIALIZE_TABLE,
    TRIM,
    TRIM_USEFUL,
    determinization_kernels,
    determinize,
    finite_table,
    trim,
    trim_useful,
)
from naughtynodes.machine.repr import FINITE_ACCEPTOR, FINITE_TABLE, MachineIR
from naughtynodes.machine.repr import STAGE as MACHINE_STAGE
from naughtynodes.machine.weighted_output import (
    WEIGHTED_CONFIGS,
    WEIGHTED_ENUMERATION,
    install_output_checkers,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Accessible,
    Assessment,
    Checker,
    Checkers,
    Coaccessible,
    Deterministic,
    EpsilonFree,
    FiniteAlphabet,
    FiniteConfigurations,
    Functional,
    Scope,
    Sequential,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.acceptance import BOOLEAN_RESULT, LANGUAGE, acceptor_schema
from naughtynodes.semantics.alternation import alternating_schema
from naughtynodes.semantics.captures import CAPTURE_MATCH, CAPTURE_RESULT, CaptureMatch
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Tokenization
from naughtynodes.semantics.omega import INDEX_LASSO_INPUT, OMEGA_LANGUAGE, UltimatelyPeriodic
from naughtynodes.semantics.rational import RATIONAL_RESULT
from naughtynodes.semantics.rewrite import RANKED_REWRITE
from naughtynodes.semantics.weights import WEIGHTED_RELATION, WEIGHTED_RESULT, WEIGHTED_WORDS, WeightedOutputs
from naughtynodes.semantics.words import INDEX_WORD_INPUT, INDEX_WORD_RESULT, TOTAL_WORD_RESULT, WORD_FUNCTION


def _finite_alphabet(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment:
    observation = observation_of(snapshot.body)
    evaluation.consume(operations=1)
    if observation is None:
        return Assessment(Verdict.UNKNOWN, "No semantic input domain is bound to this snapshot.")
    domain = observation.input
    if domain.context.domain_size(domain) is not None:
        return Assessment(Verdict.PROVEN)
    # Bounds belong to the complete nominal domain, never to a provider's supported subset.
    evaluation.consume(operations=1 + len(domain.definition.name), bytes=64 + len(domain.definition.name))
    encoding = intrinsic_encoding(domain)
    if encoding is None:
        return Assessment(Verdict.UNKNOWN, "The domain owner has not supplied a finiteness checker.")
    if encoding.finite:
        return Assessment(Verdict.PROVEN)
    return Assessment(Verdict.REFUTED, "The complete integer input domain is unbounded.", domain.definition)


def install_checkers(registry: Checkers, *, config_trust: ConfigTrust | None = None) -> None:
    """Idempotent standard host grants; external rules still require their own explicit trust."""
    install_config_analysis(registry, trust=config_trust)
    install_bounds_verifier(registry, trust=config_trust)
    algebraic_analysis.install_checkers(registry)
    machine_analysis.install_checkers(registry)
    registers.install_checkers(registry)
    stack.install_checkers(registry)
    alternating.install_checkers(registry)
    buchi.install_checkers(registry)
    rational.install_checkers(registry)
    words.install_checkers(registry)
    install_output_checkers(registry)
    encoded_analysis.install_checkers(registry)
    from_machine.install_derivations(registry)
    config_evidence.install(registry)
    output_evidence.install(registry)
    for stage in (ALGEBRAIC_STAGE, MACHINE_STAGE, ENCODED_STAGE):
        definition = DefinitionKey("naughtynodes.properties", "finite-alphabet").derive(stage.definition)
        if not registry.contains(definition):
            registry.register(Checker(definition, FiniteAlphabet, stage, _finite_alphabet, priority=-10), trusted=True)
    for stage in (MACHINE_STAGE, ENCODED_STAGE):
        definition = DefinitionKey("naughtynodes.properties", "finite-reachable").derive(stage.definition)
        if not registry.contains(definition):
            registry.register_implication(
                definition, FiniteConfigurations, FiniteConfigurations.within(Scope.REACHABLE), stage, trusted=True
            )
        definition = DefinitionKey("naughtynodes.properties", "sequential-functional").derive(stage.definition)
        if not registry.contains(definition):
            registry.register_implication(definition, Sequential, Functional, stage, trusted=True)


def install_routes(
    planner: Planner,
    checkers: Checkers,
    *,
    language_rules: LanguageLowerings | None = None,
    meaning: DefinitionKey | None = None,
) -> None:
    """Adapters and preparation transforms shared by compilation and semantic queries."""

    def relevant(mapping: SemanticMapping | None) -> bool:
        return meaning is None or (mapping is not None and meaning in mapping.sources)

    if relevant(from_capture.CONTRACT.semantic_mapping):
        planner.register(from_capture.CONTRACT, from_capture.lower)
        planner.register(
            capture_artifact.CONTRACT,
            partial(capture_artifact.lower, checkers=checkers),
        )
    if relevant(from_ranked.CONTRACT.semantic_mapping):
        planner.register(from_ranked.CONTRACT, from_ranked.lower)
    if relevant(from_lexical.CONTRACT.semantic_mapping):
        planner.register(from_lexical.CONTRACT, from_lexical.lower)
    if relevant(from_algebraic.CONTRACT.semantic_mapping):
        planner.register(
            from_algebraic.CONTRACT,
            partial(from_algebraic.lower, rules=language_rules),
            supports=from_algebraic.supports,
        )
    if relevant(from_machine.CONTRACT.semantic_mapping):
        planner.register(
            from_machine.CONTRACT,
            partial(from_machine.lower, checkers=checkers),
            supports=from_machine.supports,
            preserves=from_machine.PRESERVED,
        )
    if relevant(from_registers.CONTRACT.semantic_mapping):
        planner.register(from_registers.CONTRACT, from_registers.lower, supports=from_registers.supports)
    if relevant(from_register_output.CONTRACT.semantic_mapping):
        planner.register(
            from_register_output.CONTRACT,
            from_register_output.lower,
            supports=from_register_output.supports,
        )
    if relevant(from_words.CONTRACT.semantic_mapping):
        planner.register(
            from_words.CONTRACT,
            partial(from_words.lower, planner=planner, checkers=checkers),
            supports=from_words.supports,
        )
    if relevant(from_weighted_output.CONTRACT.semantic_mapping):
        planner.register(
            from_weighted_output.CONTRACT,
            partial(from_weighted_output.lower, planner=planner),
            supports=from_weighted_output.supports,
        )
    if relevant(from_weighted_output.VIEW_CONTRACT.semantic_mapping):
        planner.register(
            from_weighted_output.VIEW_CONTRACT,
            partial(from_weighted_output.lower_view, checkers=checkers),
            supports=from_weighted_output.supports,
            priority=-1,
        )
    if relevant(config_opt.NORMALIZE_EVALUATION.semantic_mapping):
        config_opt.install_preparations(planner, checkers)
    if relevant(unfold.CONTRACT.semantic_mapping):
        unfold.install_acceptance(planner, checkers)
    if relevant(MATERIALIZE_TABLE.semantic_mapping):
        planner.register_preparation(
            MATERIALIZE_TABLE,
            partial(finite_table, checkers=checkers),
            provides=(FINITE_TABLE, FINITE_ACCEPTOR),
            priority=1,
            supports=lambda source: (
                source.schema == acceptor_schema(source.schema.input)
                and source.context.domain_size(source.schema.input) is not None
            ),
        )
        planner.register_preparation(
            TRIM,
            partial(trim, checkers=checkers),
            establishes=(Accessible,),
            provides=(FINITE_TABLE, FINITE_ACCEPTOR),
            supports=lambda source: (
                source.schema == acceptor_schema(source.schema.input)
                and source.context.domain_size(source.schema.input) is not None
            ),
        )
        planner.register_preparation(
            TRIM_USEFUL,
            partial(trim_useful, checkers=checkers),
            establishes=(Accessible, Coaccessible),
            provides=(FINITE_TABLE, FINITE_ACCEPTOR),
            priority=-2,
            supports=lambda source: (
                source.schema == acceptor_schema(source.schema.input)
                and source.context.domain_size(source.schema.input) is not None
            ),
        )
    if relevant(DETERMINIZE.semantic_mapping):

        def prepare_deterministic(source: MachineIR) -> MachineIR:
            # A selected repair executes its kernels without recursively planning the same repair.
            kernels = (
                planner.kernels.extend(determinization_kernels())
                if planner.kernels.contains(DETERMINIZE.definition, MACHINE_STAGE)
                else None
            )
            return determinize(source, checkers=checkers, kernels=kernels)

        planner.register_preparation(
            DETERMINIZE,
            prepare_deterministic,
            establishes=(Deterministic, EpsilonFree),
            priority=-1,
            supports=lambda source: source.observation == acceptor_schema(source.schema.input).observation,
        )
    if relevant(alternating.EXPAND.semantic_mapping):
        planner.register_preparation(
            alternating.EXPAND,
            partial(alternating.to_nfa, checkers=checkers),
            provides=(FINITE_TABLE, FINITE_ACCEPTOR),
            supports=lambda source: source.schema == alternating_schema(source.schema.input),
        )
    if relevant(unfold.OUTPUT_CONTRACT.semantic_mapping):
        words.install_preparations(planner, checkers)


def configure(
    *,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
    meaning: DefinitionKey | None = None,
    language_rules: LanguageLowerings | None = None,
    config_trust: ConfigTrust | None = None,
) -> tuple[Planner, Checkers]:
    """Build standard registries or share a host's explicit planner without installing routes into it."""
    checks = checkers if checkers is not None else default_checkers() if config_trust is None else Checkers()
    if planner is not None:
        if language_rules is not None:
            raise ContractError("Install lowering rules in the explicitly supplied planner's routes.")
        if config_trust is not None:
            install_config_analysis(checks, trust=config_trust)
        return planner, checks
    install_checkers(checks, config_trust=config_trust)
    planner = Planner()
    install_routes(
        planner,
        checks,
        language_rules=language_rules,
        meaning=meaning,
    )
    return planner, checks


def acceptance(
    *, planner: Planner | None = None, checkers: Checkers | None = None, config_trust: ConfigTrust | None = None
) -> Execution[tuple[int, ...], bool]:
    planner, checks = configure(planner=planner, checkers=checkers, meaning=LANGUAGE, config_trust=config_trust)
    result = Execution[tuple[int, ...], bool](
        LANGUAGE, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=BOOLEAN_RESULT.definition
    )
    machine_kernels = machine_operations.acceptance_kernels()
    for kernels in (stack.acceptance_kernels(), alternating.acceptance_kernels()):
        for kernel in kernels.implementations:
            machine_kernels.register(kernel)
    result.register(
        DefinitionKey("naughtynodes.execution", "machine-accepts"),
        MachineIR,
        machine_kernels,
        priority=20,
        supports=lambda source: (
            source.schema in (acceptor_schema(source.schema.input), alternating_schema(source.schema.input))
            or source.schema.config.definition == DefinitionKey("naughtynodes", "stack-config")
        ),
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "config-reference-accepts"),
        MachineIR,
        registers.acceptance_kernels(),
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "encoded-accepts"),
        EncodedIR,
        encoded_operations.acceptance_kernels(),
        priority=10,
    )
    return result


def omega_acceptance(
    *, planner: Planner | None = None, checkers: Checkers | None = None
) -> Execution[UltimatelyPeriodic[int], bool]:
    planner, checks = configure(planner=planner, checkers=checkers, meaning=OMEGA_LANGUAGE)
    result = Execution[UltimatelyPeriodic[int], bool](
        OMEGA_LANGUAGE,
        planner,
        checkers=checks,
        inputs=INDEX_LASSO_INPUT,
        result=BOOLEAN_RESULT.definition,
    )
    result.register(DefinitionKey("naughtynodes.execution", "buchi"), MachineIR, buchi.acceptance_kernels())
    return result


def rational_weight(
    *, planner: Planner | None = None, checkers: Checkers | None = None
) -> Execution[tuple[int, ...], Rational]:
    planner, checks = configure(planner=planner, checkers=checkers, meaning=WEIGHTED_RELATION)
    result = Execution[tuple[int, ...], Rational](
        WEIGHTED_RELATION,
        planner,
        checkers=checks,
        inputs=INDEX_WORD_INPUT,
        result=RATIONAL_RESULT.definition,
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "rational-weight"),
        MachineIR,
        rational.weight_kernels(checkers=checks),
    )
    return result


def transduction(
    *,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
    config_trust: ConfigTrust | None = None,
) -> Execution[tuple[int, ...], tuple[int, ...] | None]:
    planner, checks = configure(
        planner=planner,
        checkers=checkers,
        meaning=WORD_FUNCTION,
        config_trust=config_trust,
    )
    result = Execution[tuple[int, ...], tuple[int, ...] | None](
        WORD_FUNCTION, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=INDEX_WORD_RESULT.definition
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "machine-transduce"),
        MachineIR,
        machine_operations.transduction_kernels(),
        priority=20,
        estimate=words.batch_cost,
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "encoded-transduce"),
        EncodedIR,
        encoded_operations.transduction_kernels(planner.providers.extend(ENCODED_STAGE, word_pipeline.WORD_STEPS)),
        priority=10,
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "word-steps"),
        MachineIR,
        words.kernels(planner.providers.extend(MACHINE_STAGE, words.WORD_STEPS)),
        priority=-10,
        estimate=words.step_cost,
    )
    return result


def weighted_transduction(
    *,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
) -> Execution[tuple[int, ...], WeightedOutputs]:
    planner, checks = configure(
        planner=planner,
        checkers=checkers,
        meaning=WEIGHTED_WORDS,
    )
    result = Execution[tuple[int, ...], WeightedOutputs](
        WEIGHTED_WORDS, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=WEIGHTED_RESULT.definition
    )
    from_weighted_output.install_execution(
        result,
        planner.providers.extend(MACHINE_STAGE, WEIGHTED_CONFIGS),
        enumeration=planner.providers.extend(MACHINE_STAGE, WEIGHTED_ENUMERATION),
    )
    return result


def tokenization(
    *, planner: Planner | None = None, checkers: Checkers | None = None
) -> Execution[tuple[int, ...], Tokenization]:
    install = planner is None
    planner, checks = configure(planner=planner, checkers=checkers, meaning=TOKENIZATION)
    # Rule construction consumes languages before changing the observation to tokens.
    if install:
        install_routes(planner, checks, meaning=LANGUAGE)
    result = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    result.register(DefinitionKey("naughtynodes.execution", "tokenize"), EncodedIR, lexer.kernels())
    return result


def capturing(
    *, planner: Planner | None = None, checkers: Checkers | None = None
) -> Execution[tuple[int, ...], CaptureMatch | None]:
    install = planner is None
    planner, checks = configure(planner=planner, checkers=checkers, meaning=WORD_FUNCTION)
    if install:
        install_routes(planner, checks, meaning=CAPTURE_MATCH)
    result = Execution[tuple[int, ...], CaptureMatch | None](
        CAPTURE_MATCH, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=CAPTURE_RESULT.definition
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "capture-trace"),
        MachineIR,
        machine_operations.transduction_kernels(),
        priority=10,
    )
    result.register(
        DefinitionKey("naughtynodes.execution", "encoded-capture-trace"),
        EncodedIR,
        encoded_operations.transduction_kernels(),
    )
    result.register(DefinitionKey("naughtynodes.execution", "capture-artifact"), EncodedIR, captures.kernels())
    return result


def rewriting(
    *, planner: Planner | None = None, checkers: Checkers | None = None
) -> Execution[tuple[int, ...], tuple[int, ...]]:
    planner, checks = configure(planner=planner, checkers=checkers, meaning=RANKED_REWRITE)
    result = Execution[tuple[int, ...], tuple[int, ...]](
        RANKED_REWRITE, planner, checkers=checks, inputs=INDEX_WORD_INPUT, result=TOTAL_WORD_RESULT.definition
    )
    result.register(DefinitionKey("naughtynodes.execution", "ranked-rewrite"), EncodedIR, ranked_layout.kernels())
    return result
