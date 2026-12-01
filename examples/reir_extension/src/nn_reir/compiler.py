"""An independently installed dialect, analysis, rewrite and pipeline bundle."""

from collections.abc import Callable
from dataclasses import dataclass, field

from naughtynodes.extensions import Export, Extension, Extensions, Installation, Registration
from naughtynodes.foundation import Context, Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import OptimizationContract, Ref
from naughtynodes.foundation.ir import Attribute, Attributes, Snapshot
from naughtynodes.foundation.rewriting import Patterns
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.pipeline import (
    InputCodec,
    InputCodecs,
    Invocation,
    PipelineRegistry,
    PipelineRunner,
    Recipe,
    StepOptions,
    TracePolicy,
)
from naughtynodes.properties import Checkers, Passes, Transformation

from .analysis import PROPERTIES, analyze
from .derivative import lower_boolean
from .equations import input_codec as equation_codec
from .factoring import factor
from .factoring import patterns as factoring_patterns
from .ir import IR, KINDS, STAGE, Body, codec, key
from .normalize import canonicalize, patterns

BUNDLE = key("extension")
INPUT = key("input")
NORMALIZE = OptimizationContract(
    key("canonicalize"), (STAGE,), STAGE, semantic_mapping=SemanticMapping.preserve(*(key(name) for name in KINDS))
)
BOOLEAN = OptimizationContract(
    key("lower-boolean"), (STAGE,), STAGE, semantic_mapping=SemanticMapping.preserve(*(key(name) for name in KINDS))
)
FACTOR = OptimizationContract(
    key("factor"), (STAGE,), STAGE, semantic_mapping=SemanticMapping.preserve(*(key(name) for name in KINDS))
)
MANIFEST: Attributes = (("extension", "nn-reir/0.1.0"), ("semantics", "byte-marked-ordered-v1"))


@dataclass
class Host:
    context: Context = field(default_factory=Context)
    patterns: Patterns = field(default_factory=Patterns)
    factoring: Patterns = field(default_factory=Patterns)
    checkers: Checkers = field(default_factory=Checkers)
    pipelines: PipelineRegistry = field(default_factory=PipelineRegistry)
    codecs: InputCodecs = field(default_factory=InputCodecs)

    def runner(self, policy: TracePolicy = TracePolicy()) -> PipelineRunner:
        def metrics(snapshot: Snapshot[object], evaluation: Evaluation) -> Attributes:
            if not isinstance(snapshot.body, Body):
                raise ContractError("REIR metrics require an expression snapshot.")
            ir = IR.from_region(snapshot.body.region, snapshot.body.root, evaluation)
            facts = analyze(ir, evaluation)
            return (
                ("allocated_operations", len(snapshot.body.region.operations)),
                ("occurrences", facts.occurrences),
                ("literal_bytes", facts.literal_bytes),
            )

        return PipelineRunner(self.pipelines, self.checkers, trace_policy=policy, measure=metrics)


def _option(options: StepOptions, name: str, default: int) -> int:
    values = dict(options.values)
    value = values.pop(name, default)
    if values or type(value) is not int or value < 0:
        raise ContractError(f"This pass accepts only a nonnegative {name}.")
    return value


def _install_pipeline(host: Host, _evaluation: Evaluation) -> None:
    def planned(source: IR, contract: OptimizationContract, apply: Callable[[IR, Evaluation], IR]) -> IR:
        def run(snapshot: Snapshot[Body], evaluation: Evaluation) -> Snapshot[Body]:
            source_ir = IR(Ref.ready(host.context, STAGE, snapshot, lambda _s: None))
            return evaluation.snapshot(apply(source_ir, evaluation))

        passes = Passes[Body]()
        passes.register(Transformation(contract, run))
        return IR(passes.plan(source, contract.definition, lambda _s: None, checkers=host.checkers))

    def normalize(source: IR, options: StepOptions, _evaluation: Evaluation) -> IR:
        limit = _option(options, "max_rewrites", 10_000)
        return planned(
            source, NORMALIZE, lambda ir, e: canonicalize(ir, e, max_rewrites=limit, registered=host.patterns)
        )

    def boolean(source: IR, options: StepOptions, _evaluation: Evaluation) -> IR:
        limit = _option(options, "max_states", 1000)
        return planned(source, BOOLEAN, lambda ir, e: lower_boolean(ir, e, max_states=limit))

    def factoring(source: IR, options: StepOptions, _evaluation: Evaluation) -> IR:
        limit = _option(options, "max_rewrites", 10_000)
        return planned(source, FACTOR, lambda ir, e: factor(ir, e, max_rewrites=limit, registered=host.factoring))

    host.pipelines.register(NORMALIZE, normalize)
    host.pipelines.register(BOOLEAN, boolean)
    host.pipelines.register(FACTOR, factoring)


def _install_codec(host: Host, _evaluation: Evaluation) -> None:
    assembly = codec(host.context)

    def encode(ir: IR, evaluation: Evaluation) -> Attribute:
        body = evaluation.snapshot(ir).body
        return assembly.encode(body.region, (body.root,), evaluation)

    def decode(payload: Attribute, evaluation: Evaluation) -> IR:
        region, roots = assembly.decode(payload, evaluation)
        if len(roots) != 1:
            raise ContractError("REIR input needs one expression root.")
        return IR.from_region(region, roots[0], evaluation)

    host.codecs.register(InputCodec(INPUT, IR, encode, decode))
    host.codecs.register(equation_codec(host.context))


def install(evaluation: Evaluation | None = None) -> Installation[Host]:
    evaluation = Evaluation.request(evaluation=evaluation)
    registry = Extensions[Host]()

    def install_patterns(host: Host, _e: Evaluation) -> None:
        host.patterns = patterns(host.context)
        host.factoring = factoring_patterns(host.context)

    registry.register(
        Extension[Host].from_registrations(
            BUNDLE,
            (),
            (
                Registration[Host](
                    Export("patterns", key("normalization")),
                    install_patterns,
                    lambda h, _e: h.patterns.definitions == patterns(h.context).definitions,
                ),
                Registration[Host](
                    Export("patterns", key("factoring")),
                    lambda _h, _e: None,
                    lambda h, _e: h.factoring.definitions == factoring_patterns(h.context).definitions,
                ),
                Registration[Host](
                    Export("analysis", PROPERTIES.definition),
                    lambda h, _e: h.checkers.register_analysis(PROPERTIES),
                    lambda h, _e: h.checkers.registered_analysis(PROPERTIES) is PROPERTIES,
                ),
                Registration[Host](
                    Export("pipeline", NORMALIZE.definition),
                    _install_pipeline,
                    lambda h, _e: (
                        h.pipelines.contains(NORMALIZE.definition) and h.pipelines.contains(BOOLEAN.definition)
                    ),
                ),
                Registration[Host](
                    Export("pipeline", BOOLEAN.definition),
                    lambda _h, _e: None,
                    lambda h, _e: h.pipelines.contains(BOOLEAN.definition),
                ),
                Registration[Host](
                    Export("pipeline", FACTOR.definition),
                    lambda _h, _e: None,
                    lambda h, _e: h.pipelines.contains(FACTOR.definition),
                ),
                Registration[Host](
                    Export("codec", INPUT), _install_codec, lambda h, _e: h.codecs.require(INPUT).source_type is IR
                ),
                Registration[Host](
                    Export("codec", key("equation-input-codec")),
                    lambda _h, _e: None,
                    lambda h, _e: (
                        h.codecs.require(key("equation-input-codec")).definition == key("equation-input-codec")
                    ),
                ),
            ),
        )
    )
    return registry.build((BUNDLE,), Host, evaluation)


def recipe(*, boolean: bool = False, factoring: bool = False, max_states: int = 1000) -> Recipe:
    steps = (Invocation(NORMALIZE.definition),)
    if boolean:
        steps += (
            Invocation(BOOLEAN.definition, StepOptions((("max_states", max_states),))),
            Invocation(NORMALIZE.definition),
        )
    if factoring:
        steps += (Invocation(FACTOR.definition), Invocation(NORMALIZE.definition))
    return Recipe(steps)
