"""Five compiler infrastructure prototypes installed without changing the core."""

from dataclasses import dataclass
from typing import cast

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.semiring import BOOLEAN, IDEMPOTENT_ADD
from naughtynodes.algebraic import AlgebraicIR, LanguageBuilder
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE, AlgebraicBody, Expression, validate_snapshot
from naughtynodes.compiler import Compiler
from naughtynodes.composition import CompositionPlan, Estimate, Factor, Strategy, plan_composition
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering import from_machine
from naughtynodes.extensions import Export, Extension, Extensions, Installation
from naughtynodes.foundation import Context, DefinitionKey, Evaluation
from naughtynodes.foundation.assembly import RegionCodec, tuple_data
from naughtynodes.foundation.cost import CostEstimate, Workload
from naughtynodes.foundation.dataflow import FlowProblem, FlowResult, Lattice, solve
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.ir import Attribute, Attributes, Snapshot, Value
from naughtynodes.foundation.rewriting import Patterns, RewritePattern, rewrite_region
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine import MachineIR
from naughtynodes.machine.lowering import from_algebraic
from naughtynodes.machine.opt import DETERMINIZE, determinize, finite_table
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.pipeline import (
    InputCodec,
    InputCodecs,
    Invocation,
    PipelineRegistry,
    PipelineRunner,
    Recipe,
    StepOptions,
)
from naughtynodes.properties import Analysis, Checkers, Passes, Transformation
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema

PATTERNS = DefinitionKey("nn-demo.compiler", "patterns")
PIPELINE = DefinitionKey("nn-demo.compiler", "pipeline")
FLOW = DefinitionKey("nn-demo.compiler", "symbol-flow")
TOOLS = DefinitionKey("nn-demo.compiler", "tools")
DUPLICATE = DefinitionKey("nn-demo.compiler", "duplicate-union")
REWRITE = OptimizationContract(
    DefinitionKey("nn-demo.compiler", "rewrite"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
)
INPUT = DefinitionKey("nn-demo.compiler", "language-input")


def symbol_flow(
    snapshot: Snapshot[object], _options: Attributes, evaluation: Evaluation
) -> FlowResult[int, frozenset[int]]:
    """Syntactic symbol occurrences, not a claim that those symbols occur in accepted words."""
    body = snapshot.body
    if not isinstance(body, AlgebraicBody):
        raise ContractError("Symbol flow requires an algebraic expression.")
    region = body.region
    region.observe(evaluation)
    ops = language_ops(body.schema.input)
    evaluation.consume(operations=len(region.value_types), bytes=48 * len(region.value_types))
    users: list[list[int]] = [[] for _ in region.value_types]
    seeds: list[tuple[int, frozenset[int]]] = []
    schemas = {schema.definition: schema for schema in region.schemas}
    for op in region.operations:
        evaluation.consume(operations=1 + len(op.operands), bytes=16 * len(op.operands))
        for operand in op.operands:
            users[operand].append(op.result)
        symbols = (
            frozenset({cast(int, op.attributes[0][1])}) if schemas[op.definition] == ops.symbol else frozenset[int]()
        )
        seeds.append((op.result, symbols))

    def join(left: frozenset[int], right: frozenset[int], request: Evaluation) -> frozenset[int]:
        request.consume(operations=len(left) + len(right), bytes=32 + 8 * (len(left) + len(right)))
        return left | right

    def leq(left: frozenset[int], right: frozenset[int], request: Evaluation) -> bool:
        request.consume(operations=len(left))
        return left <= right

    lattice = Lattice[frozenset[int]](frozenset(), join, leq)
    return solve(
        FlowProblem(
            tuple(range(len(region.value_types))),
            lambda node, _e: users[node],
            lambda _node, value, _e: value,
            tuple(seeds),
            lattice,
        ),
        evaluation,
    ).require_convergence()


SYMBOL_FLOW = Analysis(FLOW, STAGE, symbol_flow)


@dataclass
class Host:
    alphabet: FiniteSymbols[str]
    compiler: Compiler
    patterns: Patterns
    pipelines: PipelineRegistry
    codecs: InputCodecs
    input_codec: InputCodec[AlgebraicIR] | None = None

    @property
    def runner(self) -> PipelineRunner:
        return PipelineRunner(self.pipelines, self.compiler.checkers)


def _patterns(host: Host, _evaluation: Evaluation) -> None:
    BOOLEAN.require(IDEMPOTENT_ADD)
    ops = language_ops(host.alphabet.type)
    host.patterns.register(
        RewritePattern(
            DUPLICATE,
            ops.union,
            lambda match, _e: match.operands[0] == match.operands[1],
            lambda _rw, match, _e: match.operands[0],
        )
    )


def _verify_patterns(host: Host, _evaluation: Evaluation) -> None:
    if DUPLICATE not in host.patterns.definitions:
        raise ContractError("Missing registered duplicate-union pattern.")


def _pipeline(host: Host, _evaluation: Evaluation) -> None:
    patterns = host.patterns.freeze()

    def rewrite(source: AlgebraicIR, options: StepOptions, _request: Evaluation) -> AlgebraicIR:
        values = dict(options.values)
        limit = values.pop("max_rewrites", 1000)
        if values or type(limit) is not int or limit < 0:
            raise ContractError("Rewrite options accept only a nonnegative max_rewrites.")

        def run(snapshot: Snapshot[AlgebraicBody], evaluation: Evaluation) -> Snapshot[AlgebraicBody]:
            body = snapshot.body
            result = rewrite_region(body.region, (body.root,), patterns, evaluation, max_rewrites=limit)
            result.require_convergence()
            output = AlgebraicIR.from_region(result.region, cast(Value[Expression], result.roots[0]), body.schema)
            return evaluation.snapshot(output)

        passes = Passes[AlgebraicBody]()
        passes.register(Transformation(REWRITE, run))
        reference = passes.plan(
            source,
            REWRITE.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=host.compiler.checkers,
        )
        return AlgebraicIR(reference, source.schema)

    def lower(source: AlgebraicIR, options: StepOptions, _evaluation: Evaluation) -> MachineIR:
        if options.values:
            raise ContractError("Language lowering accepts no options.")
        return from_algebraic.lower(source)

    def deterministic(source: MachineIR, options: StepOptions, _evaluation: Evaluation) -> MachineIR:
        if options.values:
            raise ContractError("Determinization accepts no options.")
        return determinize(source, checkers=host.compiler.checkers, planner=host.compiler.planner)

    def encode(source: MachineIR, options: StepOptions, _evaluation: Evaluation) -> EncodedIR:
        if options.values:
            raise ContractError("CSR lowering accepts no options.")
        return from_machine.lower(source, checkers=host.compiler.checkers)

    host.pipelines.register(REWRITE, rewrite)
    host.pipelines.register(from_algebraic.CONTRACT, lower)
    host.pipelines.register(DETERMINIZE, deterministic)
    host.pipelines.register(from_machine.CONTRACT, encode)
    ops = language_ops(host.alphabet.type)
    assembly = RegionCodec(
        host.alphabet.context,
        STAGE,
        types=((DefinitionKey("nn-demo.compiler", "language"), ops.empty.result),),
        operations=ops.schemas,
    )

    def save(source: AlgebraicIR, evaluation: Evaluation) -> Attribute:
        body = evaluation.snapshot(source).body
        if body.schema != acceptor_schema(host.alphabet.type):
            raise ContractError("The input codec requires the host's Boolean language domain.")
        return host.alphabet.symbols, assembly.encode(body.region, (body.root,), evaluation)

    def load(payload: Attribute, evaluation: Evaluation) -> AlgebraicIR:
        symbols, region = tuple_data(payload, 2)
        if symbols != host.alphabet.symbols:
            raise ContractError("Reproducer symbol definitions differ from the host's domain.")
        restored, roots = assembly.decode(region, evaluation)
        if len(roots) != 1:
            raise ContractError("A language input requires exactly one root.")
        return AlgebraicIR.from_region(restored, cast(Value[Expression], roots[0]), acceptor_schema(host.alphabet.type))

    host.input_codec = InputCodec(INPUT, AlgebraicIR, save, load)
    host.codecs.register(host.input_codec)


def _verify_pipeline(host: Host, _evaluation: Evaluation) -> None:
    for step in recipe().steps:
        if not host.pipelines.contains(step.definition):
            raise ContractError("A pipeline contribution was not installed.")
    host.codecs.require(INPUT)


def _flow(host: Host, _evaluation: Evaluation) -> None:
    host.compiler.checkers.register_analysis(SYMBOL_FLOW)


def _verify_flow(host: Host, _evaluation: Evaluation) -> None:
    if host.compiler.checkers.registered_analysis(SYMBOL_FLOW) is not SYMBOL_FLOW:
        raise ContractError("The declared dataflow analysis was not installed.")


def install() -> Installation[Host]:
    bundles = Extensions[Host]()
    bundles.register(Extension(PATTERNS, (), (Export("pattern", DUPLICATE),), _patterns, _verify_patterns))
    bundles.register(
        Extension(
            PIPELINE,
            (PATTERNS,),
            tuple(Export("pipeline", step.definition) for step in recipe().steps) + (Export("codec", INPUT),),
            _pipeline,
            _verify_pipeline,
        )
    )
    bundles.register(Extension(FLOW, (), (Export("analysis", FLOW),), _flow, _verify_flow))
    bundles.register(Extension(TOOLS, (PIPELINE, FLOW), (), lambda _h, _e: None, lambda _h, _e: None))
    return bundles.build(
        (TOOLS,),
        lambda: Host(
            FiniteSymbols(("0", "1"), context=Context()),
            Compiler(checkers=Checkers()),
            Patterns(),
            PipelineRegistry(),
            InputCodecs(),
        ),
        Evaluation(),
    )


def recipe() -> Recipe:
    return Recipe(
        tuple(
            Invocation(contract.definition)
            for contract in (
                REWRITE,
                from_algebraic.CONTRACT,
                DETERMINIZE,
                from_machine.CONTRACT,
            )
        )
    )


def example_input(host: Host) -> AlgebraicIR:
    with LanguageBuilder(input_domain=host.alphabet) as builder:
        symbol = builder.symbol("0")
        return builder.finish(builder.star(builder.union(symbol, symbol)))


def costed_product(
    host: Host,
    factors: tuple[ExistentialAcceptor[str], ...],
    *,
    queries: int = 1,
) -> CompositionPlan[ExistentialAcceptor[str], int]:
    """Illustrative costs: real product/materialization, deliberately simple estimates."""

    def lazy(
        left: ExistentialAcceptor[str], right: ExistentialAcceptor[str], _e: Evaluation
    ) -> ExistentialAcceptor[str]:
        return automata.product(left, right)

    def eager(
        left: ExistentialAcceptor[str], right: ExistentialAcceptor[str], e: Evaluation
    ) -> ExistentialAcceptor[str]:
        source = automata.product(left, right)
        result = ExistentialAcceptor(
            host.alphabet,
            finite_table(source.ir, checkers=host.compiler.checkers),
            runtime=source.runtime,
        )
        e.snapshot(result)
        return result

    alternatives = (
        Strategy[ExistentialAcceptor[str], int](
            DefinitionKey("nn-demo.compiler", "lazy-product"),
            lambda a, b, _e: Estimate(a * b, CostEstimate(1, a + b, 32)),
            lazy,
        ),
        Strategy[ExistentialAcceptor[str], int](
            DefinitionKey("nn-demo.compiler", "finite-product"),
            lambda a, b, _e: Estimate(a * b, CostEstimate(20 * a * b, 1, 64 * a * b)),
            eager,
            materializes=True,
        ),
    )
    # All examples declare the same Boolean intersection operation, which is associative.
    return plan_composition(
        tuple(Factor(factor, i + 2) for i, factor in enumerate(factors)),
        alternatives,
        Evaluation(),
        associative=True,
        workload=Workload(queries),
    )
