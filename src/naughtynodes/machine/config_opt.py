"""Shared pure expression simplification for typed config fields."""

from dataclasses import replace
from functools import partial
from typing import cast

from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Value
from naughtynodes.foundation.diagnostics import (
    ContractError,
    Diagnostic,
    MissingImplementation,
    PreconditionError,
)
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.ir import Attributes, OpSchema, Region, RegionRewriter, attribute, legalize_region
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.config import (
    ADD,
    BOOLEAN,
    BOTH,
    EITHER,
    EQUAL,
    INTEGER,
    LESS,
    NOT,
    SUBTRACT,
    SYMBOL_VALUE,
    WORD_CONCAT,
    WORD_EMPTY,
    expression_encoding,
    expression_kind,
    expression_schemas,
    symbol_key,
)
from naughtynodes.machine.config_analysis import ConfigBounds
from naughtynodes.machine.configuration import ConfigProgram
from naughtynodes.machine.register_output import RegisterOutputRelation
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import (
    CONFIGURATION,
    STAGE,
    TERMINALS,
    TRANSITIONS,
    MachineBody,
    MachineIR,
    validate_snapshot,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers, Deterministic, FiniteConfigurations, FiniteControl, Passes, Transformation
from naughtynodes.semantics.acceptance import LANGUAGE
from naughtynodes.semantics.words import WORD_FUNCTION
from naughtynodes.transition import Consumption

EXPRESSIONS = DefinitionKey("naughtynodes.config", "expressions")
SIMPLIFY = OptimizationContract(
    DefinitionKey("naughtynodes.config", "simplify"),
    (STAGE,),
    STAGE,
    preserves=frozenset({FiniteControl.definition, FiniteConfigurations.definition, Deterministic.definition}),
    effects=frozenset({EXPRESSIONS, TRANSITIONS, TERMINALS}),
    unchanged=frozenset({CONFIGURATION}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION),
)


NORMALIZE = OptimizationContract(
    DefinitionKey("naughtynodes.config", "normalize"),
    (STAGE,),
    STAGE,
    effects=frozenset({EXPRESSIONS, TRANSITIONS, TERMINALS}),
    unchanged=frozenset({CONFIGURATION}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION),
)

NORMALIZE_EVALUATION = OptimizationContract(
    DefinitionKey("naughtynodes.config", "normalize-evaluation"),
    (STAGE,),
    STAGE,
    effects=frozenset({EXPRESSIONS, TRANSITIONS, TERMINALS}),
    unchanged=frozenset({CONFIGURATION}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION),
)


def _roots(relation: ConfigProgram) -> tuple[Value[object], ...]:
    return tuple(value for rule in relation.rules for value in (rule.guard, *rule.updates))


def _rebuild(relation: ConfigProgram, region: Region, values: tuple[Value[object], ...]) -> ConfigProgram:
    width = len(relation.fields) + 1
    rules = tuple(
        replace(
            rule,
            guard=cast(Value[bool], values[width * index]),
            updates=tuple(v for v in values[width * index + 1 : width * (index + 1)]),
        )
        for index, rule in enumerate(relation.rules)
    )
    used = {schema.definition for schema in region.schemas}
    return replace(
        relation,
        region=region,
        rules=rules,
        expressions=tuple(rule for rule in relation.expressions if rule.schema.definition in used),
    )


def normalize_relation[R: RegisterRelation | RegisterOutputRelation](
    relation: R, evaluation: Evaluation, *, legal: frozenset[DefinitionKey] | None = None
) -> R:
    relation = relation.prune_rules(evaluation)
    program, roots = normalize_program(relation.program, relation.observation_roots, evaluation, legal=legal)
    if program is relation.program:
        return relation
    return relation.with_program(program, roots)


def normalize_program(
    relation: ConfigProgram,
    observation_roots: tuple[Value[object], ...],
    evaluation: Evaluation,
    *,
    legal: frozenset[DefinitionKey] | None = None,
) -> tuple[ConfigProgram, tuple[Value[object], ...]]:
    """Expand registered macros into the closed Machine expression core before encoding."""
    relation = relation.prune_rules(evaluation)
    extensions = {rule.schema.definition: rule for rule in relation.expressions}
    core = expression_schemas(relation.domain.context, relation.domain, relation.domains, relation.value_types)
    allowed = frozenset(core) if legal is None else legal
    schemas = core | {key: rule.schema for key, rule in extensions.items()}
    if not allowed <= schemas.keys():
        raise ContractError("Config legalization must name registered Machine expressions.")
    if all(schema.definition in allowed for schema in relation.region.schemas):
        for value in observation_roots:
            relation.region.require_value(value)
        used = {schema.definition for schema in relation.region.schemas}
        expressions = tuple(rule for rule in relation.expressions if rule.schema.definition in used)
        if expressions != relation.expressions:
            evaluation.consume(operations=len(relation.expressions), bytes=64 + 8 * len(expressions))
            relation = replace(relation, expressions=expressions)
        return relation, observation_roots

    def expand(
        rewriter: RegionRewriter,
        schema: OpSchema[object],
        arguments: tuple[Value[object], ...],
        attributes: Attributes,
        request: Evaluation,
    ) -> Value[object]:
        rule = extensions.get(schema.definition)
        if rule is None or rule.schema != schema or rule.normalize is None:
            raise MissingImplementation(f"No normalization rule for config expression {schema.definition}.")
        return rule.normalize(rewriter, arguments, attributes, request)

    evaluation.consume(operations=len(relation.rules), bytes=8 * len(relation.rules) * (1 + len(relation.fields)))
    original_roots = _roots(relation)
    region, values = legalize_region(
        relation.region,
        original_roots + observation_roots,
        evaluation,
        legal=lambda schema: schema.definition in allowed and schemas[schema.definition] == schema,
        expand=expand,
    )
    return _rebuild(relation, region, values[: len(original_roots)]), values[len(original_roots) :]


def _normalize(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
    relation = snapshot.body.relation
    if not isinstance(relation, (RegisterRelation, RegisterOutputRelation)):
        raise MissingImplementation("Config normalization requires field-expression semantics.")
    normalized = normalize_relation(relation, evaluation)
    return snapshot if normalized is relation else evaluation.snapshot(MachineIR.from_relation(normalized))


def _normalize_evaluation(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
    relation = snapshot.body.relation
    if not isinstance(relation, (RegisterRelation, RegisterOutputRelation)):
        raise MissingImplementation("Config normalization requires field-expression semantics.")
    if relation.evaluable:
        return snapshot
    program = relation.program
    evaluation.consume(operations=len(program.expressions), bytes=32 * len(program.expressions))
    legal = frozenset(
        expression_schemas(program.domain.context, program.domain, program.domains, program.value_types)
    ) | frozenset(rule.schema.definition for rule in program.expressions if rule.evaluate is not None)
    return evaluation.snapshot(MachineIR.from_relation(normalize_relation(relation, evaluation, legal=legal)))


def _fold(definition: DefinitionKey, args: tuple[int | bool, ...]) -> int | bool | None:
    if definition == ADD:
        return int(args[0]) + int(args[1])
    if definition == SUBTRACT:
        return int(args[0]) - int(args[1])
    if definition == LESS:
        return int(args[0]) < int(args[1])
    if definition == EQUAL:
        return args[0] == args[1]
    if definition == BOTH:
        return bool(args[0]) and bool(args[1])
    if definition == EITHER:
        return bool(args[0]) or bool(args[1])
    if definition == NOT:
        return not args[0]
    return None


def simplify_program(
    relation: ConfigProgram, observation_roots: tuple[Value[object], ...], evaluation: Evaluation
) -> tuple[ConfigProgram, tuple[Value[object], ...]]:
    schemas = expression_schemas(relation.domain.context, relation.domain, relation.domains, relation.value_types)
    extensions = {rule.schema.definition: rule for rule in relation.expressions}
    constants: dict[int, int | bool] = {}
    roots = _roots(relation) + observation_roots
    evaluation.consume(operations=len(roots), bytes=32 * len(roots))
    needed = {v.index for v in roots}
    for op in reversed(relation.region.operations):
        evaluation.consume(operations=1)
        if op.result in needed:
            evaluation.consume(operations=len(op.operands), bytes=32 * len(op.operands))
            needed.update(op.operands)
    # Folding work is separate from the rewriter's allocation and traversal costs.
    evaluation.consume(operations=len(relation.rules))
    with RegionRewriter(relation.region, evaluation) as rewriter:
        for op in relation.region.operations:
            evaluation.consume(operations=1)
            if op.result not in needed:
                continue
            kind = expression_kind(op.definition)
            if kind == WORD_CONCAT:
                for side, index in enumerate(op.operands):
                    if expression_kind(relation.region.operations[index].definition) == WORD_EMPTY:
                        rewriter.replace(relation.region.value(op.result), relation.region.value(op.operands[1 - side]))
                        break
            constant: int | bool | None = None
            if kind in (INTEGER, BOOLEAN, SYMBOL_VALUE):
                constant = attribute(op.attributes, 0, bool if kind == BOOLEAN else int)
            elif op.operands and all(index in constants for index in op.operands):
                args = tuple(constants[index] for index in op.operands)
                evaluation.consume(operations=1 + sum((value.bit_length() + 31) // 32 for value in args))
                rule = extensions.get(op.definition)
                if rule is None:
                    constant = _fold(kind, args)
                elif (
                    rule.total
                    and rule.evaluate is not None
                    and relation.region.value_types[op.result] not in relation.value_types
                ):
                    computed = rule.compute(args, op.attributes, evaluation)
                    if type(computed) is not int and type(computed) is not bool:
                        raise ContractError("Scalar constant evaluation returned the wrong representation.")
                    constant = computed
                if constant is not None and not expression_encoding(
                    relation.region.value_types[op.result], relation.encoding, relation.bindings
                ).contains(constant):
                    raise ContractError("Constant evaluation returned the wrong expression type.")
            if constant is not None:
                constants[op.result] = constant
                if kind not in (INTEGER, BOOLEAN, SYMBOL_VALUE):
                    schema = schemas[
                        symbol_key(SYMBOL_VALUE, relation.region.value_types[op.result])
                        if relation.region.value_types[op.result] in (relation.domain, *relation.domains)
                        else BOOLEAN
                        if type(constant) is bool
                        else INTEGER
                    ]
                    replacement = rewriter.op(schema, attributes=(("value", constant),))
                    rewriter.replace(relation.region.value(op.result), replacement)
        roots = _roots(relation)
        region, values = rewriter.commit_many(roots + observation_roots)
    return _rebuild(relation, region, values[: len(roots)]), values[len(roots) :]


def _simplify(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
    relation = snapshot.body.relation
    if not isinstance(relation, (RegisterRelation, RegisterOutputRelation)):
        raise MissingImplementation("Config simplification requires a pure field-expression program.")
    relation = relation.prune_rules(evaluation)
    program, roots = simplify_program(relation.program, relation.observation_roots, evaluation)
    folded = relation.with_program(program, roots)
    relation = folded.prune_rules(evaluation)
    if relation is not folded:
        # Folding can expose further literal-false guards; discard their expression roots too.
        program, roots = simplify_program(relation.program, relation.observation_roots, evaluation)
        relation = relation.with_program(program, roots)
    return evaluation.snapshot(MachineIR.from_relation(relation))


_passes = Passes[MachineBody]()
_passes.register(Transformation(SIMPLIFY, _simplify), trusted=True)
_passes.register(Transformation(NORMALIZE, _normalize))
_passes.register(Transformation(NORMALIZE_EVALUATION, _normalize_evaluation))


def simplify(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    return MachineIR(
        _passes.plan(
            source,
            SIMPLIFY.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )


def normalize(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    return MachineIR(
        _passes.plan(
            source,
            NORMALIZE.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )


def normalize_evaluation(source: MachineIR, *, checkers: Checkers | None = None) -> MachineIR:
    """Make reference enumeration executable while retaining implemented extension Ops."""
    return MachineIR(
        _passes.plan(
            source,
            NORMALIZE_EVALUATION.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=checkers,
        ),
        source.schema,
    )


def install_preparations(planner: Planner, checkers: Checkers) -> None:
    """Each consumer requests its capability; core normalization also enables interpretation."""
    from naughtynodes.machine.config_analysis import CONFIG_ENUMERATION
    from naughtynodes.machine.labels import FINITE_SOURCE
    from naughtynodes.machine.unfold import supports, supports_output

    planner.register_preparation(
        NORMALIZE_EVALUATION,
        partial(normalize_evaluation, checkers=checkers),
        provides=(CONFIG_ENUMERATION,),
        supports=lambda source: supports(source) or supports_output(source),
    )
    planner.register_preparation(
        NORMALIZE,
        partial(normalize, checkers=checkers),
        provides=(FINITE_SOURCE, CONFIG_ENUMERATION),
        supports=supports,
        priority=-1,
    )


REACHABLE_SIMPLIFY = OptimizationContract(
    DefinitionKey("naughtynodes.config", "simplify-reachable"),
    (STAGE,),
    STAGE,
    effects=frozenset({EXPRESSIONS, TRANSITIONS, TERMINALS}),
    semantic_mapping=SemanticMapping.preserve(LANGUAGE, WORD_FUNCTION),
)


def simplify_reachable(
    source: MachineIR, *, bounds: ConfigBounds | None = None, checkers: Checkers | None = None
) -> MachineIR:
    """Fold guards proven constant on the reachable invariant; retain no all-config evidence."""
    from naughtynodes.machine.config_analysis import (
        abstract_values,
        input_partition,
        prepare_analysis,
        registered_bounds,
        verify_invariant,
    )
    from naughtynodes.properties import Proven, default_checkers

    analyses = default_checkers() if checkers is None else checkers

    def execute(snapshot: Snapshot[MachineBody], evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        if not isinstance(relation, (RegisterRelation, RegisterOutputRelation)):
            raise MissingImplementation("Reachable simplification requires config expressions.")
        proposed = bounds if bounds is not None else analyses.analyze(registered_bounds(analyses), snapshot, evaluation)
        proof = verify_invariant(snapshot, proposed, evaluation, checkers=analyses)
        if not isinstance(proof, Proven):
            raise PreconditionError(f"Reachable invariant is not proven: {proof.reason}")
        proof.evidence.verify(snapshot, proof.evidence.property)
        relation = relation.prune_rules(evaluation)
        program = relation.program
        prepared = prepare_analysis(program, analyses, evaluation)
        events = tuple(input_partition(prepared, evaluation))
        schemas = expression_schemas(program.domain.context, program.domain, program.domains, program.value_types)
        roots: list[Value[object]] = []
        with RegionRewriter(program.region, evaluation) as rw:
            for rule, checked in zip(program.rules, prepared.rules, strict=True):
                evaluation.consume(operations=1, bytes=8 * (1 + len(rule.updates)))
                row = proposed.locations[rule.source]
                flags: set[bool] = set()
                if row is not None:
                    for event in events:
                        if event is None and rule.consumption is Consumption.ONE:
                            continue
                        abstract = abstract_values(
                            prepared.region, row, event, evaluation, prepared.expressions, roots=(checked.guard.index,)
                        )
                        # A bound on values does not license erasing a potentially failing computation.
                        partial = {r.schema.definition for r in prepared.expressions if not r.total}
                        if any(prepared.region.operations[i].definition in partial for i in abstract):
                            flags.update((False, True))
                            break
                        result = abstract[checked.guard.index]
                        assert isinstance(result, frozenset)
                        flags.update(result)
                guard = (
                    rw.op(schemas[BOOLEAN], attributes=(("value", next(iter(flags))),))
                    if len(flags) == 1
                    else rule.guard
                )
                roots.extend((guard, *rule.updates))
            region, rewritten = rw.commit_many(tuple(roots) + relation.observation_roots)
        updated = _rebuild(program, region, rewritten[: len(roots)])
        evaluation.record(
            Diagnostic(
                "used-invariant",
                "Guard simplification on reachable configurations.",
                (("property", str(proof.evidence.property.definition)), ("scope", proof.evidence.property.scope.name)),
            )
        )
        return evaluation.snapshot(MachineIR.from_relation(relation.with_program(updated, rewritten[len(roots) :])))

    passes = Passes[MachineBody]()
    passes.register(Transformation(REACHABLE_SIMPLIFY, execute), trusted=True)
    return MachineIR(
        passes.plan(
            source,
            REACHABLE_SIMPLIFY.definition,
            lambda snapshot: validate_snapshot(snapshot, source.context, source.schema),
            checkers=analyses,
        ),
        source.schema,
    )
