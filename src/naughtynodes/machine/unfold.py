"""Finite reachable config expansion, preserving event lookahead and terminal precedence."""

from collections import deque
from functools import partial
from typing import cast

from naughtynodes._native import AcceptorDraft, StateHandle, TransducerStorage
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import OptimizationContract
from naughtynodes.foundation.semantics import SemanticMapping
from naughtynodes.machine.config import ExpressionValues
from naughtynodes.machine.config_analysis import (
    BOUNDS_VERIFIER,
    CONFIG_ENUMERATION,
    FINITE_REACHABLE,
    ConfigBounds,
    field_bounds,
    registered_bounds,
)
from naughtynodes.machine.configuration import ConfigKey, ConfigProgram
from naughtynodes.machine.register_output import RegisterOutputRelation, ValueEmission
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import (
    FINITE_ACCEPTOR,
    FINITE_TABLE,
    STAGE,
    MachineBody,
    MachineIR,
    TransducerRelation,
    validate_snapshot,
)
from naughtynodes.planning import Planner
from naughtynodes.properties import (
    Assessment,
    Certificate,
    Checker,
    Checkers,
    FiniteConfigurations,
    FiniteConfigurationsTag,
    FiniteControl,
    Passes,
    Proven,
    Transformation,
    Verdict,
    default_checkers,
)
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.config import RegisterConfig
from naughtynodes.semantics.words import WORD_FUNCTION, subsequential_schema
from naughtynodes.transition import Consumption

CONTRACT = OptimizationContract(
    DefinitionKey("naughtynodes.config", "unfold-reachable"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping.preserve(LANGUAGE),
    materializes=True,
)


OUTPUT_CONTRACT = OptimizationContract(
    DefinitionKey("naughtynodes.config", "unfold-word-output"),
    (STAGE,),
    STAGE,
    semantic_mapping=SemanticMapping.preserve(WORD_FUNCTION),
    materializes=True,
)


def supports(source: MachineIR) -> bool:
    return (
        source.context.domain_size(source.schema.input) is not None
        and source.schema.terminal.name == "finite-register-final"
        and source.schema.terminal.namespace == "naughtynodes"
    )


REQUIRES = (FINITE_REACHABLE,)


def install_acceptance(planner: Planner, checkers: Checkers) -> None:
    planner.register_preparation(
        CONTRACT,
        partial(unfold, checkers=checkers),
        establishes=ESTABLISHES,
        provides=(FINITE_ACCEPTOR, FINITE_TABLE),
        requires=REQUIRES,
        supports=supports,
    )


def supports_output(source: MachineIR) -> bool:
    return (
        source.schema.terminal == DefinitionKey("naughtynodes", "register-final-output")
        and source.context.domain_size(source.schema.input) is not None
        and source.context.domain_size(symbols_of(source.schema.output)) is not None
    )


def _verify(config: RegisterConfig, ranges: ConfigBounds, evaluation: Evaluation) -> None:
    evaluation.consume(operations=1 + len(config.values))
    row = ranges.locations[config.location]
    if row is None or not all(isinstance(x, int) and v.contains(x) for v, x in zip(row, config.values, strict=True)):
        raise ContractError("Config expansion violated its inductive bounds.")
    if ranges.conserved_sum is not None and sum(cast(tuple[int, ...], config.values)) != ranges.conserved_sum:
        raise ContractError("Config expansion violated its conserved sum.")


def _bounds(
    snapshot: Snapshot[MachineBody], program: ConfigProgram, analyses: Checkers, evaluation: Evaluation
) -> ConfigBounds:
    # Finite field domains bound enumeration independently of interval analysis or extension rules.
    row = tuple(field_bounds(program, kind) for kind in program.field_types)
    if all(v.low is not None and v.high is not None for v in row):
        evaluation.consume(operations=len(row), bytes=8 * len(row) * program.locations)
        return ConfigBounds((row,) * program.locations)
    result = analyses.analyze(registered_bounds(analyses), snapshot, evaluation)
    if not result.finite:
        raise MissingImplementation("Config unfolding requires finite inductive bounds or finite field domains.")
    return result


def _unfold(
    snapshot: Snapshot[MachineBody], evaluation: Evaluation, analyses: Checkers, proposed: ConfigBounds | None = None
) -> Snapshot[MachineBody]:
    explorer = CONFIG_ENUMERATION.require(snapshot)
    bounds = _bounds(snapshot, explorer.program, analyses, evaluation) if proposed is None else proposed
    relation = snapshot.body.relation
    if not isinstance(relation, RegisterRelation):
        raise MissingImplementation("Boolean config expansion requires register acceptance semantics.")
    size = snapshot.context.domain_size(relation.program.domain)
    assert size is not None
    draft = AcceptorDraft(snapshot.context.native, relation.program.domain.identity)
    states: dict[ConfigKey, StateHandle] = {}
    queue: deque[RegisterConfig] = deque()

    def verify(config: RegisterConfig, ranges: ConfigBounds = bounds) -> None:
        _verify(config, ranges, evaluation)

    def intern(config: RegisterConfig) -> StateHandle:
        verify(config)
        key = relation.program.key(config, evaluation)
        if key not in states:
            evaluation.consume(states=1)
            states[key] = draft.state()
            queue.append(config)
        return states[key]

    def closure(config: RegisterConfig, event: int | None) -> tuple[bool, tuple[RegisterConfig, ...]]:
        pending = [config]
        seen = {relation.program.key(config, evaluation)}
        following: dict[ConfigKey, RegisterConfig] = {}
        for current in pending:
            evaluation.consume(operations=1)
            if (
                event is None
                and current.location in relation.finals
                and relation.terminal is not None
                and relation.program.evaluate(current.values, None, evaluation)[relation.terminal.index]
            ):
                return True, tuple(following.values())
            _, successors = explorer.successors(current, event, evaluation)
            for index, next_ in successors:
                verify(next_)
                key = relation.program.key(next_, evaluation)
                if relation.program.rules[index].consumption is Consumption.ONE:
                    following[key] = next_
                elif key not in seen:
                    evaluation.consume(states=1)
                    seen.add(key)
                    pending.append(next_)
        return False, tuple(following.values())

    try:
        draft.set_initial(intern(relation.program.initial))
        while queue:
            config = queue.popleft()
            state = states[relation.program.key(config, evaluation)]
            if closure(config, None)[0]:
                draft.set_final(state)
            for event in range(size):
                _, following = closure(config, event)
                for next_ in sorted(following, key=lambda q: (q.location, q.values)):
                    evaluation.consume(transitions=1)
                    draft.transition(state, draft.symbol(event), intern(next_))
        return evaluation.snapshot(MachineIR.from_storage(relation.program.domain, draft.finish()))
    finally:
        draft.close()


def _verification(
    analyses: Checkers, certificate: Certificate[FiniteConfigurationsTag, ConfigBounds] | None
) -> Checkers:
    if certificate is not None:
        if not analyses.contains_verifier(BOUNDS_VERIFIER):
            raise MissingImplementation("The host has not registered the config bounds certificate verifier.")

        # The plan retains its immutable certificate. Validation does not depend on analysis-cache retention.
        def inspect(snapshot: Snapshot[object], evaluation: Evaluation) -> Assessment | Proven[FiniteConfigurationsTag]:
            result = analyses.verify_certificate(BOUNDS_VERIFIER, snapshot, certificate, evaluation)
            return result if isinstance(result, Proven) else Assessment(Verdict.UNKNOWN, result.reason)

        # An isolated registry avoids conflicting proposals for the same host registry.
        verification = Checkers(cache_size=0)
        verification.register(Checker(BOUNDS_VERIFIER, FINITE_REACHABLE, STAGE, inspect), trusted=True)
    else:
        verification = analyses
    return verification


def unfold(
    source: MachineIR,
    *,
    checkers: Checkers | None = None,
    certificate: Certificate[FiniteConfigurationsTag, ConfigBounds] | None = None,
) -> MachineIR:
    if not supports(source):
        raise MissingImplementation("Boolean unfolding requires enumerated register acceptance semantics.")
    analyses = default_checkers() if checkers is None else checkers
    verification = _verification(analyses, certificate)
    passes = Passes[MachineBody]()
    passes.register(
        Transformation(
            CONTRACT,
            lambda snapshot, evaluation: _unfold(
                snapshot, evaluation, analyses, None if certificate is None else certificate.payload
            ),
            REQUIRES,
        ),
        trusted=True,
    )
    schema = acceptor_schema(source.schema.input)
    return MachineIR(
        passes.plan(
            source,
            CONTRACT.definition,
            lambda value: validate_snapshot(value, source.context, schema),
            checkers=verification,
        ),
        schema,
    )


ESTABLISHES = (FiniteControl, FiniteConfigurations, FINITE_REACHABLE)


def _unfold_output(
    snapshot: Snapshot[MachineBody], evaluation: Evaluation, analyses: Checkers, proposed: ConfigBounds | None
) -> Snapshot[MachineBody]:
    explorer = CONFIG_ENUMERATION.require(snapshot)
    relation = snapshot.body.relation
    if not isinstance(relation, RegisterOutputRelation):
        raise MissingImplementation("Word config expansion requires value-output semantics.")
    bounds = _bounds(snapshot, explorer.program, analyses, evaluation) if proposed is None else proposed
    program = explorer.program
    size = snapshot.context.domain_size(program.domain)
    assert size is not None
    draft = AcceptorDraft(snapshot.context.native, program.domain.identity)
    states: dict[ConfigKey, StateHandle] = {}
    queue: deque[RegisterConfig] = deque()
    emissions: list[tuple[int, ...]] = []
    finals: list[tuple[int, ...]] = []

    def intern(config: RegisterConfig) -> StateHandle:
        _verify(config, bounds, evaluation)
        key = program.key(config, evaluation)
        if key not in states:
            evaluation.consume(states=1, operations=1, bytes=96 + 8 * len(config.values))
            states[key] = draft.state()
            queue.append(config)
            finals.append(())
        return states[key]

    def emit(word: ValueEmission[object], values: ExpressionValues) -> tuple[int, ...]:
        result = word.evaluate(values)
        for value in result:
            evaluation.consume(operations=1, bytes=16)
            if not program.scalar(relation.output_domain).contains(value):
                raise ContractError("Config expansion emitted a value outside its output domain.")
        return result

    try:
        draft.set_initial(intern(program.initial))
        while queue:
            config = queue.popleft()
            state = states[program.key(config, evaluation)]
            terminal = relation.terminals[config.location]
            if terminal is not None:
                assert relation.terminal is not None
                values = program.evaluate(config.values, None, evaluation)
                if values[relation.terminal.index]:
                    finals[state.index] = emit(terminal, values)
                    draft.set_final(state)
            for event in range(size):
                values, successors = explorer.successors(config, event, evaluation)
                for index, next_ in successors:
                    target = intern(next_)
                    output = emit(relation.emissions[index], values)
                    evaluation.consume(operations=1, transitions=1, bytes=48)
                    draft.transition(state, draft.symbol(event), target)
                    emissions.append(output)
        # Publication occurs only after every reachable update, choice and emitted word has been checked.
        evaluation.consume(operations=len(states) + len(emissions), bytes=24 * (len(states) + len(emissions)))
        storage = TransducerStorage(draft.finish(), relation.output_domain.identity, emissions, finals)
        schema = subsequential_schema(program.domain, relation.output_domain)
        return evaluation.snapshot(MachineIR.from_relation(TransducerRelation(schema, relation.output_domain, storage)))
    finally:
        draft.close()


def unfold_output(
    source: MachineIR,
    *,
    checkers: Checkers | None = None,
    certificate: Certificate[FiniteConfigurationsTag, ConfigBounds] | None = None,
) -> MachineIR:
    """Plan finite word semantics from a reachable-config proof and an independent enumerator."""
    if not supports_output(source):
        raise MissingImplementation("Word unfolding requires an enumerated input domain and value outputs.")
    analyses = default_checkers() if checkers is None else checkers
    verification = _verification(analyses, certificate)
    passes = Passes[MachineBody]()
    passes.register(
        Transformation(
            OUTPUT_CONTRACT,
            lambda snapshot, evaluation: _unfold_output(
                snapshot, evaluation, analyses, None if certificate is None else certificate.payload
            ),
            REQUIRES,
        ),
        trusted=True,
    )
    schema = subsequential_schema(source.schema.input, source.schema.output.parameters[0])
    return MachineIR(
        passes.plan(
            source,
            OUTPUT_CONTRACT.definition,
            lambda value: validate_snapshot(value, source.context, schema),
            checkers=verification,
        ),
        schema,
    )
