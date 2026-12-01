"""Finite acceptor legalization into capture-free ECMAScript pattern expressions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from naughtynodes.algebra.semiring import IDEMPOTENT_ADD, SEMIRING, KleeneStar, Semiring
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation
from naughtynodes.foundation.evaluation import Call, Evaluation, LegalizationContract, Ref
from naughtynodes.foundation.ir import Snapshot, Value
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.foundation.semantics import (
    IDENTITY,
    AdaptedInput,
    InputCorrespondence,
    Observation,
    QueryInterpretation,
    SemanticMapping,
)
from naughtynodes.machine.elimination import eliminate_all, prepare
from naughtynodes.machine.repr import FINITE_TABLE, FiniteRelation, MachineIR
from naughtynodes.machine.repr import STAGE as SOURCE_STAGE
from naughtynodes.semantics.acceptance import LANGUAGE, acceptor_schema
from naughtynodes.semantics.words import SYMBOL_WORD_INPUT
from naughtynodes.target_contracts import Support, SupportReport
from naughtynodes.targets.regexp.operations import RegexBuilder, emit
from naughtynodes.targets.regexp.repr import STAGE as TARGET_STAGE
from naughtynodes.targets.regexp.repr import Fragment, MatchMode, RegexBody, RegexIR, validate_snapshot

SYMBOLS_TO_TEXT = DefinitionKey("naughtynodes.regexp", "symbols-to-unicode-text")
SEARCH = DefinitionKey("naughtynodes.regexp", "substring-membership")
SUBSTRING_QUERY = DefinitionKey("naughtynodes.regexp", "exists-accepted-substring")


def _substring_query(observer: Callable[[object], object], value: object, evaluation: Evaluation) -> bool:
    if not isinstance(value, tuple):
        raise ContractError("Substring observation requires a word.")
    word = cast(tuple[object, ...], value)
    for start in range(len(word) + 1):
        evaluation.consume(operations=1)
        for end in range(start, len(word) + 1):
            evaluation.consume(operations=1 + end - start, bytes=8 * (end - start))
            result = observer(word[start:end])
            if type(result) is not bool:
                raise ContractError("Substring observation requires Boolean acceptance results.")
            if result:
                return True
    return False


def _symbols(source: MachineIR) -> tuple[str, ...]:
    if source.schema != acceptor_schema(source.schema.input):
        raise ContractError("ECMAScript RegExp requires finite Boolean acceptor semantics.")
    values = source.context.domain_values(source.schema.input)
    if values is None:
        raise MissingImplementation("ECMAScript RegExp needs the input domain's symbol mapping.")
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or len(value) != 1 or 0xD800 <= ord(value) <= 0xDFFF:
            raise ContractError("ECMAScript RegExp input symbols must be single Unicode scalars.")
        result.append(value)
    return tuple(result)


def _lower(source: MachineIR, mode: MatchMode, evaluation: Evaluation, observation: Observation) -> Snapshot[RegexBody]:
    symbols = _symbols(source)
    storage = FINITE_TABLE.require(evaluation.snapshot(source))
    builder = RegexBuilder(source.context, mode, evaluation)
    arcs: list[tuple[int, int, Value[Fragment]]] = []
    finals: list[int] = []
    pending, seen = [storage.initial], {storage.initial}
    for state in pending:
        evaluation.consume(operations=1)
        if FiniteRelation(source.schema, storage).accepting(state, evaluation):
            finals.append(state)
        with native_errors(evaluation):
            row = storage.expand(state, limits(evaluation))
        charge(evaluation, row.usage)
        for edge in row.transitions:
            evaluation.consume(operations=1, bytes=24)
            arcs.append(
                (state, edge.target, builder.empty if edge.input is None else builder.literal(symbols[edge.input]))
            )
            if edge.target not in seen:
                seen.add(edge.target)
                pending.append(edge.target)

    algebra = Semiring(
        DefinitionKey("naughtynodes.regexp", "language-algebra"),
        builder.never,
        builder.empty,
        lambda a, b, _e: builder.alternate(a, b),
        lambda a, b, _e: builder.sequence(a, b),
        frozenset({SEMIRING, IDEMPOTENT_ADD}),
        lambda value, _e: value == builder.never,
    )
    # Synthetic endpoints are introduced by the shared engine, not the emitter.
    graph = prepare(
        storage.state_count,
        storage.initial,
        tuple(finals),
        arcs,
        algebra,
        evaluation,
    )
    result = eliminate_all(
        graph, algebra, KleeneStar(algebra.definition, lambda value, _e: builder.repeat(value)), evaluation
    )
    target = builder.finish(result.expression(algebra), observation=observation)
    return evaluation.snapshot(target)


@dataclass(frozen=True, slots=True)
class ECMAScriptRegex:
    mode: MatchMode = "fullmatch"

    @property
    def legalization(self) -> LegalizationContract:
        return LegalizationContract(
            DefinitionKey("naughtynodes", f"regexp.ecmascript.{self.mode}"),
            (SOURCE_STAGE,),
            TARGET_STAGE,
            SemanticMapping(
                frozenset({LANGUAGE}),
                LANGUAGE if self.mode == "fullmatch" else SEARCH,
                input_map=SYMBOLS_TO_TEXT,
                reference_query=IDENTITY if self.mode == "fullmatch" else SUBSTRING_QUERY,
            ),
            materializes=True,
        )

    def __post_init__(self) -> None:
        if self.mode not in ("fullmatch", "search"):
            raise ContractError("Unknown RegExp matching mode.")

    def analyze_support(self, source: MachineIR, evaluation: Evaluation) -> SupportReport:
        try:
            _symbols(source)
        except ContractError as error:
            return SupportReport(Support.UNSUPPORTED, str(error))
        except MissingImplementation as error:
            return SupportReport(Support.UNKNOWN, str(error))
        if FINITE_TABLE.resolve(evaluation.snapshot(source)) is None:
            return SupportReport(
                Support.REQUIRES_PROPERTIES,
                "ECMAScript RegExp requires an explicit finite table.",
                capabilities=(FINITE_TABLE,),
            )
        return SupportReport(Support.SUPPORTED)

    def lower(self, source: MachineIR, evaluation: Evaluation) -> RegexIR:
        symbols = _symbols(source)
        origin = source.observation
        if origin is None:
            raise ContractError("RegExp legalization requires a declared language observation.")
        observation = Observation(
            LANGUAGE if self.mode == "fullmatch" else SEARCH,
            source.context.intern_type(DefinitionKey("naughtynodes.regexp", "unicode-scalar"), str),
            origin.result,
            (("mode", self.mode),),
        )

        def text(value: object, request: Evaluation) -> str:
            if not isinstance(value, tuple):
                raise ContractError("RegExp input correspondence requires a word over the declared alphabet.")
            for c in cast(tuple[object, ...], value):
                request.consume(operations=1)
                if type(c) is not str or c not in symbols:
                    raise ContractError("RegExp input correspondence requires a word over the declared alphabet.")
                request.consume(bytes=4 * len(c))
            return "".join(cast(tuple[str, ...], value))

        call = Call(
            source.context,
            self.legalization,
            (source.reference,),
            lambda request: _lower(source, self.mode, request, observation),
            lambda value: validate_snapshot(value, source.context, self.mode),
            observation=observation,
            input_mapping=InputCorrespondence(
                SYMBOLS_TO_TEXT,
                origin.input,
                observation.input,
                lambda word, e: AdaptedInput(text(word, e)),
                accepts=SYMBOL_WORD_INPUT,
                produces=DefinitionKey("naughtynodes.inputs", "text"),
            ),
            reference_query=None
            if self.mode == "fullmatch"
            else QueryInterpretation(SUBSTRING_QUERY, _substring_query),
        )
        return RegexIR(Ref.deferred(call), self.mode)

    def emit(self, target: RegexIR, evaluation: Evaluation) -> str:
        if target.mode != self.mode:
            raise ContractError("RegExp emission mode does not match its target IR.")
        return emit(target, evaluation)
