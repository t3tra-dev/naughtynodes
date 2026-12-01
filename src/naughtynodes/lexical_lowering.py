"""Explicit construction adapter from a language to one named lexical rule.

This changes the observation from language membership to token selection. It is
an ordered-rule construction, not a claim that Boolean and token results agree.
Only the compiled prefix recognizer enters the lexical body; source IRs stay in
the dependency plan.
"""

from naughtynodes._native import encode_acceptor
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Transaction
from naughtynodes.foundation.diagnostics import ContractError, MissingImplementation, PreconditionError
from naughtynodes.foundation.evaluation import Call, OperationContract, Ref
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.lexical import STAGE, LexicalBody, LexicalIR, LexicalPattern, LexicalRule
from naughtynodes.machine import MachineIR
from naughtynodes.machine.lowering import from_algebraic
from naughtynodes.machine.operations import materialize
from naughtynodes.machine.opt import determinize
from naughtynodes.planning import Planner
from naughtynodes.properties import Checkers, default_checkers
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.semantics.lexical import lexer_schema


def _machine(source: AlgebraicIR | MachineIR, planner: Planner, checks: Checkers, evaluation: Evaluation) -> MachineIR:
    if isinstance(source, MachineIR):
        return source
    for group in planner.search(source, MachineIR, evaluation, checkers=checks):
        applicable: list[MachineIR] = []
        for candidate in group:
            if candidate.target.schema != source.schema or any(
                b.inputs is not None or b.results is not None or b.observer is not None or b.query is not None
                for b in candidate.bindings
            ):
                continue
            try:
                candidate.verify(source, checks, evaluation)
            except (MissingImplementation, PreconditionError) as error:
                error.raise_if_cleanup_failed()
                continue
            applicable.append(candidate.target)
        if len(applicable) > 1:
            raise ContractError("Ambiguous lexical language preparations.")
        if applicable:
            return applicable[0]
    raise MissingImplementation("No lexical language preparation preserves the input observation.")


def rule(
    source: AlgebraicIR | MachineIR,
    name: str,
    *,
    skip: bool = False,
    planner: Planner | None = None,
    checkers: Checkers | None = None,
) -> LexicalIR:
    if type(name) is not str or not name or type(skip) is not bool:
        raise ContractError("Invalid lexical rule name or skip flag.")
    if source.schema != acceptor_schema(source.schema.input):
        raise ContractError("A lexical language adapter needs finite Boolean acceptor semantics.")
    checks = default_checkers() if checkers is None else checkers
    if planner is None:
        planner = Planner()
        planner.register(from_algebraic.CONTRACT, from_algebraic.lower)
    host = planner
    domain = source.schema.input
    kinds = FiniteSymbols(() if skip else (name,), context=source.context).type

    def execute(evaluation: Evaluation) -> Snapshot[LexicalBody]:
        machine = _machine(source, host, checks, evaluation)
        prepared = determinize(machine, planner=host, checkers=checks)
        storage = materialize(prepared, evaluation)
        with native_errors(evaluation):
            result = encode_acceptor(storage, limits(evaluation))
        charge(evaluation, result.usage)
        table = result.table
        evaluation.consume(
            operations=table.state_count + table.transition_count,
            bytes=16 * table.transition_count + 8 * table.state_count,
        )
        offsets, inputs, targets = table.offsets, table.inputs, table.targets
        finals = frozenset(q for q, flag in enumerate(table.finals) if flag)
        reverse: list[list[int]] = [[] for _ in range(table.state_count)]
        for q in range(table.state_count):
            for i in range(offsets[q], offsets[q + 1]):
                evaluation.consume(operations=1)
                reverse[targets[i]].append(q)
        productive = set(finals)
        pending = list(finals)
        for q in pending:
            for predecessor in reverse[q]:
                evaluation.consume(operations=1)
                if predecessor not in productive:
                    productive.add(predecessor)
                    pending.append(predecessor)
        pattern = LexicalPattern(
            tuple(
                tuple((inputs[i], targets[i]) for i in range(offsets[q], offsets[q + 1]) if targets[i] in productive)
                for q in range(table.state_count)
            ),
            finals,
            table.initial,
        )
        body = LexicalBody(domain, (LexicalRule(name, pattern, skip),), kinds)
        return Transaction[LexicalBody](source.context, STAGE, lambda _: None).commit(body, evaluation=evaluation)

    contract = OperationContract(
        DefinitionKey("naughtynodes.lexical", "rule-from-language"), (source.stage,), STAGE, materializes=True
    )
    return LexicalIR(
        Ref.deferred(
            Call(
                source.context,
                contract,
                (source.reference,),
                execute,
                lambda _: None,
                observation=lexer_schema(domain, kinds).observation,
            )
        ),
        domain,
        kinds,
    )
