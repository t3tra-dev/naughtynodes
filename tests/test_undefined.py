"""Semantic partiality is an extension contract, independent of diagnostic spelling."""

from dataclasses import dataclass
from typing import cast

import pytest
from tests.test_word_configs import word_runtime

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.symbol_spaces import ScalarEncoding
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, Snapshot, Value
from naughtynodes.foundation.capabilities import Capability
from naughtynodes.foundation.cleanup import close_all
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, ResourceLimit, Undefined
from naughtynodes.foundation.semantics import Pending
from naughtynodes.machine.config import ConfigRule, expression_types
from naughtynodes.machine.config_opt import simplify
from naughtynodes.machine.repr import STAGE, MachineBody, MachineIR
from naughtynodes.models import FunctionalWordTransducer, RegisterMachine
from naughtynodes.semantics.words import subsequential_schema
from naughtynodes.transition import Consumption, MachineSchema, Selection
from naughtynodes.word_execution import WordSource, WordStepper


@dataclass(frozen=True, slots=True)
class ExternalWords:
    domain: IntegerSymbols
    outcome: str
    code: str
    defined: bool = False

    @property
    def schema(self) -> MachineSchema:
        return subsequential_schema(self.domain.type, self.domain.type)

    @property
    def input_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    @property
    def output_encoding(self) -> ScalarEncoding:
        return self.domain.encoding

    def open(self, evaluation: Evaluation) -> WordStepper:
        evaluation.consume(states=1, bytes=64)
        return ExternalSteps(self)


class ExternalSteps:
    def __init__(self, owner: ExternalWords) -> None:
        self.owner = owner
        self.closed = False

    def step(self, event: int, evaluation: Evaluation) -> tuple[int, ...]:
        assert not self.closed
        evaluation.consume(operations=7, bytes=8)
        diagnostic = Diagnostic(self.owner.code, "external failure", (("position", "0"),))
        if self.owner.outcome == "undefined":
            raise Undefined("external undefined", diagnostic=diagnostic)
        if self.owner.outcome == "contract":
            raise ContractError("broken implementation", diagnostic=diagnostic)
        if self.owner.outcome == "resource":
            raise ResourceLimit("external limit", diagnostic=diagnostic)
        return (event,)

    def finish(self, evaluation: Evaluation) -> tuple[int, ...] | None:
        assert not self.closed
        evaluation.consume(operations=3)
        return None if self.owner.outcome == "reject" else ()

    def close(self) -> None:
        self.closed = True


def external_provider(snapshot: Snapshot[object]) -> WordSource | None:
    return (
        snapshot.body.relation
        if isinstance(snapshot.body, MachineBody) and isinstance(snapshot.body.relation, ExternalWords)
        else None
    )


STEPS = Capability(DefinitionKey("tests.undefined", "external-steps"), external_provider)


def external(
    domain: IntegerSymbols,
    outcome: str,
    code: str,
    runtime: Execution[tuple[int, ...], tuple[int, ...] | None],
    *,
    defined: bool = False,
) -> FunctionalWordTransducer[int, int]:
    ir = MachineIR.from_relation(ExternalWords(domain, outcome, code, defined))
    return FunctionalWordTransducer(domain, domain, ir, runtime=runtime)


@pytest.mark.parametrize("code", ("stack-underflow", "field-domain", "arbitrary-extension-cause"))
@pytest.mark.parametrize("accepting", (False, True))
def test_external_undefined_is_provisional_until_upstream_acceptance(code: str, accepting: bool) -> None:
    domain = IntegerSymbols()
    runtime = word_runtime(STEPS)
    source = automata.compose(
        external(domain, "accept" if accepting else "reject", code, runtime),
        external(domain, "undefined", code, runtime),
    )
    request = Evaluation()
    if accepting:
        with pytest.raises(Undefined) as failed:
            source.transduce((1, 2), evaluation=request)
        assert failed.value.diagnostic.code == code
        assert dict(failed.value.diagnostic.details)["factor"] == "1"
        assert dict(failed.value.diagnostic.details)["factor_position"] == "0"
    else:
        assert source.transduce((1, 2), evaluation=request) is None
    assert request.usage.operations >= 21 and request.usage.bytes > 0
    stream = source.stream()
    assert isinstance(stream.feed((1,)), Pending)
    assert isinstance(stream.feed((2,)), Pending)
    if accepting:
        with pytest.raises(Undefined) as failed:
            stream.finish()
        assert failed.value.diagnostic.code == code
        assert dict(failed.value.diagnostic.details)["position"] == "0"
    else:
        assert stream.finish() is None
    assert stream.closed and stream.pending_size == 0


@pytest.mark.parametrize("outcome", ("contract", "resource", "undefined"))
def test_diagnostic_names_do_not_defer_contract_budget_or_totality_failures(outcome: str) -> None:
    domain = IntegerSymbols()
    runtime = word_runtime(STEPS)
    # Even a code used by built-in partial operations cannot reclassify a failure.
    following = external(domain, outcome, "expression-domain", runtime, defined=outcome == "undefined")
    source = automata.compose(external(domain, "reject", "unused", runtime), following)
    kind = ResourceLimit if outcome == "resource" else ContractError
    with pytest.raises(kind):
        source.transduce((1,))
    stream = source.stream()
    with pytest.raises(kind):
        stream.feed((1,))
    assert stream.closed and stream.pending_size == 0


@pytest.mark.parametrize("outcome", ("partial", "contract", "bug", "total", "resource", "cleanup", "total-cleanup"))
@pytest.mark.parametrize("site", ("guard", "update", "terminal"))
def test_existential_acceptance_defers_only_explicit_semantic_undefined(outcome: str, site: str) -> None:
    domain = FiniteSymbols(("a",))
    integer, boolean = expression_types(domain.context)
    schema = OpSchema(
        DefinitionKey("tests.undefined", "config"), (integer,), integer if site == "update" else boolean, stage=STAGE
    )

    def compute(args: tuple[object, ...], _attrs: object, request: Evaluation) -> int | bool:
        request.consume(operations=7)
        if site == "terminal" and args[0] == 1:
            return True
        diagnostic = Diagnostic("stack-underflow", "external failure")
        if outcome == "bug":
            raise ValueError("unexpected implementation failure")
        if outcome == "resource":
            raise ResourceLimit("external limit", diagnostic=diagnostic)
        if outcome == "contract":
            raise ContractError("broken provider", diagnostic=Diagnostic("expression-domain", "broken provider"))
        if outcome in ("cleanup", "total-cleanup"):

            class Owner:
                def close(self) -> None:
                    raise Undefined("extension cleanup failed", diagnostic=diagnostic)

            close_all((Owner(),), request)
        raise Undefined("partial expression", diagnostic=diagnostic)

    with RegisterMachine.builder(
        input_domain=domain,
        fields=("x",),
        selection=Selection.EXISTENTIAL,
        expressions=(ConfigRule(schema, compute, total=outcome in ("total", "total-cleanup")),),
    ) as b:
        start, final = b.state(), b.state()
        b.set_initial(start, values=(0,))
        b.set_final(final)
        partial = b.expression(schema, b.field("x"))
        if site == "terminal":
            b.set_final(start)
            b.transition(
                source=start,
                target=final,
                guard=b.boolean(True),
                updates={"x": b.integer(1)},
                consumption=Consumption.EPSILON,
            )
            source = b.finish(accept=cast(Value[bool], partial))
        else:
            b.transition(
                source=start,
                target=final,
                guard=cast(Value[bool], partial) if site == "guard" else b.boolean(True),
                updates={"x": partial if site == "update" else b.field("x")},
            )
            b.transition(source=start, target=final, guard=b.boolean(True), updates={"x": b.field("x")})
            source = b.finish(accept=b.boolean(True))
    word = () if site == "terminal" else ("a",)
    for run in (source.reference_accepts, source.accepts):
        request = Evaluation()
        if outcome == "partial":
            assert run(word, evaluation=request)
        elif outcome in ("cleanup", "total-cleanup"):
            with pytest.raises(Undefined) as failed:
                run(word, evaluation=request)
            assert failed.value.diagnostic.cleanup_failed
            assert failed.value.diagnostic.code == "stack-underflow"
        else:
            with pytest.raises(ResourceLimit if outcome == "resource" else ContractError):
                run(word, evaluation=request)
        assert request.usage.operations >= 7


def test_constant_folding_rejects_a_broken_totality_declaration_without_publishing() -> None:
    domain = FiniteSymbols(("a",))
    integer, boolean = expression_types(domain.context)
    schema = OpSchema(DefinitionKey("tests.undefined", "bad-total"), (integer,), boolean, stage=STAGE)

    def compute(_args: object, _attrs: object, request: Evaluation) -> bool:
        request.consume(operations=7)
        raise Undefined("undeclared partiality", diagnostic=Diagnostic("stack-underflow", "underflow"))

    with RegisterMachine.builder(
        input_domain=domain, fields=(), expressions=(ConfigRule(schema, compute, total=True),)
    ) as b:
        q = b.state()
        b.set_initial(q, values=())
        b.set_final(q)
        source = b.finish(accept=b.expression(schema, b.integer(0)))
    prepared = simplify(source.ir)
    request = Evaluation()
    with pytest.raises(ContractError, match="became undefined") as failure:
        request.snapshot(prepared)
    assert failure.value.diagnostic.code == "stack-underflow"
    assert request.usage.operations >= 7 and request.usage.bytes > 0
    assert not prepared.reference.cached
    with pytest.raises(ContractError, match="became undefined"):
        source.reference_accepts(())
