"""Word factors lower independently; composition never requires enumerating their config product."""

from dataclasses import replace
from itertools import product

import pytest
from tests.test_register_transducer import delayed
from tests.test_word_configs import finite_identity, rejector

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import transduce
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.encoded.word_pipeline import STORAGE, WordPipeline
from naughtynodes.foundation import Evaluation, ResourceBudget, Snapshot
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit, Undefined
from naughtynodes.models import FunctionalWordTransducer


@pytest.mark.parametrize("accepting", (False, True))
def test_provisional_undefined_output_is_observed_only_after_upstream_acceptance(accepting: bool) -> None:
    from naughtynodes.encoded.serialization import dumps, loads
    from naughtynodes.foundation.semantics import Pending
    from naughtynodes.machine.analysis import Equivalent
    from naughtynodes.machine.words import kernels as reference
    from naughtynodes.models import RegisterTransducer

    inputs = FiniteSymbols[str](("a", "b"))
    middle = FiniteSymbols[str](("x",), context=inputs.context)

    def prefix(output: tuple[str, ...]) -> FunctionalWordTransducer[str, str]:
        with FunctionalWordTransducer.builder(input_domain=inputs, output_domain=middle) as b:
            q = b.state()
            b.set_initial(q)
            if accepting:
                b.set_final(q)
            b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(output))
            return b.finish()

    first, equivalent = prefix(("x",)), prefix(())
    with RegisterTransducer.builder(input_domain=middle, fields=("n",)) as b:
        q = b.state()
        b.set_initial(q, values=(0,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"n": b.subtract(b.field("n"), b.integer(1))},
            output=b.emit(),
        )
        following = b.finish(accept=b.boolean(True))
    if not accepting:
        assert isinstance(automata.equivalent(first, equivalent), Equivalent)
        assert automata.compose(equivalent, following).transduce(("a",)) is None
    composed = automata.compose(first, following)
    encoded = Compiler().lower(composed, to=EncodedIR)
    restored = loads(dumps(encoded))
    for run in (
        lambda: composed.transduce(("a",)),
        lambda: reference().run(composed.ir, (0,), Evaluation()),
        lambda: transduce(encoded, (0,)),
        lambda: transduce(restored, (0,)),
    ):
        if accepting:
            with pytest.raises(Undefined) as failed:
                run()
            assert failed.value.diagnostic.code == "field-domain"
            assert dict(failed.value.diagnostic.details)["position"] == "0"
        else:
            assert run() is None
    # A temporary chunk boundary cannot decide whether the upstream word accepts.
    stream = composed.stream()
    assert isinstance(stream.feed(("a",)), Pending)
    if accepting:
        with pytest.raises(Undefined):
            stream.feed((), final=True)
    else:
        assert stream.feed((), final=True) is None
    assert stream.closed and stream.pending_size == 0
    # A later upstream rejection discards the speculative downstream diagnostic.
    stream = composed.stream()
    assert isinstance(stream.feed(("a",)), Pending)
    assert stream.feed(("b",), final=True) is None


def test_compiled_mixed_factors_preserve_terminal_flush_rejection_and_empty_words() -> None:
    reject = rejector()
    domain = reject.input_domain
    assert isinstance(domain, FiniteSymbols)
    config, native = delayed(domain, "a"), finite_identity(domain)
    for source in (
        automata.compose(config, config),
        automata.compose(config, native),
        automata.compose(native, config),
        automata.compose(config, FunctionalWordTransducer(domain, domain, reject.ir)),
    ):
        encoded = Compiler().lower(source, to=EncodedIR)
        assert not encoded.reference.cached
        for length in range(4):
            for word in product(domain.symbols, repeat=length):
                expected = source.transduce(word)
                actual = transduce(encoded, tuple(domain.index(v) for v in word))
                assert actual == (None if expected is None else tuple(domain.index(v) for v in expected))
        body = Evaluation().snapshot(encoded).body
        assert body.storage.contract is STORAGE and isinstance(body.data, WordPipeline)
        assert len(body.data.factors) == 2


def test_deep_unbounded_config_pipeline_reuses_factor_storage_and_has_no_cartesian_table() -> None:
    factor = delayed(IntegerSymbols(), 0)
    source = factor.compose(factor)
    for _ in range(62):
        source = automata.compose(source, factor)
    encoded = Compiler().lower(source, to=EncodedIR)
    request = Evaluation(ResourceBudget(max_states=10))
    body = request.snapshot(encoded).body
    assert isinstance(body.data, WordPipeline)
    pending = list(body.data.factors)
    leaves: list[Snapshot[EncodedBody]] = []
    while pending:
        part = pending.pop()
        if isinstance(part.body.data, WordPipeline):
            pending.extend(part.body.data.factors)
        else:
            leaves.append(part)
    assert len(leaves) == 64
    assert len({part.body.storage.identity for part in leaves}) == 1
    assert transduce(encoded, (), budget=ResourceBudget(max_states=100)) == ()
    assert transduce(encoded, (1 << 200, -7)) == (1 << 200, -7)
    for budget in (ResourceBudget(max_operations=1), ResourceBudget(max_bytes=0)):
        failed = Compiler().lower(source, to=EncodedIR)
        with pytest.raises(ResourceLimit):
            Evaluation(budget).snapshot(failed)
        assert not failed.reference.cached


def test_pipeline_publication_rejects_disconnected_factors() -> None:
    domain = FiniteSymbols[str](("a", "b"))
    source = delayed(domain, "a").compose(delayed(domain, "b"))
    body = Evaluation().snapshot(Compiler().lower(source, to=EncodedIR)).body
    assert isinstance(body.data, WordPipeline)
    with pytest.raises(ContractError):
        STORAGE.publish(body.storage.binding, replace(body.data, factors=()))
    different = delayed(FiniteSymbols[str](("a", "b")), "a")
    other = Evaluation().snapshot(Compiler().lower(different, to=EncodedIR))
    with pytest.raises(ContractError, match="disconnected"):
        STORAGE.publish(body.storage.binding, replace(body.data, factors=(body.data.factors[0], other)))


def test_downstream_rejection_cannot_hide_an_undefined_upstream_word() -> None:
    from naughtynodes.machine.words import kernels as reference
    from naughtynodes.models import RegisterTransducer

    domain = FiniteSymbols[str](("a", "b"))
    with RegisterTransducer.builder(input_domain=domain, fields=("remaining",)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"remaining": b.subtract(b.field("remaining"), b.integer(1))},
            output=b.emit(b.symbol_value("b")),
        )
        upstream = b.finish(accept=b.boolean(True))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",)))
        downstream = b.finish()
    source = upstream.compose(downstream)
    encoded = Compiler().lower(source, to=EncodedIR)
    with pytest.raises(Undefined):
        upstream.transduce(("a", "a"))
    stream = source.stream()
    for run in (
        lambda: reference().run(source.ir, (0, 0), Evaluation()),
        lambda: transduce(encoded, (0, 0)),
        lambda: source.transduce(("a", "a")),
        lambda: stream.feed(("a", "a"), final=True),
    ):
        with pytest.raises(Undefined) as failed:
            run()
        assert failed.value.diagnostic.code == "field-domain"
    assert stream.closed and stream.pending_size == 0


@pytest.mark.parametrize("terminal", (False, True))
def test_composition_grouping_preserves_upstream_undefined_results(terminal: bool) -> None:
    from naughtynodes.encoded.serialization import dumps, loads
    from naughtynodes.machine.words import kernels as reference
    from naughtynodes.models import RegisterTransducer

    domain = FiniteSymbols[str](("a", "b"))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("a", "a") if terminal else ()))
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(() if terminal else ("a", "a")))
        expand = b.finish()
    with RegisterTransducer.builder(input_domain=domain, fields=("remaining",)) as b:
        q = b.state()
        b.set_initial(q, values=(1,))
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.boolean(True),
            updates={"remaining": b.subtract(b.field("remaining"), b.integer(1))},
            output=b.emit(b.symbol_value("b")),
        )
        middle = b.finish(accept=b.boolean(True))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(source=q, target=q, input=b.symbol("a"), output=b.word(("a",)))
        reject = b.finish()
    with pytest.raises(Undefined):
        middle.compose(reject).transduce(("a", "a"))
    for source in (
        automata.compose(expand, middle.compose(reject)),
        automata.compose(automata.compose(expand, middle), reject),
    ):
        encoded = Compiler().lower(source, to=EncodedIR)
        restored = loads(dumps(encoded))
        stream = source.stream()
        for run in (
            lambda: source.transduce(("a",)),
            lambda: reference().run(source.ir, (0,), Evaluation()),
            lambda: transduce(encoded, (0,)),
            lambda: transduce(restored, (0,)),
            lambda: stream.feed(("a",), final=True),
        ):
            with pytest.raises(Undefined) as failed:
                run()
            assert failed.value.diagnostic.code == "field-domain"
        assert stream.closed and stream.pending_size == 0


def test_native_cursor_owns_its_program_and_failure_closes_and_accounts_for_work() -> None:
    from naughtynodes._native import Limits, ValueOutputCursor, resource_usage
    from naughtynodes._native import ResourceLimit as NativeResourceLimit
    from naughtynodes.encoded.value_output import ValueLayout
    from naughtynodes.foundation.native import from_integer, to_integer

    source = delayed(IntegerSymbols(), 0)
    body = Evaluation().snapshot(Compiler().lower(source, to=EncodedIR)).body
    assert isinstance(body.data, ValueLayout)
    cursor = ValueOutputCursor(body.data.table)
    assert cursor.initial_usage.bytes > 0
    del body, source
    value = to_integer(123, Evaluation())
    assert cursor.step(value).output == []
    result = cursor.finish()
    assert result.output is not None and tuple(from_integer(v) for v in result.output) == (123,)
    assert cursor.closed
    with pytest.raises(ValueError, match="closed"):
        cursor.step(value)
    body = Evaluation().snapshot(Compiler().lower(delayed(IntegerSymbols(), 0), to=EncodedIR)).body
    assert isinstance(body.data, ValueLayout)
    cursor = ValueOutputCursor(body.data.table)
    with pytest.raises(NativeResourceLimit) as failed:
        cursor.step(value, Limits(bytes=0))
    assert resource_usage(failed.value).operations > 0 and cursor.closed
    cursor.close()
