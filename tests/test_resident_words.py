"""Resident words and native output construction obey each request's byte budget."""

import pytest
from tests.test_register_transducer import delayed

from naughtynodes._native import Limits, TransducerStorage, encode_transducer, resource_usage
from naughtynodes._native import ResourceLimit as NativeResourceLimit
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lowering.from_register_output import lower
from naughtynodes.encoded.repr import EncodedBody
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ResourceLimit
from naughtynodes.machine.repr import TransducerRelation
from naughtynodes.machine.words import WORD_STEPS, NativeWords
from naughtynodes.models import FunctionalWordTransducer


def test_large_resident_terminal_words_are_accounted_and_shared_without_recharging() -> None:
    domain = FiniteSymbols[str](("a",))
    with FunctionalWordTransducer.builder(input_domain=domain, output_domain=domain) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("a",) * 100_000))
        source = b.finish()
    relation = Evaluation().snapshot(source).body.relation
    assert isinstance(relation, TransducerRelation) and isinstance(relation.storage, TransducerStorage)
    resident_bytes = sum(r.bytes for r in relation.storage.residents())
    assert resident_bytes >= 400_000
    observed = Evaluation()
    provider = WORD_STEPS.require(observed.snapshot(source))
    assert isinstance(provider, NativeWords)
    usage = observed.usage
    provider.owner.observe(observed)
    # Ownership traversal has its own small cost; the native payload is not charged again.
    assert observed.usage.states == usage.states and observed.usage.transitions == usage.transitions
    assert 0 < observed.usage.bytes - usage.bytes < 128
    traversed = observed.usage
    provider.owner.observe(observed)
    assert observed.usage == traversed
    with pytest.raises(ResourceLimit, match="bytes"):
        Evaluation(ResourceBudget(max_bytes=resident_bytes - 1)).snapshot(source)
    encoded = Compiler().lower(source, to=EncodedIR)
    body = Evaluation().snapshot(encoded).body
    measured = sum(r.bytes for r in body.storage.residents)
    assert measured >= 400_000
    request = Evaluation(ResourceBudget(max_bytes=measured + 128))
    body.storage.observe(request)
    usage = request.usage
    assert measured <= usage.bytes < measured + 128
    body.storage.observe(request)
    assert request.usage == usage
    with pytest.raises(ResourceLimit, match="bytes"):
        body.storage.observe(Evaluation(ResourceBudget(max_bytes=measured - 1)))
    with pytest.raises(NativeResourceLimit) as failed:
        encode_transducer(relation.storage, Limits(bytes=0))
    assert resource_usage(failed.value).operations > 0
    with pytest.raises(NativeResourceLimit) as failed:
        encode_transducer(relation.storage, Limits(operations=10))
    assert resource_usage(failed.value).bytes >= measured


def test_failed_snapshot_publication_keeps_completed_native_storage_charges(monkeypatch: pytest.MonkeyPatch) -> None:
    source = delayed(FiniteSymbols[str](("a",)), "a")
    encoded = lower(source.ir)
    request = Evaluation()
    completed: list[EncodedBody] = []

    def fail(_cls: type[EncodedIR], body: EncodedBody, *, evaluation: Evaluation | None = None) -> EncodedIR:
        assert evaluation is request
        completed.append(body)
        raise ResourceLimit("No room for the result snapshot's evaluation records.")

    monkeypatch.setattr(EncodedIR, "from_body", classmethod(fail))
    with pytest.raises(ResourceLimit, match="evaluation records"):
        request.snapshot(encoded)
    assert completed and not encoded.reference.cached
    residents = completed[0].storage.residents
    assert all(request.has_observed(r.identity) for r in residents)
    assert request.usage.bytes >= sum(r.bytes for r in residents) > 0
