"""Public token kinds survive execution, correspondence and artifact boundaries."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.lexer import kernels as encoded_kernels
from naughtynodes.encoded.serialization import dumps, loads
from naughtynodes.execution import Execution
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.semantics import Correspondence
from naughtynodes.lexical import STAGE, LexicalBody, LexicalIR
from naughtynodes.models import CaptureMatcher, Lexer
from naughtynodes.planning import Planner
from naughtynodes.semantics.lexical import TOKENIZATION, TOKENIZATION_RESULT, Token, Tokenization, tokenization_type
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.standard import tokenization


def lexer(runtime: Execution[tuple[int, ...], Tokenization] | None = None) -> Lexer[str]:
    with Lexer.builder(input_domain=FiniteSymbols[str](tuple("a x")), runtime=runtime) as b:
        b.rule("word", ("a", "aa"))
        b.rule("space", (" ",), skip=True)
        return b.finish()


@pytest.mark.parametrize("kind", ("foreign", "space"))
def test_unregistered_or_skipped_tokens_never_reach_capture_annotation(kind: str) -> None:
    registry = Kernels[LexicalBody, tuple[int, ...], Tokenization](
        DefinitionKey("tests.tokens", "query"), STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )
    registry.register(
        Kernel(
            DefinitionKey("tests.tokens", "invalid"),
            lambda _: True,
            lambda _s, word, _e: Tokenization((Token(kind, 0, len(word)),)),
        )
    )
    runtime = Execution[tuple[int, ...], Tokenization](
        TOKENIZATION, Planner(), inputs=INDEX_WORD_INPUT, result=TOKENIZATION_RESULT.definition
    )
    runtime.register(DefinitionKey("tests.tokens", "query"), LexicalIR, registry)
    source = lexer(runtime)
    with CaptureMatcher.builder(input_domain=source.input_domain, groups=()) as b:
        q = b.state()
        b.set_initial(q)
        capture = b.finish()
    for run in (source.tokenize, source.with_captures({"word": capture}).tokenize):
        with pytest.raises(ContractError, match="token domain"):
            run("a")
    assert not capture.ir.reference.cached


@dataclass
class ForeignTokens:
    closed: bool = False
    position: int = 0
    pending_size: int = 0

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> Tokenization:
        self.position += len(value)
        return Tokenization((Token("foreign", 0, self.position),))

    def close(self) -> None:
        self.closed = True


def test_encoded_streams_and_result_correspondences_check_the_public_domain() -> None:
    source = lexer()
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    registry = encoded_kernels()
    inner = ForeignTokens()
    registry.register(
        Kernel(
            DefinitionKey("tests.tokens", "stream"),
            lambda _: True,
            lambda _s, _a, _e: Tokenization((Token("foreign", 0, 1),)),
            priority=100,
            stream=StreamKernel(lambda _s, _e: inner),
        )
    )
    with pytest.raises(ContractError, match="token domain"):
        registry.run(encoded, (0,), Evaluation())
    stream = registry.select_stream(encoded, Evaluation())()
    with pytest.raises(ContractError, match="token domain"):
        stream.feed((0,))
    assert stream.closed and inner.closed and stream.position == 0
    origin = source.ir.observation
    assert origin is not None
    other = FiniteSymbols(("renamed",), context=source.ir.context).type
    renamed = tokenization_type(other)
    invalid = Correspondence(
        DefinitionKey("tests.tokens", "invalid-observer"),
        renamed,
        origin.result,
        lambda _v, _p, _e: Tokenization((Token("foreign", 0, 1),)),
        result=TOKENIZATION_RESULT,
        accepts=TOKENIZATION_RESULT.definition,
    )
    with pytest.raises(ContractError, match="token domain"):
        invalid.apply(Tokenization((Token("renamed", 0, 1),)), None, Evaluation())
    rename = Correspondence(
        DefinitionKey("tests.tokens", "rename"),
        origin.result,
        renamed,
        lambda _v, _p, _e: Tokenization((Token("renamed", 0, 1),)),
        result=TOKENIZATION_RESULT,
        accepts=TOKENIZATION_RESULT.definition,
    )
    assert rename.apply(source.tokenize("a"), None, Evaluation()) == Tokenization((Token("renamed", 0, 1),))


def test_lexer_artifacts_preserve_names_skips_failure_and_stream_validation(tmp_path: Path) -> None:
    source = lexer()
    encoded = Compiler().lower(source.ir, to=EncodedIR)
    data = dumps(encoded)
    imported = loads(data)
    assert dumps(imported) == data
    assert imported.context.domain_values(imported.schema.output.parameters[0]) == ("word",)
    expected = source.tokenize("aa a x")
    query = tokenization().plan(imported)
    assert query.run((0, 0, 1, 0, 1, 2), Evaluation()) == expected
    stream = tokenization().stream(imported, Evaluation())
    first, last = stream.feed((0,)), stream.feed((0, 1, 0, 1, 2), final=True)
    assert isinstance(first, Tokenization) and isinstance(last, Tokenization)
    assert Tokenization((*first.tokens, *last.tokens), last.failure) == expected
    path = tmp_path / "lexer.json"
    path.write_bytes(data)
    script = (
        "import sys; from naughtynodes.encoded.serialization import load; "
        "from naughtynodes.standard import tokenization; from naughtynodes.foundation import Evaluation; "
        "print(tokenization().plan(load(sys.argv[1])).run((0,0,1,0,1,2), Evaluation()))"
    )
    completed = subprocess.run([sys.executable, "-c", script, str(path)], check=True, capture_output=True, text=True)
    assert completed.stdout.strip() == repr(expected)
    for name in ("kind", "skip", "target"):
        damaged = json.loads(data)
        if name == "kind":
            damaged["domains"][2]["values"][0][1] = "foreign"
        elif name == "skip":
            damaged["storages"][0]["table"]["skip"][1] = 0
        else:
            damaged["storages"][0]["table"]["targets"][0] = 1000
        with pytest.raises(ContractError):
            loads(json.dumps(damaged).encode())
    limited = Evaluation(ResourceBudget(max_bytes=len(data) + 512))
    with pytest.raises(ResourceLimit):
        loads(data, evaluation=limited)
    assert limited.usage.operations > 0
