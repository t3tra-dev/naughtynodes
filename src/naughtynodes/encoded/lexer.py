"""Native maximal-munch layout and stage-local tokenization kernel."""

from naughtynodes._native import LexerStream, LexerTable
from naughtynodes.algorithms import Kernel, Kernels, StreamKernel
from naughtynodes.encoded.repr import STAGE, EncodedBody, LayoutBinding
from naughtynodes.encoded.serialization import ArtifactContext, Codec, array_values, index_value, object_fields
from naughtynodes.foundation import DefinitionKey, Evaluation, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.native import charge, limits, native_errors, validate_word
from naughtynodes.foundation.storage import Ownership, Resident, StorageContract
from naughtynodes.semantics.lexical import TOKENIZATION_RESULT, Token, Tokenization, lexer_schema
from naughtynodes.semantics.words import INDEX_WORD_INPUT
from naughtynodes.transition import MachineSchema

LAYOUT = DefinitionKey("naughtynodes.encoded", "maximal-munch-csr")
TOKENIZE = DefinitionKey("naughtynodes.encoded", "tokenize")


def _validate(binding: LayoutBinding, table: LexerTable) -> None:
    schema, names = binding
    values = None if names is None else names.context.domain_values(names)
    if (
        len(schema.output.parameters) != 1
        or schema != lexer_schema(schema.input, schema.output.parameters[0])
        or table.context_id != schema.input.context.identity
        or table.domain_id != schema.input.identity
        or names is None
        or names.context is not schema.input.context
        or values is None
        or len(values) != table.rule_count
        or any(type(name) is not str or not name for name in values)
        or schema.input.context.domain_values(schema.output.parameters[0])
        != tuple(name for name, skip in zip(values, table.skips, strict=True) if not skip)
    ):
        raise ContractError("Lexer storage requires matching domain, rules, and token semantics.")


STORAGE = StorageContract(
    LAYOUT,
    LexerTable,
    _validate,
    lambda table: (Resident(("native", table.identity), table.state_count, table.transition_count, table.byte_count),),
    Ownership.SHARED_NATIVE,
)


def kernels() -> Kernels[EncodedBody, tuple[int, ...], Tokenization]:
    registry = Kernels[EncodedBody, tuple[int, ...], Tokenization](
        TOKENIZE, STAGE, result=TOKENIZATION_RESULT, inputs=INDEX_WORD_INPUT
    )

    def run(snapshot: Snapshot[EncodedBody], word: tuple[int, ...], evaluation: Evaluation) -> Tokenization:
        table, domain = snapshot.body.data, snapshot.body.output_symbols
        assert isinstance(table, LexerTable) and domain is not None
        names = snapshot.context.domain_values(domain)
        assert names is not None
        validate_word(word, evaluation)
        with native_errors(evaluation):
            result = table.run(word, limits(evaluation))
        charge(evaluation, result.usage)
        evaluation.consume(operations=len(result.tokens), bytes=32 + 40 * len(result.tokens))
        return Tokenization(tuple(Token(str(names[t.rule]), t.begin, t.end) for t in result.tokens), result.failure)

    registry.register(
        Kernel(
            DefinitionKey("naughtynodes.native", "maximal-munch"),
            lambda snapshot: snapshot.body.layout == LAYOUT and snapshot.body.storage.contract is STORAGE,
            run,
            stream=StreamKernel(lambda snapshot, evaluation: Stream(snapshot, evaluation)),
        )
    )
    return registry


class Stream:
    """One execution continuation; all feeds and materialization share a request."""

    def __init__(self, source: Snapshot[EncodedBody], evaluation: Evaluation) -> None:
        if source.body.layout != LAYOUT:
            raise ContractError("Streaming tokenization requires the maximal-munch layout.")
        self.source = source
        self.evaluation = evaluation
        self._native: LexerStream | None = None
        self._names: tuple[object, ...] = ()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def pending_size(self) -> int:
        return 0 if self._native is None else self._native.pending_size

    @property
    def position(self) -> int:
        return 0 if self._native is None else self._native.position

    def close(self) -> None:
        self._closed = True
        self._native = None

    def feed(self, value: tuple[int, ...], *, final: bool = False) -> Tokenization:
        if self._closed:
            raise ContractError("Lexer stream is closed.")
        try:
            if self._native is None:
                body = self.source.body
                assert isinstance(body.data, LexerTable) and body.output_symbols is not None
                names = self.source.context.domain_values(body.output_symbols)
                assert names is not None
                self._names = names
                self.evaluation.consume(operations=1, bytes=64)
                self._native = LexerStream(body.data)
            validate_word(value, self.evaluation, offset=self._native.position + self._native.pending_size)
            with native_errors(self.evaluation):
                result = self._native.feed(value, final, limits(self.evaluation))
            charge(self.evaluation, result.usage)
            self._closed = self._native.closed
            self.evaluation.consume(operations=len(result.tokens), bytes=32 + 40 * len(result.tokens))
            return Tokenization(
                tuple(Token(str(self._names[t.rule]), t.begin, t.end) for t in result.tokens), result.failure
            )
        except Exception:
            self.close()
            raise


def _schema(domain: Type[object], names: Type[object] | None, model: object, archive: ArtifactContext) -> MachineSchema:
    if names is None:
        raise ContractError("Lexer artifacts require rule names.")
    record = object_fields(model, {"kinds"})
    return lexer_schema(domain, archive.decode_domain(record["kinds"]))


def _encode(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    table = body.data
    if body.storage.contract is not STORAGE or not isinstance(table, LexerTable):
        raise ContractError("Lexer codec requires its checked native storage.")
    archive.evaluation.consume(
        operations=table.state_count + table.transition_count + table.rule_count, bytes=2 * table.byte_count
    )
    return {
        "offsets": table.offsets,
        "inputs": table.inputs,
        "targets": table.targets,
        "accepting": table.accepting,
        "skip": table.skips,
    }


def _decode(binding: LayoutBinding, raw: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, _ = binding
    record = object_fields(raw, {"offsets", "inputs", "targets", "accepting", "skip"})

    def read(name: str, bound: int = (1 << 32) - 1) -> list[int]:
        result: list[int] = []
        for value in array_values(record[name]):
            evaluation.consume(operations=1, bytes=8)
            result.append(index_value(value, bound))
        return result

    offsets = read("offsets", (1 << 64) - 1)
    inputs, targets, accepting, skip = read("inputs"), read("targets"), read("accepting"), read("skip", 1)
    if len(accepting) >= 1 << 32 or len(skip) >= 1 << 32:
        raise ContractError("Lexer artifact exceeds native control or rule capacity.")
    evaluation.consume(operations=len(offsets) + len(inputs) + len(targets) + len(accepting) + 2 * len(skip))
    evaluation.ensure_available(
        states=len(accepting),
        transitions=len(targets),
        bytes=LexerTable.storage_size(len(accepting), len(targets), len(skip)),
    )
    table = LexerTable(schema.input.context.native, schema.input.identity, offsets, inputs, targets, accepting, skip)
    return EncodedBody(STORAGE.publish(binding, table, trusted_native=True))


CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "maximal-munch-csr"),
    LAYOUT,
    _schema,
    _encode,
    _decode,
    describe=lambda body, archive: {"kinds": archive.encode_domain(body.schema.output.parameters[0])},
)
