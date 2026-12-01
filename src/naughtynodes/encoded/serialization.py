"""Host-registered layout codecs, semantic dependencies and context-independent symbols."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from naughtynodes._native import (
    AcceptorTable,
    Integer,
    RegisterTable,
    ScalarDomain,
    ScalarInstruction,
    ScalarOpcode,
    ScalarProgram,
    ValueOutputTable,
    ValueRule,
)
from naughtynodes.algebra import FiniteSymbols, IntegerSymbols
from naughtynodes.algebra.output_monoids import symbols_of
from naughtynodes.encoded.acceptor import FINITE_STORAGE, FINITE_TABLE
from naughtynodes.encoded.registers import LAYOUT as REGISTER_TABLE
from naughtynodes.encoded.registers import SELECTIONS as REGISTER_SELECTIONS
from naughtynodes.encoded.registers import STORAGE as REGISTER_STORAGE
from naughtynodes.encoded.repr import EncodedBody, EncodedIR, LayoutBinding
from naughtynodes.encoded.scalar import domain_types, field_kinds
from naughtynodes.encoded.value_output import LAYOUT as VALUE_TABLE
from naughtynodes.encoded.value_output import STORAGE as VALUE_STORAGE
from naughtynodes.encoded.value_output import ValueLayout
from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Snapshot, Type
from naughtynodes.foundation.diagnostics import ContextMismatch, ContractError, MissingImplementation
from naughtynodes.foundation.native import from_integer, to_integer
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.acceptance import acceptor_schema, register_schema
from naughtynodes.semantics.words import register_output_schema
from naughtynodes.transition import MachineSchema, Selection

FORMAT = DefinitionKey("naughtynodes", "encoded-artifact")
_MAX_INDEX = (1 << 32) - 1


def _key(key: DefinitionKey) -> tuple[str, str]:
    return key.namespace, key.name


def _definitions(schema: MachineSchema) -> list[tuple[str, str]]:
    observation = schema.observation
    assert observation is not None
    result = [
        _key(key)
        for key in (
            schema.config.definition,
            schema.input.definition,
            schema.output.definition,
            schema.selection,
            schema.terminal,
            *(key for key in (schema.aggregation, schema.output_monoid) if key is not None),
            observation.meaning,
            observation.result.definition,
        )
    ]

    pending = [schema.config, schema.input, schema.output, observation.result]
    seen: set[int] = set()
    while pending:
        type_ = pending.pop()
        if type_.identity in seen:
            continue
        seen.add(type_.identity)
        key = _key(type_.definition)
        if key not in result:
            result.append(key)
        pending.extend(reversed(type_.parameters))
    return result


@dataclass(frozen=True, slots=True)
class SymbolCodec:
    definition: DefinitionKey
    supports: Callable[[object], bool]
    encode: Callable[[object, Evaluation], object]
    decode: Callable[[object, Evaluation], Hashable]


def _encode_scalar(value: object, evaluation: Evaluation) -> object:
    if type(value) is str:
        evaluation.consume(operations=len(value) + 1, bytes=24)
        return ["text", value]
    if type(value) is int:
        evaluation.consume(operations=1 + (value.bit_length() + 31) // 32, bytes=32 + (value.bit_length() + 3) // 4)
        return ["integer", hex(value)]
    raise ContractError("Scalar symbols must be strings or integers, not Boolean flags.")


def _decode_scalar(value: object, evaluation: Evaluation) -> Hashable:
    pair = array_values(value)
    if len(pair) != 2 or type(pair[1]) is not str:
        raise ContractError("Invalid scalar symbol encoding.")
    tag, text = pair
    assert isinstance(text, str)
    evaluation.consume(operations=len(text) + 1, bytes=32 + len(text))
    if tag == "text":
        return text
    if tag == "integer":
        try:
            number = int(text, 16)
        except ValueError as error:
            raise ContractError("Invalid integer symbol.") from error
        if hex(number) != text:
            raise ContractError("Integer symbols require canonical hexadecimal encoding.")
        return number
    raise ContractError("Unknown scalar symbol tag.")


SCALAR_SYMBOLS = SymbolCodec(
    DefinitionKey("naughtynodes.symbol-codec", "scalar"),
    lambda value: type(value) in (str, int),
    _encode_scalar,
    _decode_scalar,
)


@dataclass(frozen=True, slots=True)
class Codec:
    """Registration authorizes code explicitly; artifact data never imports a module."""

    definition: DefinitionKey
    layout: DefinitionKey
    schema: Callable[[Type[object], Type[object] | None, object, ArtifactContext], MachineSchema]
    encode: Callable[[EncodedBody, ArtifactContext], dict[str, object]]
    decode: Callable[[LayoutBinding, object, ArtifactContext], EncodedBody]
    requires: tuple[DefinitionKey, ...] = ()
    describe: Callable[[EncodedBody, ArtifactContext], object] = lambda _body, _evaluation: {}
    check_model: Callable[[EncodedBody, object, ArtifactContext], bool] | None = None
    children: Callable[[EncodedBody, ArtifactContext], Iterable[EncodedBody]] = lambda _body, _archive: ()

    def __post_init__(self) -> None:
        if type(self.requires) is not tuple or len(set(self.requires)) != len(self.requires):
            raise ContractError("Codec dependencies must be an immutable sequence of distinct definitions.")


class Codecs:
    def __init__(self) -> None:
        self._layouts: dict[DefinitionKey, Codec] = {}
        self._symbols: dict[DefinitionKey, SymbolCodec] = {SCALAR_SYMBOLS.definition: SCALAR_SYMBOLS}

    def register(self, codec: Codec) -> None:
        if codec.layout in self._layouts or any(c.definition == codec.definition for c in self._layouts.values()):
            raise ContractError("A layout or codec definition is already registered.")
        self._layouts[codec.layout] = codec

    def require(self, layout: DefinitionKey) -> Codec:
        codec = self._layouts.get(layout)
        if codec is None:
            raise MissingImplementation(f"No registered artifact codec for layout {layout}.")
        return codec

    def register_symbols(self, codec: SymbolCodec) -> None:
        if codec.definition in self._symbols:
            raise ContractError("Symbol codec already registered.")
        self._symbols[codec.definition] = codec

    def encode_domain(self, domain: Type[object], evaluation: Evaluation) -> dict[str, object]:
        values = domain.context.domain_values(domain)
        if values is None:
            size = domain.context.domain_size(domain)
            if (
                size is not None
                and domain.python_type is int
                and not domain.parameters
                and domain.definition == DefinitionKey("naughtynodes", "finite-symbol")
            ):
                evaluation.consume(operations=1, bytes=48)
                return {"kind": "indices", "size": size}
            if domain.definition.namespace != "naughtynodes.integer-events":
                raise MissingImplementation("No artifact descriptor for this value domain.")
            encoding = IntegerSymbols.from_type(domain).encoding
            evaluation.consume(operations=1, bytes=48)
            return {
                "kind": "integer",
                "minimum": None if encoding.minimum is None else _encode_scalar(encoding.minimum, evaluation),
                "maximum": None if encoding.maximum is None else _encode_scalar(encoding.maximum, evaluation),
            }
        candidates: list[SymbolCodec] = []
        for codec in self._symbols.values():
            matches = True
            for value in values:
                evaluation.consume(operations=1)
                if not codec.supports(value):
                    matches = False
                    break
            if matches:
                candidates.append(codec)
        if not values:
            candidates = [SCALAR_SYMBOLS]
        if not candidates:
            raise MissingImplementation("No registered symbol codec supports this domain.")
        if len(candidates) != 1:
            raise ContractError("Ambiguous symbol codecs for this domain.")
        codec = candidates[0]
        return {
            "kind": "finite",
            "codec": list(_key(codec.definition)),
            "values": [codec.encode(value, evaluation) for value in values],
        }

    def decode_domain(
        self,
        value: object,
        context: Context,
        evaluation: Evaluation,
        binding: Type[object] | None = None,
    ) -> Type[object]:
        if binding is not None and binding.context is not context:
            raise ContextMismatch("Artifact domain binding belongs to another context.")
        if not isinstance(value, dict):
            raise ContractError("Expected a value-domain descriptor.")
        value = cast(dict[str, object], value)
        if value.get("kind") == "indices":
            record = object_fields(value, {"kind", "size"})
            size = index_value(record["size"])
            evaluation.consume(operations=1, bytes=48)
            if binding is not None:
                if (
                    binding.definition != DefinitionKey("naughtynodes", "finite-symbol")
                    or binding.parameters
                    or binding.python_type is not int
                    or context.domain_size(binding) != size
                    or context.domain_values(binding) is not None
                ):
                    raise ContractError("Bound index domain must preserve its size and opaque representation.")
                return binding
            return context.domain_type(size, int)
        if value.get("kind") == "integer":
            record = object_fields(value, {"kind", "minimum", "maximum"})
            bounds: list[int | None] = []
            for name in ("minimum", "maximum"):
                raw = record[name]
                evaluation.consume(operations=1, bytes=16)
                bound = None if raw is None else _decode_scalar(raw, evaluation)
                if bound is not None and type(bound) is not int:
                    raise ContractError("Integer value-domain bounds must be integers.")
                bounds.append(bound)
            result = IntegerSymbols(minimum=bounds[0], maximum=bounds[1], context=context).type
            if binding is not None and binding != result:
                raise ContractError("Bound integer domain has different value representation or bounds.")
            return result if binding is None else binding
        record = object_fields(value, {"kind", "codec", "values"})
        if record["kind"] != "finite":
            raise MissingImplementation("Unknown value-domain descriptor.")
        codec = self._symbols.get(_definition(record["codec"]))
        if codec is None:
            raise MissingImplementation("Artifact symbol codec definition is unavailable.")
        values = array_values(record["values"])
        if len(values) > _MAX_INDEX:
            raise ContractError("Artifact domain exceeds the symbol index capacity.")
        decoded: list[Hashable] = []
        for item in values:
            evaluation.consume(operations=1, bytes=8)
            symbol = codec.decode(item, evaluation)
            if not codec.supports(symbol):
                raise ContractError("Symbol codec decoded a value outside its contract.")
            require_immutable(symbol, evaluation)
            decoded.append(symbol)
        if binding is not None:
            existing = context.domain_values(binding)
            if (
                binding.definition != DefinitionKey("naughtynodes", "finite-symbol")
                or binding.parameters
                or existing is None
                or len(existing) != len(decoded)
                or context.domain_size(binding) != len(decoded)
                or binding.python_type is not (type(decoded[0]) if decoded else None)
            ):
                raise ContractError("Bound finite domain has a different value representation.")
            for index, actual in enumerate(decoded):
                evaluation.consume(operations=1, bytes=16)
                if context.domain_index(binding, actual) != index:
                    raise ContractError("Bound finite domain must preserve distinct symbols and their exact order.")
            return binding
        return FiniteSymbols(decoded, context=context).type


class ArtifactContext:
    """One flat artifact DAG, with request-local identities and completed child references.

    Codecs declare child storage through ``children`` and resolve only those children.
    The common traversal owns ordering, sharing, cycle detection and traversal costs.
    """

    def __init__(self, codecs: Codecs, evaluation: Evaluation, context: Context) -> None:
        self.codecs, self.evaluation, self.context = codecs, evaluation, context
        self._domains: list[Type[object]] = []
        self._domain_ids: dict[Type[object], int] = {}
        self._domain_records: list[dict[str, object]] = []
        self._bodies: list[EncodedBody] = []
        self._snapshots: dict[int, Snapshot[EncodedBody]] = {}
        self._body_ids: dict[object, int] = {}
        self._allowed: set[int] | None = None

    def encode_domain(self, domain: Type[object]) -> dict[str, object]:
        self.evaluation.consume(operations=1, bytes=24)
        if domain.context is not self.context:
            raise ContextMismatch("Artifact domains must belong to the storage context.")
        if domain not in self._domain_ids:
            record = self.codecs.encode_domain(domain, self.evaluation)
            self.evaluation.consume(bytes=64)
            self._domain_ids[domain] = len(self._domains)
            self._domains.append(domain)
            self._domain_records.append(record)
        return {"ref": self._domain_ids[domain]}

    def matches_domain(self, raw: object, domain: Type[object]) -> bool:
        return self.decode_domain(raw) == domain

    def decode_domain(self, raw: object) -> Type[object]:
        self.evaluation.consume(operations=1)
        index = index_value(object_fields(raw, {"ref"})["ref"])
        if index >= len(self._domains):
            raise ContractError("Domain reference has no definition.")
        return self._domains[index]

    def body(self, raw: object) -> EncodedBody:
        """Resolve a declared, completed child. Never invoke another codec recursively."""
        self.evaluation.consume(operations=1)
        index = index_value(object_fields(raw, {"ref"})["ref"])
        if index >= len(self._bodies):
            raise ContractError("Storage reference has no completed definition.")
        if self._allowed is not None and index not in self._allowed:
            raise ContractError("Codec used an undeclared child storage reference.")
        return self._bodies[index]

    def snapshot(self, raw: object) -> Snapshot[EncodedBody]:
        """One new snapshot per imported definition, shared across all parent layouts."""
        body = self.body(raw)
        key = id(body)
        if key not in self._snapshots:
            self.evaluation.consume(bytes=64)
            self._snapshots[key] = self.evaluation.snapshot(EncodedIR.from_body(body))
        return self._snapshots[key]

    def reference(self, body: EncodedBody) -> dict[str, object]:
        self.evaluation.consume(operations=1, bytes=24)
        index = self._body_ids.get(body.storage.identity)
        if index is None:
            raise ContractError("Codec referenced storage without declaring a completed child.")
        reference: dict[str, object] = {"ref": index}
        if self.body(reference).storage is not body.storage:
            raise ContractError("Artifact storage identity has inconsistent owners.")
        return reference

    def _children(self, codec: Codec, body: EncodedBody) -> list[EncodedBody]:
        result: list[EncodedBody] = []
        for child in codec.children(body, self):
            self.evaluation.consume(operations=1, bytes=16)
            if child.schema.input.context is not self.context:
                raise ContextMismatch("Child storage belongs to another context.")
            result.append(child)
        return result

    def encode(self, root: EncodedBody) -> dict[str, object]:
        request = self.evaluation
        request.consume(operations=1, bytes=64)
        pending = [(root, False)]
        active: dict[object, list[EncodedBody]] = {}
        records: list[dict[str, object]] = []
        while pending:
            body, expanded = pending.pop()
            request.consume(operations=1)
            identity = body.storage.identity
            if identity in self._body_ids:
                continue
            codec = self.codecs.require(body.layout)
            if not expanded:
                if identity in active:
                    raise ContractError("Artifact storage cannot contain a cycle.")
                request.consume(bytes=64)
                children = self._children(codec, body)
                active[identity] = children
                pending.append((body, True))
                for child in reversed(children):
                    request.consume(operations=1, bytes=16)
                    pending.append((child, False))
                continue
            children = active[identity]
            indices: list[int] = []
            for child in children:
                request.consume(operations=1, bytes=16)
                indices.append(self._body_ids[child.storage.identity])
            self._allowed = set(indices)
            request.consume(operations=1, bytes=128)
            inputs = self.encode_domain(body.schema.input)
            outputs = None if body.output_symbols is None else self.encode_domain(body.output_symbols)
            model = codec.describe(body, self)
            _json_size(model, request)
            if not (
                codec.check_model(body, model, self)
                if codec.check_model is not None
                else codec.schema(body.schema.input, body.output_symbols, model, self) == body.schema
            ):
                raise ContractError("Codec does not preserve the payload's full observation schema.")
            record: dict[str, object] = {
                "codec": _key(codec.definition),
                "layout": _key(body.layout),
                "definitions": [*_definitions(body.schema), *(_key(key) for key in codec.requires)],
                "children": indices,
                "model": model,
                "symbols": inputs,
                "output_symbols": outputs,
                "table": codec.encode(body, self),
            }
            self._body_ids[identity] = len(self._bodies)
            self._bodies.append(body)
            records.append(record)
            del active[identity]
        self._allowed = None
        return {
            "format": _key(FORMAT),
            "domains": self._domain_records,
            "storages": records,
            "root": self.reference(root),
        }

    def decode(self, raw: object, domains: Mapping[int, Type[object]]) -> EncodedBody:
        request = self.evaluation
        record = object_fields(raw, {"format", "domains", "storages", "root"})
        if _definition(record["format"]) != FORMAT:
            raise MissingImplementation("Unsupported artifact format.")
        domain_records = array_values(record["domains"])
        for index, binding in domains.items():
            request.consume(operations=1)
            if index_value(index) >= len(domain_records):
                raise ContractError("Domain binding has no artifact definition.")
            if binding.context is not self.context:
                raise ContextMismatch("Artifact domain binding belongs to another context.")
        for index, descriptor in enumerate(domain_records):
            request.consume(operations=1, bytes=64)
            domain = self.codecs.decode_domain(descriptor, self.context, request, domains.get(index))
            self._domains.append(domain)
        for raw_body in array_values(record["storages"]):
            request.consume(operations=1, bytes=128)
            fields = object_fields(
                raw_body, {"codec", "layout", "definitions", "children", "model", "symbols", "output_symbols", "table"}
            )
            self._allowed = None
            children: list[EncodedBody] = []
            allowed: set[int] = set()
            for raw_index in array_values(fields["children"]):
                request.consume(operations=1, bytes=16)
                index = index_value(raw_index)
                children.append(self.body({"ref": index}))
                allowed.add(index)
            self._allowed = allowed
            codec = self.codecs.require(_definition(fields["layout"]))
            if _definition(fields["codec"]) != codec.definition:
                raise MissingImplementation("Artifact codec definition is unavailable.")
            input_domain = self.decode_domain(fields["symbols"])
            output_domain = None if fields["output_symbols"] is None else self.decode_domain(fields["output_symbols"])
            schema = codec.schema(input_domain, output_domain, fields["model"], self)
            required = [*_definitions(schema), *(_key(key) for key in codec.requires)]
            if fields["definitions"] != [list(key) for key in required]:
                raise MissingImplementation("Artifact semantic definitions are unavailable.")
            try:
                body = codec.decode((schema, output_domain), fields["table"], self)
            except ValueError as error:
                raise ContractError(f"Invalid layout artifact: {error}") from error
            if body.layout != codec.layout or body.schema != schema or body.output_symbols != output_domain:
                raise ContractError("Codec returned a layout or observation outside its declared contract.")
            actual = self._children(codec, body)
            if len(actual) != len(children) or any(
                a.storage is not b.storage for a, b in zip(actual, children, strict=True)
            ):
                raise ContractError("Codec reconstructed different child storage dependencies.")
            body.storage.observe(request)
            self._bodies.append(body)
        self._allowed = None
        return self.body(record["root"])


def dumps(
    source: EncodedIR,
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    codecs: Codecs | None = None,
) -> bytes:
    evaluation = Evaluation.request(budget, evaluation)
    body = evaluation.snapshot(source).body
    registry = default_codecs() if codecs is None else codecs
    record = ArtifactContext(registry, evaluation, source.context).encode(body)
    size = _json_size(record, evaluation)
    # Both the escaped ASCII string and the returned bytes are new allocations.
    # Reserve them before the encoder can expand a single large symbol or shared payload.
    evaluation.consume(operations=2 * size, bytes=2 * size)
    try:
        data = json.dumps(record, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False).encode(
            "ascii"
        )
    except (ValueError, RecursionError) as error:
        raise ContractError(f"Codec did not produce a serializable payload: {error}") from error
    return data


def object_fields(value: object, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ContractError("Artifact must contain JSON objects.")
    result = cast(dict[str, object], value)
    if set(result) != keys:
        raise ContractError("Artifact fields do not match the format contract.")
    return result


def array_values(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ContractError("Artifact field must be an array.")
    return cast(list[object], value)


def index_value(value: object, bound: int = _MAX_INDEX) -> int:
    if type(value) is not int or not 0 <= value <= bound:
        raise ContractError("Artifact contains an invalid integer index or flag.")
    return value


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise ContractError("Artifact contains duplicate JSON keys.")
        result[name] = value
    return result


def _definition(value: object) -> DefinitionKey:
    parts = array_values(value)
    if len(parts) != 2 or any(type(part) is not str for part in parts):
        raise ContractError("Invalid artifact definition identifier.")
    namespace, name = cast(list[str], parts)
    return DefinitionKey(namespace, name)


def _json_size(value: object, evaluation: Evaluation) -> int:
    """Validate finite JSON and measure its compact ASCII encoding without expanding shared data."""
    evaluation.consume(bytes=64)
    pending: list[tuple[object, bool]] = [(value, False)]
    active: set[int] = set()
    sizes: dict[int, int] = {}
    while pending:
        item, expanded = pending.pop()
        evaluation.consume(operations=1)
        identity = id(item)
        if identity in sizes:
            continue
        size = 0
        if expanded:
            active.remove(identity)
            if isinstance(item, dict):
                items = cast(dict[str, object], item)
                size = 2 + max(0, len(items) - 1) + len(items)  # Braces, commas and colons.
                for key, child in items.items():
                    evaluation.consume(operations=1)
                    size += sizes[id(key)] + sizes[id(child)]
            else:
                elements = cast(tuple[object, ...] | list[object], item)
                size = 2 + max(0, len(elements) - 1)
                for child in elements:
                    evaluation.consume(operations=1)
                    size += sizes[id(child)]
        elif item is None:
            size = 4
        elif type(item) is bool:
            size = 4 if item else 5
        elif type(item) is str:
            size = 2
            for char in item:
                evaluation.consume(operations=1)
                if char in '\\"\b\f\n\r\t':
                    size += 2
                elif 0x20 <= ord(char) <= 0x7E:
                    size += 1
                else:
                    size += 6 if ord(char) <= 0xFFFF else 12
        elif type(item) is int:
            # Decimal formatting itself needs budgeted work and a temporary string.
            bits = item.bit_length()
            digits = 1 + (bits * 30103 + 99999) // 100000 + (item < 0)
            evaluation.consume(operations=max(1, (bits + 31) // 32) ** 2, bytes=digits)
            try:
                size = len(str(item))
            except ValueError as error:
                raise ContractError(f"Codec integer cannot be encoded as JSON: {error}") from error
        elif type(item) is float and isfinite(item):
            evaluation.consume(operations=1, bytes=32)
            size = len(repr(item))
        elif type(item) in (dict, tuple, list):
            if identity in active:
                raise ContractError("Codec payload contains a cycle.")
            evaluation.consume(bytes=32)
            active.add(identity)
            pending.append((item, True))
            if isinstance(item, dict):
                for key, child in cast(dict[object, object], item).items():
                    evaluation.consume(operations=1, bytes=32)
                    if type(key) is not str:
                        raise ContractError("Codec JSON object keys must be strings.")
                    pending.extend(((key, False), (child, False)))
            else:
                for child in cast(tuple[object, ...] | list[object], item):
                    evaluation.consume(operations=1, bytes=16)
                    pending.append((child, False))
            continue
        else:
            raise ContractError("Codec payload contains a value outside finite JSON data.")
        evaluation.consume(bytes=32)
        sizes[identity] = size
    return sizes[id(value)]


def loads(
    data: bytes,
    *,
    context: Context | None = None,
    domains: Mapping[int, Type[object]] | None = None,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    codecs: Codecs | None = None,
) -> EncodedIR:
    """Import a DAG; domain indices may explicitly bind to validated existing host domains."""
    evaluation = Evaluation.request(budget, evaluation)
    evaluation.consume(bytes=len(data), operations=len(data))
    try:
        decoded: object = json.loads(data, object_pairs_hook=_unique)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ContractError(f"Invalid encoded artifact: {error}") from error
    _json_size(decoded, evaluation)
    registry = default_codecs() if codecs is None else codecs
    bindings: Mapping[int, Type[object]] = {} if domains is None else domains
    owner = context
    for binding in bindings.values():
        evaluation.consume(operations=1)
        if not isinstance(cast(object, binding), Type):
            raise ContractError("An artifact domain binding must be a semantic Type.")
        if owner is None:
            owner = binding.context
        elif binding.context is not owner:
            raise ContextMismatch("Artifact domain bindings must belong to the import context.")
    archive = ArtifactContext(registry, evaluation, Context() if owner is None else owner)
    return EncodedIR.from_body(archive.decode(decoded, bindings))


def _finite_schema(
    domain: Type[object], output: Type[object] | None, model: object, _archive: ArtifactContext
) -> MachineSchema:
    object_fields(model, set())
    if output is not None:
        raise ContractError("Finite Boolean artifacts do not have an output symbol domain.")
    return acceptor_schema(domain)


def _encode_csr(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    table = body.data
    if not isinstance(table, AcceptorTable):
        raise ContractError("CSR codec requires finite native storage.")
    evaluation.consume(operations=table.state_count + table.transition_count)
    return {
        "initial": table.initial,
        "offsets": table.offsets,
        "targets": table.targets,
        "inputs": table.inputs,
        "finals": table.finals,
    }


def _decode_csr(binding: LayoutBinding, value: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, _ = binding
    domain = schema.input
    payload = object_fields(value, {"initial", "offsets", "targets", "inputs", "finals"})
    offsets, targets, inputs, finals = (
        array_values(payload[key]) for key in ("offsets", "targets", "inputs", "finals")
    )
    if max(len(targets), len(finals)) > _MAX_INDEX:
        raise ContractError("Artifact exceeds the layout's index capacity.")
    evaluation.ensure_available(
        states=len(finals), transitions=len(targets), bytes=AcceptorTable.storage_size(len(finals), len(targets))
    )
    evaluation.consume(operations=len(offsets) + len(targets) + len(inputs) + len(finals))
    try:
        table = AcceptorTable.from_arrays(
            domain.context.native,
            domain.identity,
            index_value(payload["initial"]),
            [index_value(value, len(targets)) for value in offsets],
            [index_value(value) for value in targets],
            [index_value(value) for value in inputs],
            [index_value(value, 1) for value in finals],
        )
    except ValueError as error:
        raise ContractError(f"Invalid finite CSR artifact: {error}") from error
    return EncodedBody(FINITE_STORAGE.publish((schema, None), table, trusted_native=True))


CSR_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "finite-csr"), FINITE_TABLE, _finite_schema, _encode_csr, _decode_csr
)


def _config_model(
    domain: Type[object],
    output: Type[object] | None,
    model: object,
    archive: ArtifactContext,
    existing: tuple[Type[object], ...] | None = None,
) -> tuple[tuple[Type[object], ...], Selection]:
    evaluation = archive.evaluation
    description = object_fields(model, {"fields", "selection", "domains"})
    fields = array_values(description["fields"])
    records = array_values(description["domains"])
    if len(fields) > _MAX_INDEX or not records or records[0] != "input":
        raise ContractError("Scalar config models require declared field domains.")
    selection = description["selection"]
    if type(selection) is not str or selection not in Selection.__members__:
        raise ContractError("Unknown register selection semantics.")
    domains: list[Type[object]] = []
    for index, item in enumerate(records):
        evaluation.consume(operations=1, bytes=32)
        if item == "input":
            type_ = domain
        elif item == "output" and output is not None:
            type_ = output
        else:
            if existing is not None:
                if index >= len(existing) or not archive.matches_domain(item, existing[index]):
                    raise ContractError("Scalar model rebinds a field to a different value domain.")
                type_ = existing[index]
            else:
                type_ = archive.decode_domain(item)
        if type_ in domains:
            raise ContractError("Scalar domain bindings must be distinct.")
        domains.append(type_)
    natural = domain.context.intern_type(DefinitionKey("naughtynodes", "natural-register"), int)
    boolean = domain.context.intern_type(DefinitionKey("naughtynodes", "boolean"), bool)
    types = (natural, boolean, *domains)
    evaluation.consume(operations=len(fields), bytes=8 * len(fields))
    field_types = tuple(types[index_value(k, len(types) - 1)] for k in fields)
    canonical = tuple(
        dict.fromkeys(
            (domain,)
            + tuple(t for t in field_types if t not in (natural, boolean))
            + (() if output is None else (output,))
        )
    )
    if tuple(domains) != canonical:
        raise ContractError("Scalar bindings must follow input, first field use, and output without unused domains.")
    return field_types, Selection[selection]


def _register_schema(
    domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext
) -> MachineSchema:
    if output is not None:
        raise ContractError("Register acceptance requires a language observation.")
    fields, selection = _config_model(domain, output, model, archive)
    return register_schema(domain, len(fields), selection, fields=fields)


def _describe_config(
    schema: MachineSchema, selection: Selection, archive: ArtifactContext, output: Type[object] | None = None
) -> dict[str, object]:
    evaluation = archive.evaluation
    evaluation.consume(operations=len(schema.config.parameters), bytes=8 * len(schema.config.parameters))
    domains = domain_types(schema, output)
    records: list[object] = []
    for type_ in domains:
        if type_ == schema.input:
            records.append("input")
        elif type_ == output:
            records.append("output")
        else:
            records.append(archive.encode_domain(type_))
    return {"fields": list(field_kinds(schema, domains)), "selection": selection.name, "domains": records}


def _check_config_model(body: EncodedBody, model: object, archive: ArtifactContext) -> bool:
    fields, selection = _config_model(
        body.schema.input, body.output_symbols, model, archive, domain_types(body.schema, body.output_symbols)
    )
    expected = (
        register_schema(body.schema.input, len(fields), selection, fields=fields)
        if body.output_symbols is None
        else register_output_schema(body.schema.input, fields, selection, body.output_symbols)
    )
    return expected == body.schema


def _describe_registers(body: EncodedBody, archive: ArtifactContext) -> object:
    table = body.data
    if not isinstance(table, RegisterTable):
        raise ContractError("Register codec requires native field-program storage.")
    selection = next(key for key, value in REGISTER_SELECTIONS.items() if value == table.selection)
    return _describe_config(body.schema, selection, archive)


def _encode_integer(value: Integer, evaluation: Evaluation) -> str:
    limbs = len(value.limbs)
    evaluation.consume(operations=limbs + 1, bytes=32 + 12 * limbs)
    return hex(from_integer(value))


def _decode_integer(raw: object, evaluation: Evaluation) -> Integer:
    if type(raw) is not str:
        raise ContractError("Scalar literals require hexadecimal strings.")
    evaluation.consume(operations=len(raw) + 1, bytes=32 + len(raw))
    try:
        value = int(raw, 16)
    except ValueError as error:
        raise ContractError("Invalid scalar integer literal.") from error
    if hex(value) != raw:
        raise ContractError("Scalar literals require canonical hexadecimal strings.")
    return to_integer(value, evaluation)


def _encode_program(program: ScalarProgram, evaluation: Evaluation) -> list[list[object]]:
    result: list[list[object]] = []
    for op in program.instructions:
        evaluation.consume(operations=1, bytes=64)
        result.append([op.opcode.name, op.first, op.second, _encode_integer(op.literal, evaluation)])
    return result


def _decode_program(schema: MachineSchema, raw: object, evaluation: Evaluation) -> tuple[ScalarProgram, int]:
    program = array_values(raw)
    if len(program) > _MAX_INDEX:
        raise ContractError("Scalar program exceeds instruction capacity.")
    integer_bytes = 0
    instructions: list[ScalarInstruction] = []
    for entry in program:
        evaluation.consume(operations=1, bytes=64)
        parts = array_values(entry)
        if len(parts) != 4 or type(parts[0]) is not str or parts[0] not in ScalarOpcode.__members__:
            raise ContractError("Invalid scalar instruction definition.")
        literal = _decode_integer(parts[3], evaluation)
        integer_bytes += 4 * len(literal.limbs)
        instructions.append(
            ScalarInstruction(ScalarOpcode.__members__[parts[0]], index_value(parts[1]), index_value(parts[2]), literal)
        )
    output = (
        symbols_of(schema.output) if schema.terminal == DefinitionKey("naughtynodes", "register-final-output") else None
    )
    domains = domain_types(schema, output)
    encoded: list[ScalarDomain] = []
    for type_ in domains:
        size = type_.context.domain_size(type_)
        if size is not None:
            low, high = 0, size - 1
        elif type_.definition.namespace == "naughtynodes.integer-events":
            encoding = IntegerSymbols.from_type(type_).encoding
            low, high = encoding.minimum, encoding.maximum
        else:
            raise MissingImplementation("Scalar artifacts require a declared value representation.")
        minimum = None if low is None else to_integer(low, evaluation)
        maximum = None if high is None else to_integer(high, evaluation)
        integer_bytes += 64 + sum(4 * len(v.limbs) for v in (minimum, maximum) if v is not None)
        encoded.append(ScalarDomain(minimum, maximum))
    kinds = field_kinds(schema, domains)
    evaluation.consume(operations=len(kinds) + len(instructions), bytes=8 * len(kinds))
    return ScalarProgram(kinds, instructions, encoded), integer_bytes


def _encode_registers(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    table = body.data
    assert isinstance(table, RegisterTable)
    evaluation.consume(
        operations=table.instruction_count + table.location_count + table.transition_count * (table.field_count + 3)
    )

    return {
        "initial": table.initial,
        "counters": [_encode_integer(v, evaluation) for v in table.counters],
        "terminal": table.terminal,
        "program": _encode_program(table.program, evaluation),
        "offsets": table.offsets,
        "targets": table.targets,
        "guards": table.guards,
        "updates": table.updates,
        "consumes": table.consumes,
        "finals": table.finals,
    }


def _decode_registers(binding: LayoutBinding, value: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, _ = binding
    payload = object_fields(
        value,
        {"initial", "counters", "terminal", "program", "offsets", "targets", "guards", "updates", "consumes", "finals"},
    )
    counters = array_values(payload["counters"])
    offsets, targets, guards, updates, consumes, finals = (
        array_values(payload[key]) for key in ("offsets", "targets", "guards", "updates", "consumes", "finals")
    )
    count = len(schema.config.parameters)
    if len(counters) != count or max(len(finals), len(targets)) > _MAX_INDEX:
        raise ContractError("Register layout dimensions do not match the model.")
    evaluation.consume(operations=sum(map(len, (offsets, targets, guards, updates, consumes, finals))))
    selection = next(
        key for key in Selection if register_schema(schema.input, count, key, fields=schema.config.parameters) == schema
    )
    initial_values = [_decode_integer(v, evaluation) for v in counters]
    program, integer_bytes = _decode_program(schema, payload["program"], evaluation)
    integer_bytes += sum(4 * len(v.limbs) for v in initial_values)
    evaluation.ensure_available(
        states=len(finals),
        transitions=len(targets),
        bytes=RegisterTable.storage_size(len(finals), len(targets), len(program.instructions), integer_bytes, count),
    )
    table = RegisterTable(
        schema.input.context.native,
        schema.input.identity,
        index_value(payload["initial"]),
        initial_values,
        REGISTER_SELECTIONS[selection],
        program,
        index_value(payload["terminal"]),
        [index_value(v, len(targets)) for v in offsets],
        [index_value(v) for v in targets],
        [index_value(v) for v in guards],
        [index_value(v) for v in updates],
        [index_value(v, 1) for v in consumes],
        [index_value(v, 1) for v in finals],
    )
    return EncodedBody(REGISTER_STORAGE.publish((schema, None), table, trusted_native=True))


REGISTER_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "register-fields"),
    REGISTER_TABLE,
    _register_schema,
    _encode_registers,
    _decode_registers,
    (DefinitionKey("naughtynodes.encoded", "scalar-program"),),
    _describe_registers,
    _check_config_model,
)


def _value_schema(
    domain: Type[object], output: Type[object] | None, model: object, archive: ArtifactContext
) -> MachineSchema:
    fields, selection = _config_model(domain, output, model, archive)
    if output is None or selection not in (Selection.UNIQUE, Selection.PRIORITY):
        raise ContractError("Value outputs require an output domain and unique or priority selection.")
    return register_output_schema(domain, fields, selection, output)


def _describe_values(body: EncodedBody, archive: ArtifactContext) -> object:
    payload = body.data
    if not isinstance(payload, ValueLayout):
        raise ContractError("Value codec requires native word-output storage.")
    selection = Selection.PRIORITY if payload.table.priority else Selection.UNIQUE
    return _describe_config(body.schema, selection, archive, body.output_symbols)


def _encode_values(body: EncodedBody, archive: ArtifactContext) -> dict[str, object]:
    evaluation = archive.evaluation
    payload = body.data
    assert isinstance(payload, ValueLayout)
    table = payload.table
    evaluation.consume(operations=table.location_count, bytes=16 * table.location_count)
    rules: list[object] = []
    for rule in table.rules:
        roots = len(rule.updates) + len(rule.emission)
        evaluation.consume(operations=1 + roots, bytes=64 + 8 * roots)
        rules.append([rule.source, rule.target, rule.guard, rule.updates, rule.emission])
    finals = table.finals
    roots = sum(len(word) for word in finals if word is not None)
    evaluation.consume(operations=roots, bytes=8 * roots)
    return {
        "initial": table.initial,
        "fields": [_encode_integer(v, evaluation) for v in table.fields],
        "terminal": table.terminal,
        "program": _encode_program(table.program, evaluation),
        "rules": rules,
        "finals": finals,
    }


def _decode_values(binding: LayoutBinding, raw: object, archive: ArtifactContext) -> EncodedBody:
    evaluation = archive.evaluation
    schema, _ = binding
    payload = object_fields(raw, {"initial", "fields", "terminal", "program", "rules", "finals"})
    fields, rules, finals = (array_values(payload[key]) for key in ("fields", "rules", "finals"))
    if len(fields) != len(schema.config.parameters) or max(len(rules), len(finals)) > _MAX_INDEX:
        raise ContractError("Value layout dimensions do not match the model.")
    initial_values = [_decode_integer(v, evaluation) for v in fields]
    program, integer_bytes = _decode_program(schema, payload["program"], evaluation)
    integer_bytes += sum(4 * len(v.limbs) for v in initial_values)
    roots = 0

    def indices(raw: object) -> list[int]:
        nonlocal roots
        values = array_values(raw)
        evaluation.consume(operations=len(values), bytes=8 * len(values))
        roots += len(values)
        return [index_value(v) for v in values]

    decoded_rules: list[ValueRule] = []
    for rule in rules:
        evaluation.consume(operations=1, bytes=64)
        parts = array_values(rule)
        if len(parts) != 5:
            raise ContractError("Value rule must declare source, target, guard, updates and emission.")
        decoded_rules.append(
            ValueRule(
                index_value(parts[0]),
                index_value(parts[1]),
                index_value(parts[2]),
                indices(parts[3]),
                indices(parts[4]),
            )
        )
    evaluation.consume(operations=len(finals), bytes=16 * len(finals))
    decoded_finals = [None if word is None else indices(word) for word in finals]
    evaluation.ensure_available(
        states=len(finals),
        transitions=len(rules),
        bytes=ValueOutputTable.storage_size(
            len(fields), len(program.instructions), len(finals), len(rules), roots, integer_bytes
        ),
    )
    table = ValueOutputTable(
        schema.input.context.native,
        schema.input.identity,
        index_value(payload["initial"]),
        initial_values,
        schema.selection == DefinitionKey("naughtynodes", "register-choice.priority"),
        program,
        2 + domain_types(schema, symbols_of(schema.output)).index(symbols_of(schema.output)),
        index_value(payload["terminal"]),
        decoded_rules,
        decoded_finals,
    )
    return EncodedBody(VALUE_STORAGE.publish(binding, ValueLayout(table), trusted_native=True))


VALUE_CODEC = Codec(
    DefinitionKey("naughtynodes.codec", "register-value-output"),
    VALUE_TABLE,
    _value_schema,
    _encode_values,
    _decode_values,
    (DefinitionKey("naughtynodes.encoded", "scalar-program"),),
    _describe_values,
    _check_config_model,
)


def default_codecs() -> Codecs:
    from naughtynodes.encoded.captures import CODEC as CAPTURE_CODEC
    from naughtynodes.encoded.lexer import CODEC as LEXER_CODEC
    from naughtynodes.encoded.ranked import CODEC as RANKED_CODEC
    from naughtynodes.encoded.weighted_output import CODEC as WEIGHTED_OUTPUT_CODEC
    from naughtynodes.encoded.word_artifacts import PIPELINE_CODEC, RELABELLED_CODEC, SUBSEQUENTIAL_CODEC

    registry = Codecs()
    registry.register(CSR_CODEC)
    registry.register(REGISTER_CODEC)
    registry.register(VALUE_CODEC)
    registry.register(RANKED_CODEC)
    registry.register(WEIGHTED_OUTPUT_CODEC)
    registry.register(SUBSEQUENTIAL_CODEC)
    registry.register(PIPELINE_CODEC)
    registry.register(RELABELLED_CODEC)
    registry.register(CAPTURE_CODEC)
    registry.register(LEXER_CODEC)
    return registry


def save(
    source: EncodedIR,
    path: str | Path,
    *,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    codecs: Codecs | None = None,
) -> None:
    data = dumps(source, budget=budget, evaluation=evaluation, codecs=codecs)
    destination = Path(path)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load(
    path: str | Path,
    *,
    context: Context | None = None,
    domains: Mapping[int, Type[object]] | None = None,
    budget: ResourceBudget | None = None,
    evaluation: Evaluation | None = None,
    codecs: Codecs | None = None,
) -> EncodedIR:
    evaluation = Evaluation.request(budget, evaluation)
    with Path(path).open("rb") as stream:
        available = evaluation.remaining.max_bytes
        data = stream.read() if available is None else stream.read(available + 1)
    return loads(data, context=context, domains=domains, evaluation=evaluation, codecs=codecs)
