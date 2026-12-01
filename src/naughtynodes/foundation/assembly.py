"""Explicit host-bound Region interchange and flat, lossless attribute text.

No callbacks, Python classes or proof authority are loaded from text. A host
supplies the stage, type bindings and exact operation schemas. A higher-level
input codec is responsible for reconstructing and validating semantic domains.
"""

import json
from struct import unpack
from typing import cast

from naughtynodes.foundation.context import Context, Type
from naughtynodes.foundation.diagnostics import ContractError, ExpressionOrigin
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import (
    Attribute,
    Attributes,
    OpSchema,
    Region,
    RegionBuilder,
    Stage,
    Value,
    attribute_key,
)
from naughtynodes.foundation.registry import DefinitionKey, Registry


def key_data(key: DefinitionKey) -> tuple[str, str]:
    return key.namespace, key.name


def read_key(value: Attribute) -> DefinitionKey:
    if type(value) is not tuple or len(value) != 2 or any(type(part) is not str for part in value):
        raise ContractError("Expected a definition namespace/name pair.")
    return DefinitionKey(cast(str, value[0]), cast(str, value[1]))


def tuple_data(value: Attribute, size: int | None = None) -> tuple[Attribute, ...]:
    if type(value) is not tuple or (size is not None and len(value) != size):
        raise ContractError("Malformed immutable record.")
    return value


def index_data(value: Attribute, bound: int) -> int:
    if type(value) is not int or not 0 <= value < bound:
        raise ContractError("Invalid or forward value reference.")
    return value


def dumps(value: Attribute, evaluation: Evaluation) -> str:
    """Flatten tuple sharing; preserve arbitrary integers, bytes and float bits."""
    atoms = attribute_key(value, evaluation)
    records: list[list[object]] = []
    for atom in atoms:
        evaluation.consume(operations=1, bytes=48)
        if type(atom) is bytes:
            evaluation.consume(bytes=2 * len(atom))
            records.append(["bytes", atom.hex()])
        elif type(atom) is int:
            evaluation.consume(bytes=4 + (atom.bit_length() + 3) // 4)
            records.append(["int", hex(atom)])
        else:
            records.append(["literal", atom])
    # JSON is shallow; reserve its escaped text before allocating it.
    estimate = 2 + sum(32 + (6 * len(r[1]) if type(r[1]) is str else 8) for r in records)
    evaluation.consume(operations=len(records), bytes=estimate)
    return json.dumps(records, ensure_ascii=True, separators=(",", ":"))


def loads(text: str, evaluation: Evaluation) -> Attribute:
    if type(text) is not str:
        raise ContractError("Attribute assembly requires text.")
    evaluation.consume(operations=len(text), bytes=8 * len(text))
    try:
        raw: object = json.loads(text)
        if type(raw) is not list:
            raise ValueError("Expected a flat record array.")
        atoms: list[Attribute] = []
        for entry in cast(list[object], raw):
            evaluation.consume(operations=1, bytes=16)
            if type(entry) is not list or len(cast(list[object], entry)) != 2:
                raise ValueError("Invalid atom record.")
            tag, value = cast(list[object], entry)
            if tag == "bytes" and type(value) is str:
                atom: Attribute = bytes.fromhex(value)
            elif tag == "int" and type(value) is str:
                integer = int(value, 16)
                if hex(integer) != value:
                    raise ValueError("Noncanonical integer.")
                atom = integer
            elif tag == "literal" and (value is None or type(value) in (bool, str)):
                atom = cast(Attribute, value)
            else:
                raise ValueError("Unsupported atom.")
            atoms.append(atom)
        nodes: list[Attribute] = []
        cursor = 0
        while cursor < len(atoms):
            evaluation.consume(operations=1, bytes=16)
            kind = atoms[cursor]
            payload = atoms[cursor + 1]
            cursor += 2
            if kind == "root":
                if cursor != len(atoms):
                    raise ValueError("Trailing assembly records.")
                return nodes[index_data(payload, len(nodes))]
            if kind == "tuple":
                if type(payload) is not int or not 0 <= payload <= len(atoms) - cursor:
                    raise ValueError("Invalid tuple arity.")
                evaluation.consume(operations=payload, bytes=16 + 8 * payload)
                node: Attribute = tuple(nodes[index_data(a, len(nodes))] for a in atoms[cursor : cursor + payload])
                cursor += payload
            elif kind == "float" and type(payload) is bytes and len(payload) == 8:
                node = unpack("!d", payload)[0]
            elif (kind, type(payload)) in (
                ("NoneType", type(None)),
                ("bool", bool),
                ("int", int),
                ("str", str),
                ("bytes", bytes),
            ):
                node = payload
            else:
                raise ValueError("Invalid attribute node.")
            nodes.append(node)
        raise ValueError("Missing root reference.")
    except (ValueError, TypeError, IndexError, RecursionError) as error:
        raise ContractError(f"Invalid attribute assembly: {error}") from error


class RegionCodec:
    def __init__(
        self,
        context: Context,
        stage: Stage,
        *,
        types: tuple[tuple[DefinitionKey, Type[object]], ...],
        operations: tuple[OpSchema[object], ...],
    ) -> None:
        self.context, self.stage = context, stage
        self._types = Registry[Type[object]]()
        self._names: dict[Type[object], DefinitionKey] = {}
        self._operations = Registry[OpSchema[object]]()
        for name, type_ in types:
            if type_.context is not context or type_ in self._names:
                raise ContractError("Region type bindings must be distinct and belong to the host context.")
            self._types.register(name, type_)
            self._names[type_] = name
        for op in operations:
            if op.stage != stage or any(type_ not in self._names for type_ in op.types):
                raise ContractError("Region schemas must use the declared stage and type bindings.")
            self._operations.register(op.definition, op)

    def encode(self, region: Region, roots: tuple[Value[object], ...], evaluation: Evaluation) -> Attribute:
        if region.context is not self.context or region.stage != self.stage:
            raise ContractError("Region does not match its assembly bindings.")
        evaluation.consume(operations=len(roots), bytes=8 * len(roots))
        for root in roots:
            region.require_value(root)
        region.observe(evaluation)
        for schema in region.schemas:
            if self._operations.require(schema.definition) != schema:
                raise ContractError("Region schema differs from the host's registered implementation.")
        evaluation.consume(operations=len(region.operations), bytes=40 * len(region.operations))
        definitions = {op.result: op for op in region.operations}
        entries: list[Attribute] = []
        for index, type_ in enumerate(region.value_types):
            evaluation.consume(operations=1, bytes=96)
            if type_ not in self._names:
                raise ContractError("Missing Region type binding.")
            op = definitions.get(index)
            if op is None:
                entries.append(("argument", key_data(self._names[type_])))
            else:
                origin = op.origin
                entries.append(
                    (
                        "operation",
                        key_data(op.definition),
                        op.operands,
                        op.attributes,
                        (origin.stage, origin.region, origin.expression, origin.operation),
                    )
                )
        return key_data(self.stage.definition), tuple(entries), tuple(root.index for root in roots)

    def decode(self, payload: Attribute, evaluation: Evaluation) -> tuple[Region, tuple[Value[object], ...]]:
        stage, entries, roots = tuple_data(payload, 3)
        if read_key(stage) != self.stage.definition:
            raise ContractError("Region assembly has the wrong stage.")
        builder = RegionBuilder(self.context, self.stage, evaluation=evaluation)
        values: list[Value[object]] = []
        try:
            for entry in tuple_data(entries):
                evaluation.consume(operations=1, bytes=16)
                record = tuple_data(entry)
                if len(record) == 2 and record[0] == "argument":
                    value = builder.argument(self._types.require(read_key(record[1])))
                elif len(record) == 5 and record[0] == "operation":
                    schema = self._operations.require(read_key(record[1]))
                    references = tuple_data(record[2])
                    evaluation.consume(operations=len(references), bytes=8 * len(references))
                    operands = tuple(values[index_data(i, len(values))] for i in references)
                    origin = tuple_data(record[4], 4)
                    if any(type(origin[i]) is not str for i in (0, 1, 3)) or type(origin[2]) is not int:
                        raise ContractError("Malformed expression origin.")
                    value = builder.emit(
                        schema,
                        *operands,
                        attributes=cast(Attributes, tuple_data(record[3])),
                        origin=ExpressionOrigin(
                            cast(str, origin[0]), cast(str, origin[1]), origin[2], cast(str, origin[3])
                        ),
                    )
                else:
                    raise ContractError("Malformed Region assembly entry.")
                values.append(value)
            root_indices = tuple_data(roots)
            evaluation.consume(operations=len(root_indices), bytes=8 * len(root_indices))
            decoded = tuple(values[index_data(i, len(values))] for i in root_indices)
            return builder.finish(), decoded
        finally:
            builder.close()
