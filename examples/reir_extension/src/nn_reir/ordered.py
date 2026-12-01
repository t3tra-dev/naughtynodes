"""Check where language-valued fragments may enter ordered output matching.

A variable-width fragment before alternative outputs can change which rank a
backtracking engine chooses when pure language alternatives are reordered. The
prototype conservatively rejects that composition; fixed-width prefixes and
uniform output suffixes are safe. Signatures share output words as a DAG.
"""

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.expressions import ExpressionNode, fold_region
from naughtynodes.foundation.ir import attribute

from .analysis import Facts, transfer
from .ir import Body


def verify(body: Body, evaluation: Evaluation) -> None:
    signatures: dict[tuple[str, tuple[int, ...]], int] = {}

    def intern(operation: str, operands: tuple[int, ...]) -> int:
        evaluation.consume(operations=1 + len(operands), bytes=24 + 8 * len(operands))
        return signatures.setdefault((operation, operands), len(signatures) + 1)

    def compute(
        node: ExpressionNode, operands: tuple[tuple[Facts, int | None], ...], request: Evaluation
    ) -> tuple[Facts, int | None]:
        assert node.schema is not None
        facts = transfer(node.schema.definition.name, node.attributes, tuple(f for f, _ in operands), request)
        operation = node.schema.definition.name.split(".")[1]
        signature: int | None = 0
        if operation == "tag":
            signature = intern("tag", (attribute(node.attributes, 0, int),))
        elif operation == "alternate":
            matching = tuple(s for f, s in operands if f.may_match)
            if matching:
                signature = matching[0] if all(s == matching[0] for s in matching) else None
        elif operation == "concat" and facts.may_match:
            suffix_uniform = True
            for f, s in reversed(operands):
                if not suffix_uniform and (f.maximum is None or f.minimum != f.maximum):
                    raise ContractError("Ordered output alternatives require fixed-width preceding fragments.")
                suffix_uniform &= s is not None
            if suffix_uniform:
                parts = tuple(s for _, s in operands if s is not None and s != 0)
                signature = 0 if not parts else parts[0] if len(parts) == 1 else intern("concat", parts)
            else:
                signature = None
        return facts, signature

    fold_region(body.region, (body.root,), compute, evaluation)
