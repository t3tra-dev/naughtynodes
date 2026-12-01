"""Memoized derivatives for pure regular/Boolean operations; traversal is shared."""

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.expressions import ExpressionNode, fold_region
from naughtynodes.foundation.graphs import fold_dag
from naughtynodes.foundation.ir import attribute
from naughtynodes.machine.labels import LabelGraph

from .analysis import Facts, transfer
from .automata import DFA, bitsets, eliminate_dfa
from .ir import IR, Builder, Expr, kind
from .normalize import construct


class Derivatives:
    def __init__(self, builder: Builder) -> None:
        self.builder = builder
        self._facts: dict[Expr, Facts] = {}
        self._derivatives: dict[tuple[Expr, int], Expr] = {}

    def facts(self, root: Expr) -> Facts:
        def operands(value: Expr, _e: Evaluation) -> tuple[Expr, ...]:
            if value in self._facts:
                return ()
            definition = self.builder.lookup(value)
            assert definition is not None
            return definition[1]

        def compute(value: Expr, inputs: tuple[Facts, ...], e: Evaluation) -> Facts:
            if value not in self._facts:
                definition = self.builder.lookup(value)
                assert definition is not None
                self._facts[value] = transfer(definition[0].definition.name, definition[2], inputs, e)
            return self._facts[value]

        return fold_dag((root,), operands, compute, self.builder.evaluation).roots[0]

    def derive(self, root: Expr, symbol: int) -> Expr:
        if kind(root) != "pure" or type(symbol) is not int or not 0 <= symbol < 256:
            raise ContractError("Derivatives require a pure byte language and a byte symbol.")
        self.facts(root)

        def operands(value: Expr, _e: Evaluation) -> tuple[Expr, ...]:
            if (value, symbol) in self._derivatives:
                return ()
            definition = self.builder.lookup(value)
            assert definition is not None
            return definition[1]

        def compute(value: Expr, derivatives: tuple[Expr, ...], e: Evaluation) -> Expr:
            known = self._derivatives.get((value, symbol))
            if known is not None:
                return known
            definition = self.builder.lookup(value)
            assert definition is not None
            schema, parts, attrs = definition
            operation = schema.definition.name.split(".", 1)[1]
            b = self.builder
            if operation in ("never", "epsilon"):
                result = b.never()
            elif operation == "charset":
                result = b.epsilon() if attribute(attrs, 0, int) & (1 << symbol) else b.never()
            elif operation == "literal":
                word = attribute(attrs, 0, bytes)
                result = b.literal(word[1:]) if word[0] == symbol else b.never()
            elif operation == "universal":
                result = value
            elif operation == "alternate":
                result = b.alternate(*derivatives)
            elif operation == "concat":
                alternatives: list[Expr] = []
                for index, derivative in enumerate(derivatives):
                    e.consume(operations=1 + len(parts) - index, bytes=8 * (len(parts) - index))
                    alternatives.append(b.concat(derivative, *parts[index + 1 :]))
                    if not self._facts[parts[index]].nullable:
                        break
                result = b.alternate(*alternatives)
            elif operation == "repeat":
                minimum, maximum = attribute(attrs, 0, int), attribute(attrs, 1, int)
                if maximum == 0:
                    result = b.never()
                else:
                    lower = 0 if self._facts[parts[0]].nullable else max(0, minimum - 1)
                    tail = b.repeat(parts[0], lower, None if maximum == -1 else maximum - 1)
                    result = b.concat(derivatives[0], tail)
            elif operation == "complement":
                result = b.complement(derivatives[0])
            elif operation == "intersect":
                result = b.intersect(*derivatives)
            elif operation == "difference":
                result = b.difference(*derivatives)
            else:
                raise ContractError(f"No derivative for {operation}.")
            e.consume(bytes=48)
            self._derivatives[value, symbol] = result
            return result

        return fold_dag((root,), operands, compute, self.builder.evaluation).roots[0]

    def dfa(self, root: Expr, *, max_states: int = 1000) -> DFA[bool]:
        if type(max_states) is not int or max_states < 1:
            raise ContractError("Derivative state limit must be positive.")
        if kind(root) != "pure":
            raise ContractError("Derivative DFA accepts pure byte-language expressions only.")
        e = self.builder.evaluation
        indices = {root: 0}
        states = [root]
        rows: list[tuple[tuple[int, int], ...]] = []
        outputs: list[bool | None] = []
        for residual in states:
            e.consume(states=1, operations=1, bytes=64)
            facts = self.facts(residual)
            outputs.append(True if facts.nullable else None)
            groups: dict[int, int] = {}
            for symbol in range(256):
                e.consume(operations=1)
                if not facts.first & (1 << symbol):
                    continue
                following = self.derive(residual, symbol)
                if not self.facts(following).may_match:
                    continue
                if following not in indices:
                    if len(states) == max_states:
                        raise ResourceLimit("Derivative DFA state budget exceeded.")
                    indices[following] = len(states)
                    states.append(following)
                target = indices[following]
                groups[target] = groups.get(target, 0) | (1 << symbol)
            e.consume(transitions=len(groups), bytes=24 * len(groups))
            rows.append(tuple((bits, target) for target, bits in groups.items()))
        return DFA(LabelGraph(bitsets(self.builder.context), 0, tuple(rows), tuple(() for _ in rows)), tuple(outputs))


def lower_boolean(source: IR, evaluation: Evaluation, *, max_states: int = 1000) -> IR:
    """Convert innermost Boolean ops, preserving tagged/marked surrounding structure."""
    body = evaluation.snapshot(source).body
    builder = Builder(source.context, evaluation)
    engine = Derivatives(builder)

    def lower(node: ExpressionNode, parts: tuple[Expr, ...], e: Evaluation) -> Expr:
        assert node.schema is not None
        name = node.schema.definition.name
        if name.endswith(".lift"):
            return builder.lift(parts[0], name.split(".", 1)[0])
        value = construct(builder, name, parts, node.attributes)
        if name in ("pure.complement", "pure.intersect", "pure.difference", "pure.universal"):
            dfa = engine.dfa(value, max_states=max_states).minimize(e)
            lowered = eliminate_dfa(
                dfa.graph, tuple(i for i, output in enumerate(dfa.outputs) if output is not None), e
            ).ir
            return builder.import_ir(lowered)
        return value

    root = fold_region(body.region, (body.root,), lower, evaluation).roots[0]
    return builder.snapshot(root)
