"""Two interacting stacks using ordinary typed config fields and pure expressions."""

from dataclasses import dataclass
from typing import cast

from naughtynodes.algebra.output_monoids import Word, WordValue, word_type
from naughtynodes.foundation import DefinitionKey, Evaluation, OpSchema, Type
from naughtynodes.foundation.diagnostics import Undefined
from naughtynodes.foundation.ir import Attributes
from naughtynodes.machine.config import ConfigRule, expression_types
from naughtynodes.machine.repr import STAGE
from naughtynodes.semantics.stack import StackUpdate


@dataclass(frozen=True, slots=True)
class StackExpressions:
    """Four word operations; representation and terminal observation stay with their own contracts."""

    domain: Type[object]

    @property
    def type(self) -> Type[WordValue]:
        return word_type(self.domain)

    @property
    def nonempty(self) -> OpSchema[bool]:
        return OpSchema(
            DefinitionKey("nn_demo.stack", "nonempty"),
            (self.type,),
            expression_types(self.domain.context)[1],
            stage=STAGE,
        )

    @property
    def head(self) -> OpSchema[object]:
        return OpSchema(DefinitionKey("nn_demo.stack", "head"), (self.type,), self.domain, stage=STAGE)

    @property
    def tail(self) -> OpSchema[WordValue]:
        return OpSchema(DefinitionKey("nn_demo.stack", "tail"), (self.type,), self.type, stage=STAGE)

    @property
    def push(self) -> OpSchema[WordValue]:
        return OpSchema(DefinitionKey("nn_demo.stack", "push"), (self.domain, self.type), self.type, stage=STAGE)

    @property
    def rules(self) -> tuple[ConfigRule, ...]:
        def nonempty(args: tuple[object, ...], _attrs: Attributes, evaluation: Evaluation) -> bool:
            evaluation.consume(operations=1)
            return bool(cast(Word[object], args[0]).indices)

        def head(args: tuple[object, ...], _attrs: Attributes, evaluation: Evaluation) -> int:
            evaluation.consume(operations=1)
            word = cast(Word[object], args[0])
            if not word.indices:
                raise Undefined("An empty stack has no head.")
            return word.indices[0]

        def tail(args: tuple[object, ...], _attrs: Attributes, evaluation: Evaluation) -> Word[object]:
            word = cast(Word[object], args[0])
            symbol = head(args, _attrs, evaluation)
            result = StackUpdate(Word(self.domain, (symbol,)), Word(self.domain, ())).apply(word, evaluation)
            assert result is not None
            return result

        def push(args: tuple[object, ...], _attrs: Attributes, evaluation: Evaluation) -> Word[object]:
            result = StackUpdate(Word(self.domain, ()), Word(self.domain, (cast(int, args[0]),))).apply(
                cast(Word[object], args[1]), evaluation
            )
            assert result is not None
            return result

        return (
            ConfigRule(self.nonempty, nonempty, total=True),
            ConfigRule(self.head, head),
            ConfigRule(self.tail, tail),
            ConfigRule(self.push, push, total=True),
        )
