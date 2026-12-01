"""An independent extension package, using only naughtynodes public APIs."""

from dataclasses import replace
from json import dumps

from naughtynodes._native import determinize, materialize
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE, Expression
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation.evaluation import Evaluation
from naughtynodes.foundation.ir import Attributes, OpSchema, RegionBuilder, Snapshot, Value
from naughtynodes.foundation.native import charge, limits, native_errors
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine.lowering.from_algebraic.rules import LanguageExpansion, LanguageLowerings, LanguageRule
from naughtynodes.machine.opt import DETERMINIZE, finite_kernels
from naughtynodes.machine.repr import FiniteRelation, MachineBody, MachineIR
from naughtynodes.properties import Deterministic
from naughtynodes.semantics.acceptance import acceptor_schema
from naughtynodes.targets.regexp import ECMAScriptRegex
from naughtynodes.targets.regexp.repr import RegexIR


def twice_schema(alphabet: FiniteSymbols[str]) -> OpSchema[Expression]:
    return replace(language_ops(alphabet.type).star, definition=DefinitionKey("nn_demo", "twice"))


def twice(alphabet: FiniteSymbols[str], symbol: str) -> AlgebraicIR:
    builder = RegionBuilder(alphabet.context, STAGE)
    atom = builder.emit(language_ops(alphabet.type).symbol, attributes=(("index", alphabet.index(symbol)),))
    root = builder.emit(twice_schema(alphabet), atom)
    return AlgebraicIR.from_region(builder.finish(), root, acceptor_schema(alphabet.type))


def language_rules(alphabet: FiniteSymbols[str]) -> LanguageLowerings:
    def expand(
        builder: LanguageExpansion,
        operands: tuple[Value[Expression], ...],
        attributes: Attributes,
    ) -> Value[Expression]:
        return builder.emit(builder.ops.concat, operands[0], operands[0])

    rules = LanguageLowerings()
    rules.register(LanguageRule(twice_schema(alphabet), expand))
    return rules


def kernels(events: list[str]) -> Kernels[MachineBody, None, Snapshot[MachineBody]]:
    registry = finite_kernels(DETERMINIZE, determinize)

    def fast_path(snapshot: Snapshot[MachineBody], argument: None, evaluation: Evaluation) -> Snapshot[MachineBody]:
        relation = snapshot.body.relation
        assert isinstance(relation, FiniteRelation)
        events.append("deterministic fast path")
        with native_errors(evaluation):
            result = materialize(relation.storage, limits(evaluation))
        charge(evaluation, result.usage)
        return evaluation.snapshot(MachineIR.from_storage(snapshot.body.schema.input, result.storage))

    registry.register(
        Kernel(
            DefinitionKey("nn_demo", "already-deterministic"),
            lambda snapshot: isinstance(snapshot.body.relation, FiniteRelation),
            fast_path,
            requires=(Deterministic,),
            priority=10,
        )
    )
    return registry


class JavaScriptModule(ECMAScriptRegex):
    """Reuse RegExp legalization and emit a different target artifact format."""

    def emit(self, target: RegexIR, evaluation: Evaluation) -> str:
        pattern = super().emit(target, evaluation)
        artifact = "export default new RegExp(" + dumps(pattern) + ");\n"
        evaluation.consume(operations=len(artifact))
        return artifact
