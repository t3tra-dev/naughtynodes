"""An external Machine expression expands into the existing integer core."""

from typing import cast

from naughtynodes.foundation import Context, DefinitionKey, Evaluation, OpSchema, Snapshot, Value
from naughtynodes.foundation.diagnostics import MissingImplementation
from naughtynodes.foundation.ir import Attributes, RegionRewriter
from naughtynodes.machine.config import ADD, AbstractValue, ConfigRule, Interval, expression_schemas, integer_work
from naughtynodes.machine.config_analysis import FINITE_REACHABLE, ConfigBounds
from naughtynodes.machine.registers import RegisterRelation
from naughtynodes.machine.repr import MachineBody
from naughtynodes.properties import Certificate, FiniteConfigurationsTag

DOUBLE = DefinitionKey("nn_demo.config", "double")


def double_rule(context: Context) -> ConfigRule:
    addition = expression_schemas(context)[ADD]
    schema = OpSchema(DOUBLE, (addition.result,), addition.result, stage=addition.stage)

    def evaluate(args: tuple[object, ...], _attributes: Attributes, evaluation: Evaluation) -> int:
        evaluation.consume(operations=1)
        integer_work(cast(int, args[0]), cast(int, args[0]), evaluation, allocate=True)
        return 2 * cast(int, args[0])

    def abstract(args: tuple[AbstractValue, ...], _attributes: Attributes, evaluation: Evaluation) -> AbstractValue:
        evaluation.consume(operations=1)
        value = args[0]
        assert isinstance(value, Interval)
        return Interval(None if value.low is None else 2 * value.low, None if value.high is None else 2 * value.high)

    def normalize(
        rewriter: RegionRewriter,
        args: tuple[Value[object], ...],
        _attributes: Attributes,
        evaluation: Evaluation,
    ) -> Value[object]:
        evaluation.consume(operations=1)
        return rewriter.op(addition, args[0], args[0])

    return ConfigRule(schema, evaluate, abstract, normalize, total=True)


def propose_bounds(
    snapshot: Snapshot[object], evaluation: Evaluation
) -> Certificate[FiniteConfigurationsTag, ConfigBounds]:
    """A deliberately incomplete heuristic. It proposes literal bounds and grants no trust or evidence."""
    if not isinstance(snapshot.body, MachineBody) or not isinstance(snapshot.body.relation, RegisterRelation):
        raise MissingImplementation("The candidate finder requires config expressions.")
    relation = snapshot.body.relation
    ceiling = max(map(int, relation.program.scalar_initial))
    for op in relation.program.region.operations:
        evaluation.consume(operations=1)
        for _, value in op.attributes:
            if type(value) is int:
                evaluation.consume(operations=max(1, (value.bit_length() + 31) // 32))
                ceiling = max(ceiling, value)
    evaluation.consume(bytes=32 * relation.program.locations * len(relation.program.fields))
    bounds = ConfigBounds(
        tuple(tuple(Interval(0, ceiling) for _ in relation.program.fields) for _ in range(relation.program.locations))
    )
    return Certificate(snapshot.identity, FINITE_REACHABLE, relation.schema.observation, bounds)
