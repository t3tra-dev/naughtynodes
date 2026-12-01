"""Shared drivers preserve order/sharing and make incomplete results explicit."""

from dataclasses import replace

import pytest

from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.foundation.assembly import RegionCodec
from naughtynodes.foundation.dataflow import DependencyProblem, Lattice, solve_dependencies
from naughtynodes.foundation.diagnostics import ContractError, ResourceLimit
from naughtynodes.foundation.expressions import ExpressionNode, convert_region, fold_region
from naughtynodes.foundation.graphs import fold_dag, strongly_connected_components
from naughtynodes.foundation.ir import OpSchema, RegionBuilder, Stage, Value
from naughtynodes.foundation.search import Objective, beam_search, select


def key(name: str) -> DefinitionKey:
    return DefinitionKey("tests.compiler-primitives", name)


def test_dag_fold_keeps_repeated_operands_and_visits_shared_values_once() -> None:
    rows = {0: (), 1: (), 2: (0, 1, 0), 3: (2, 2)}
    calls: list[int] = []

    def transfer(node: int, operands: tuple[str, ...], _e: Evaluation) -> str:
        calls.append(node)
        return "".join(operands) if operands else str(node)

    result = fold_dag((3, 2), lambda n, _e: rows[n], transfer, Evaluation())
    assert result.roots == ("010010", "010")
    assert calls == [0, 1, 2, 3]


def test_dag_fold_is_iterative_and_rejects_cycles_and_exhaustion() -> None:
    def depth(_n: int, args: tuple[int, ...], _e: Evaluation) -> int:
        return args[0] + 1 if args else 0

    result = fold_dag((4000,), lambda n, _e: (n - 1,) if n else (), depth, Evaluation())
    assert result.roots == (4000,)
    with pytest.raises(ContractError, match="cycl|Cycl"):
        fold_dag((1,), lambda n, _e: (1 - n,), lambda n, _args, _e: n, Evaluation())
    with pytest.raises(ResourceLimit):
        fold_dag((0,), lambda _n, _e: (), lambda n, _args, _e: n, Evaluation(ResourceBudget(max_bytes=0)))


def test_scc_order_preserves_condensation_dependencies() -> None:
    rows = {0: (1,), 1: (0, 2), 2: (3,), 3: (2,), 4: (0,)}
    groups = strongly_connected_components(tuple(rows), lambda n, _e: rows[n], Evaluation())
    positions = {node: i for i, group in enumerate(groups) for node in group}
    assert positions[4] < positions[0] == positions[1] < positions[2] == positions[3]
    with pytest.raises(ContractError, match="undeclared"):
        strongly_connected_components((0,), lambda _n, _e: (1,), Evaluation())


def test_variadic_prefix_arity_context_and_codec_roundtrip() -> None:
    stage = Stage(key("variadic-stage"), object)

    def declarations(context: Context) -> tuple[OpSchema[int], OpSchema[str], OpSchema[str]]:
        integer = context.intern_type(key("integer"), int)
        text = context.intern_type(key("text"), str)
        return (
            OpSchema(key("int-leaf"), (), integer, stage=stage),
            OpSchema(key("text-leaf"), (), text, stage=stage),
            OpSchema(key("format"), (integer,), text, variadic=text, minimum_variadic=2, stage=stage),
        )

    context, evaluation = Context(), Evaluation()
    integer, text, operation = declarations(context)
    builder = RegionBuilder(context, stage, evaluation=evaluation)
    n, a = builder.emit(integer), builder.emit(text)
    with pytest.raises(ContractError):
        builder.emit(operation, n, a)
    with pytest.raises(ContractError):
        builder.emit(operation, n, a, n)
    root = builder.emit(operation, n, a, a, a)
    region = builder.finish()

    def codec(context: Context) -> RegionCodec:
        i, s, op = declarations(context)
        return RegionCodec(
            context, stage, types=((key("int"), i.result), (key("str"), s.result)), operations=(i, s, op)
        )

    restored, roots = codec(Context()).decode(codec(context).encode(region, (root,), evaluation), evaluation)
    assert len(restored.operations[-1].operands) == 4
    assert restored.operations[-1].operands[1:] == (1, 1, 1)
    assert roots[0].type.context is not context
    with pytest.raises(ContractError):
        replace(operation, minimum_variadic=-1)
    with pytest.raises(ContractError):
        replace(text, minimum_variadic=1)
    with pytest.raises(ContractError):
        replace(operation, variadic=declarations(Context())[1].result)


def test_conversion_changes_types_and_stages_while_preserving_live_sharing() -> None:
    context, evaluation = Context(), Evaluation()
    first, second = Stage(key("source"), object), Stage(key("destination"), object)
    itype, stype = context.intern_type(key("int"), int), context.intern_type(key("str"), str)
    leaf = OpSchema(key("leaf"), (), itype, stage=first)
    pair = OpSchema(key("pair"), (itype, itype), itype, stage=first)
    text = OpSchema(key("text"), (), stype, stage=second)
    concat = OpSchema(key("concat"), (), stype, stage=second, variadic=stype, minimum_variadic=2)
    builder = RegionBuilder(context, first, evaluation=evaluation)
    a = builder.emit(leaf)
    root = builder.emit(pair, a, a)
    builder.emit(leaf)  # An unreachable value must not be copied.
    source = builder.finish()
    calls: list[int] = []

    def lower(
        node: ExpressionNode, inputs: tuple[Value[object], ...], target: RegionBuilder, _e: Evaluation
    ) -> Value[object]:
        calls.append(node.value.index)
        return target.emit(concat, *inputs) if inputs else target.emit(text)

    result, roots = convert_region(source, (root,), second, lower, evaluation)
    assert calls == [0, 1] and len(result.operations) == 2
    assert result.operations[1].operands == (0, 0) and roots[0].type == stype

    def text_fold(_n: ExpressionNode, xs: tuple[str, ...], _e: Evaluation) -> str:
        return "".join(xs) if xs else "x"

    assert fold_region(result, roots, text_fold, evaluation).roots == ("xx",)
    with pytest.raises(ContractError):
        convert_region(source, (root,), second, lambda _n, _v, _b, _e: root, evaluation)
    assert len(source.operations) == 3


def test_dependency_transfer_observes_order_and_repeated_dependencies() -> None:
    lattice = Lattice(0, lambda a, b, _e: max(a, b), lambda a, b, _e: a <= b)
    rows = {2: (1, 0, 1), 0: (), 1: ()}
    result = solve_dependencies(
        DependencyProblem(
            tuple(rows),
            lambda n, _e: rows[n],
            lambda n, values, _e: sum(v * 10**i for i, v in enumerate(values)) if n == 2 else n + 1,
            lattice,
        ),
        Evaluation(),
    ).require_convergence()
    assert dict(result.values) == {2: 212, 0: 1, 1: 2}


def test_dependency_cycles_widening_and_cutoff_have_distinct_results() -> None:
    lattice = Lattice(0, lambda a, b, _e: max(a, b), lambda a, b, _e: a <= b)
    problem = DependencyProblem((0,), lambda _n, _e: (0,), lambda _n, values, _e: min(100, values[0] + 1), lattice)
    incomplete = solve_dependencies(problem, Evaluation(), max_updates=3)
    assert not incomplete.converged and dict(incomplete.values)[0] == 3
    with pytest.raises(ContractError):
        incomplete.require_convergence()

    def widen(_a: int, _b: int, _e: Evaluation) -> int:
        return 100

    widened = replace(problem, lattice=replace(lattice, widen=widen))
    assert dict(solve_dependencies(widened, Evaluation(), widen_after=1).require_convergence().values)[0] == 100

    def decrease(_n: int, values: tuple[int, ...], _e: Evaluation) -> int:
        return 2 if values[0] == 0 else 1

    decreasing = replace(problem, transfer=decrease)
    with pytest.raises(ContractError, match="monotone"):
        solve_dependencies(decreasing, Evaluation())

    def bad_join(a: int, _b: int, _e: Evaluation) -> int:
        return a

    invalid_join = replace(problem, lattice=replace(lattice, join=bad_join))
    with pytest.raises(ContractError, match="cover"):
        solve_dependencies(invalid_join, Evaluation())


def test_nonadditive_objective_preserves_baseline_and_stable_ties() -> None:
    objective = Objective[str, int](key("compress"), lambda s, _e: len(set(s)), lambda n: (n,))
    assert select("aaaa", ("aa", "bc"), objective, Evaluation()).value == "aaaa"
    assert select("ab", ("aaaa", "cc"), objective, Evaluation()).value == "aaaa"


@pytest.mark.parametrize("limit", [0, 1, 3, 20])
def test_search_limits_count_work_before_constructing_successors(limit: int) -> None:
    expanded: list[str] = []

    def expand(value: str, _e: Evaluation):
        for letter in "ab":
            expanded.append(value + letter)
            yield value + letter

    objective = Objective[str, int](key("whole-artifact"), lambda s, _e: 0 if s == "bb" else 5, lambda cost: (cost,))
    result = beam_search(
        ("",),
        "zz",
        expand=expand,
        complete=lambda s, _e: len(s) == 2,
        identity=lambda s, _e: s,
        proxy=lambda s, _e: (0 if "a" in s else 10,),
        objective=objective,
        evaluation=Evaluation(),
        beam_width=2,
        max_expansions=limit,
    )
    assert result.expansions == len(expanded) <= limit
    assert result.selected.value == ("bb" if limit >= 6 else "zz")
    assert result.bounded == (limit < 6)


def test_search_proxy_pruning_never_discards_the_complete_baseline() -> None:
    objective = Objective[str, int](key("objective"), lambda s, _e: 0 if s == "baseline" else 100, lambda n: (n,))
    result = beam_search(
        ("x", "y"),
        "baseline",
        expand=lambda s, _e: (s + "!",),
        complete=lambda s, _e: len(s) > 1,
        identity=lambda s, _e: s,
        proxy=lambda _s, _e: (0,),
        objective=objective,
        evaluation=Evaluation(),
        beam_width=1,
    )
    assert result.selected.value == "baseline" and result.bounded
