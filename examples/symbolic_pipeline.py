"""Use an external interval model with standard transforms and its explicit target adapter."""

from nn_demo.symbolic import SymbolicBuilder, execution
from nn_demo.symbolic import install as install_algorithms
from nn_demo.symbolic_lowering import IntervalBackend
from nn_demo.symbolic_lowering import install as install_lowerings

from naughtynodes import automata
from naughtynodes.compiler import Compiler
from naughtynodes.foundation import Context, Evaluation, ResourceBudget
from naughtynodes.properties import Checkers


def main() -> None:
    host = Compiler(checkers=Checkers())
    install_algorithms(host.planner, host.checkers, trusted=True)
    install_lowerings(host)
    runtime = host.runtime(execution)

    with SymbolicBuilder(Context(), runtime=runtime) as builder:
        start, final = builder.state(), builder.state()
        builder.set_initial(start)
        builder.set_final(final)
        builder.transition(source=start, input=builder.guard(-100, 101), target=final)
        machine = builder.finish()

    optimized = automata.minimize(automata.determinize(machine))
    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    program = host.compile(optimized, target=IntervalBackend(), evaluation=request)
    for value in (-101, -100, 42, 100, 101):
        word = (value,)
        accepted = optimized.accepts(word, evaluation=request)
        assert accepted == program.accepts(word) == (-100 <= value < 101)
        print(f"{value}: {accepted}")
    assert not optimized.accepts((), evaluation=request)
    assert not optimized.accepts((42, 42), evaluation=request)


if __name__ == "__main__":
    main()
