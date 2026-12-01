"""Compose graph properties, prepare a useful subgraph, and carry its evidence to CSR."""

from collections.abc import Hashable

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor, FiniteAcceptor
from naughtynodes.properties import Accessible, Acyclic, Checkers, Coaccessible, Proven
from naughtynodes.standard import acceptance


class AcyclicAcceptor[S: Hashable](FiniteAcceptor[S], requires=(Acyclic,)):
    """Finite configurations and an acyclic graph are independent requirements."""


class UsefulDAG[S: Hashable](AcyclicAcceptor[S], requires=(Accessible, Coaccessible)):
    """Every location lies on an accepting finite run."""


def main() -> None:
    host = Compiler(checkers=Checkers())
    runtime = host.runtime(acceptance)
    alphabet = FiniteSymbols[str](("a", "b"))
    with ExistentialAcceptor.builder(input_domain=alphabet, runtime=runtime) as b:
        start, middle, final, dead, unreachable = (b.state() for _ in range(5))
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=b.symbol("a"), target=middle)
        b.transition(source=middle, input=b.symbol("b"), target=final)
        b.transition(source=start, input=b.symbol("b"), target=dead)
        b.transition(source=dead, input=b.symbol("a"), target=dead)
        b.transition(source=unreachable, input=None, target=unreachable)
        source = b.finish()

    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    requirements = tuple(UsefulDAG.requires)
    prepared = host.planner.satisfy(source.ir, MachineIR, requirements, host.checkers, request)
    machine = ExistentialAcceptor(alphabet, prepared, runtime=runtime)
    # Planning selects a language-preserving trim and checks the resulting graph.
    # Trimming does not universally establish acyclicity: that claim needs its own check.
    view = UsefulDAG[str].check(machine, evaluation=request).require()
    assert view.ir is machine.ir and UsefulDAG.refines(AcyclicAcceptor)
    for word, expected in (("", False), ("a", False), ("ab", True), ("ba", False)):
        assert view.accepts(word, evaluation=request) == source.accepts(word, evaluation=request) == expected
        print(f"{word!r}: {expected}")

    encoded = host.lower(view, to=EncodedIR, evaluation=request)
    request.snapshot(encoded)
    for property_ in requirements:
        result = host.checkers.evaluate(encoded, property_, request)
        assert isinstance(result, Proven)
        print(f"{property_.definition.name}: proven on {encoded.layout}")


if __name__ == "__main__":
    main()
