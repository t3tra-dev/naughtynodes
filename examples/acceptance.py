"""Build an NFA, optimize it, and lower it with one shared runtime and evaluation request."""

from collections.abc import Hashable

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.models import DFA, NFA, ExistentialAcceptor, FiniteAcceptor
from naughtynodes.properties import Checkers, EpsilonFree
from naughtynodes.standard import acceptance


class EpsilonFreeNFA[S: Hashable](FiniteAcceptor[S], requires=(EpsilonFree,)):
    """An application-defined model, sharing the original IR and runtime."""


def main() -> None:
    host = Compiler(checkers=Checkers())
    runtime = host.runtime(acceptance)
    alphabet = FiniteSymbols[str](("a", "b"))

    # The two outgoing "a" edges make this an NFA accepting words that end in "a".
    with ExistentialAcceptor.builder(input_domain=alphabet, runtime=runtime) as builder:
        start, final = builder.state(), builder.state()
        builder.set_initial(start)
        builder.set_final(final)
        for symbol in alphabet.symbols:
            builder.transition(source=start, input=builder.symbol(symbol), target=start)
        builder.transition(source=start, input=builder.symbol("a"), target=final)
        machine = builder.finish()

    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    epsilon_nfa = EpsilonFreeNFA[str].check(machine, evaluation=request).require()
    assert epsilon_nfa.ir is machine.ir

    optimized = automata.minimize(automata.determinize(epsilon_nfa))
    dfa = DFA[str].check(optimized, evaluation=request).require()
    nfa = NFA[str].view(dfa, evaluation=request)
    assert DFA.refines(NFA) and issubclass(DFA, NFA) and dfa.ir is nfa.ir
    for word, expected in (("", False), ("a", True), ("ab", False), ("bba", True)):
        accepted = dfa.accepts(word, evaluation=request)
        assert accepted == machine.accepts(word, evaluation=request) == expected
        print(f"{word!r}: {accepted}")

    encoded = host.lower(dfa, to=EncodedIR, evaluation=request)
    request.snapshot(encoded)  # Execute and validate the deferred lowering with the same budget.
    print(f"layout: {encoded.layout}")
    assert DFA.refines(EpsilonFreeNFA) and issubclass(DFA, EpsilonFreeNFA)


if __name__ == "__main__":
    main()
