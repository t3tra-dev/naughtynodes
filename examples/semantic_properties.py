"""Compose property declarations without conflating finite inputs, runs and output observations."""

from collections.abc import Hashable

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer, WeightedTransducer
from naughtynodes.properties import (
    Checkers,
    Enumerable,
    FiniteAlphabet,
    Functional,
    Proven,
    Refuted,
    Sequential,
    Terminating,
    Unambiguous,
)
from naughtynodes.standard import acceptance, transduction, weighted_transduction


class FiniteInputAcceptor[S: Hashable](ExistentialAcceptor[S], requires=(FiniteAlphabet, Terminating)):
    """Finite alphabet and finite-input runs, with no finite-config requirement."""


class EnumerableInputAcceptor[S: Hashable](FiniteInputAcceptor[S], requires=(Enumerable,)):
    """Graph enumeration is an independent atom; consumers still select their own capabilities."""


class FunctionalWords[I: Hashable, O: Hashable](FunctionalWordTransducer[I, O], requires=(Functional,)):
    pass


class SequentialWords[I: Hashable, O: Hashable](FunctionalWords[I, O], requires=(Sequential,)):
    pass


class FunctionalWeights[I: Hashable, O: Hashable](WeightedTransducer[I, O], requires=(Functional,)):
    """One output word per input does not require one accepting path."""


def main() -> None:
    host = Compiler(checkers=Checkers())
    alphabet = FiniteSymbols[str](("a", "b"))
    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    with ExistentialAcceptor.builder(input_domain=alphabet, runtime=host.runtime(acceptance)) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        b.transition(source=start, input=None, target=final)
        b.transition(source=final, input=b.symbol("a"), target=final)
        source = b.finish()
    acceptor = FiniteInputAcceptor[str].check(source, evaluation=request).require()
    inspected = EnumerableInputAcceptor[str].check(acceptor, evaluation=request).require()
    assert inspected.ir is acceptor.ir and EnumerableInputAcceptor.refines(FiniteInputAcceptor)
    assert acceptor.accepts("aaa", evaluation=request)
    print("An epsilon edge and a consuming cycle can both occur in a terminating machine.")

    runtime = host.runtime(transduction)
    with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=alphabet, runtime=runtime) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q, output=b.word(("b",)))
        for symbol in alphabet.symbols:
            b.transition(source=q, input=b.symbol(symbol), target=q, output=b.word((symbol,)))
        words = b.finish()
    view = SequentialWords[str, str].check(words, evaluation=request).require()
    combined = automata.compose(view, view)
    assert combined.transduce("a", evaluation=request) == ("a", "b", "b")
    encoded = host.lower(combined, to=EncodedIR, evaluation=request)
    assert isinstance(host.checkers.evaluate(encoded, Sequential, request), Proven)
    print("Sequential composition preserves both terminal output words: a → abb.")

    with WeightedTransducer.builder(
        input_domain=alphabet, output_domain=alphabet, runtime=host.runtime(weighted_transduction)
    ) as b:
        start, final = b.state(), b.state()
        b.set_initial(start)
        b.set_final(final)
        for weight in (2, 3):
            b.transition(source=start, input=b.symbol("a"), target=final, output=b.word(("a",)), weight=weight)
        weighted = b.finish()
    assert isinstance(host.checkers.evaluate(weighted, Unambiguous, request), Refuted)
    weights = FunctionalWeights[str, str].check(weighted, evaluation=request).require()
    outputs = weights.transduce("a", evaluation=request)
    observed = {"".join(word.symbols): weight for word, weight in outputs.items()}
    assert observed == {"a": 5}
    print(f"Two accepting paths, one output word, retained aggregate weight: {observed}")


if __name__ == "__main__":
    main()
