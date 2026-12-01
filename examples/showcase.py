"""Run: naughtynodes show examples.showcase:acceptor (or :transducer)."""

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.models import ExistentialAcceptor, FunctionalWordTransducer

alphabet = FiniteSymbols[str](("a", "b"))
with ExistentialAcceptor.builder(input_domain=alphabet) as builder:
    start, middle, final = builder.state(), builder.state(), builder.state()
    builder.set_initial(start)
    builder.set_final(final)
    builder.transition(source=start, input=None, target=middle)
    builder.transition(source=middle, input=builder.symbol("a"), target=middle)
    builder.transition(source=middle, input=builder.symbol("b"), target=final)
    acceptor = builder.finish()

output = FiniteSymbols[str](("甲", "乙"))
with FunctionalWordTransducer.builder(input_domain=alphabet, output_domain=output) as transduction:
    start, final = transduction.state(), transduction.state()
    transduction.set_initial(start)
    transduction.set_final(final, output=transduction.word(("乙",)))
    transduction.transition(
        source=start, input=transduction.symbol("a"), target=final, output=transduction.word(("甲",))
    )
    transduction.transition(source=final, input=transduction.symbol("b"), target=final, output=transduction.word(()))
    transducer = transduction.finish()
