"""Install an external provider once, then compose, execute and lower through standard APIs."""

from nn_demo.weighted_configs import Periodic, install

from naughtynodes import automata
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebra.output_monoids import FreeMonoid
from naughtynodes.compiler import Compiler
from naughtynodes.encoded import EncodedIR
from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.machine.repr import MachineIR
from naughtynodes.models import WeightedTransducer
from naughtynodes.properties import Checkers
from naughtynodes.standard import weighted_transduction


def main() -> None:
    host = Compiler(checkers=Checkers())
    install(host.planner)  # Traversal and finite enumeration are registered as separate capabilities.
    runtime = host.runtime(weighted_transduction)
    alphabet = FiniteSymbols[str](("a",))

    def periodic(period: int) -> WeightedTransducer[str, str]:
        source = MachineIR.from_relation(Periodic(alphabet.type, period))
        return WeightedTransducer(alphabet, alphabet, source, runtime=runtime)

    combined = automata.compose(periodic(2), periodic(3))
    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    word = ("a",) * 6
    outputs = combined.transduce(word, evaluation=request)
    assert outputs == {FreeMonoid(alphabet).word(word): 1}
    assert combined.transduce(("a", "a"), evaluation=request) == {}
    print({"".join(output.symbols): weight for output, weight in outputs.items()})

    encoded = host.lower(combined, to=EncodedIR, evaluation=request)
    request.snapshot(encoded)
    print(f"layout: {encoded.layout}")


if __name__ == "__main__":
    main()
