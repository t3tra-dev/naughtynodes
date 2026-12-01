"""Validate an externally proposed invariant and bind only its reachable-config claim."""

from collections.abc import Hashable

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.compiler import Compiler
from naughtynodes.foundation import DefinitionKey, Evaluation, ResourceBudget
from naughtynodes.machine.config import Interval
from naughtynodes.machine.config_analysis import ConfigBounds, validate_bounds
from naughtynodes.machine.repr import STAGE
from naughtynodes.models import CounterMachine, ExistentialAcceptor
from naughtynodes.properties import CertificateVerifier, Checkers, FiniteConfigurations, Proven, Scope, Unknown
from naughtynodes.standard import acceptance

FINITE_REACHABLE = FiniteConfigurations.within(Scope.REACHABLE)


class ReachableFinite[S: Hashable](ExistentialAcceptor[S], requires=(FINITE_REACHABLE,)):
    """Finite reachable configurations, without restricting the entire config domain."""


def main() -> None:
    host = Compiler(checkers=Checkers())
    runtime = host.runtime(acceptance)
    alphabet = FiniteSymbols[str](("a",))
    request = Evaluation(ResourceBudget(max_operations=100_000, max_states=1_000))
    with CounterMachine.builder(input_domain=alphabet, runtime=runtime) as b:
        q = b.state()
        b.set_initial(q)
        b.set_final(q)
        b.transition(
            source=q,
            target=q,
            guard=b.less(b.counter, b.integer(4)),
            update=b.add(b.counter, b.integer(1)),
        )
        counter = b.finish(accept=b.boolean(True))

    verifier = CertificateVerifier(DefinitionKey("example", "counter-bounds"), FINITE_REACHABLE, STAGE, validate_bounds)
    host.checkers.register_verifier(verifier, trusted=True)
    proposed = ConfigBounds(((Interval(0, 4),),))
    result = host.checkers.verify(counter, verifier=verifier, payload=proposed, evaluation=request)
    assert isinstance(result, Proven)

    source = ExistentialAcceptor(alphabet, counter.ir, runtime=runtime)
    view = ReachableFinite[str].view(source, proofs=(result.evidence,), evaluation=request)
    assert view.accepts("aaaa", evaluation=request) and not view.accepts("aaaaa", evaluation=request)
    assert ReachableFinite[str].check(view, checkers=Checkers(), evaluation=request).require().ir is view.ir

    # A false proposal cannot establish the claim; it does not refute finiteness.
    invalid = host.checkers.verify(
        counter, verifier=verifier, payload=ConfigBounds(((Interval(0, 0),),)), evaluation=request
    )
    assert isinstance(invalid, Unknown)
    print("Verified 0 ≤ counter ≤ 4 on reachable configs; bound the evidence to the original machine.")


if __name__ == "__main__":
    main()
