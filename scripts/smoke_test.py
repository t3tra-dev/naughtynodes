"""Run outside the source tree, against a regular installed wheel (no pytest)."""

import sysconfig
from importlib.metadata import distribution
from pathlib import Path

import naughtynodes
from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.encoded import EncodedIR
from naughtynodes.encoded.operations import accepts
from naughtynodes.machine import MachineIR
from naughtynodes.models import ExistentialAcceptor


def main() -> None:
    installed = distribution("naughtynodes")
    assert naughtynodes.__file__ is not None
    location = Path(naughtynodes.__file__).resolve()
    assert location.is_relative_to(Path(sysconfig.get_path("platlib")).resolve()), location
    for name in ("py.typed", "_native.pyi"):
        assert Path(str(installed.locate_file(f"naughtynodes/{name}"))).is_file(), name
    alphabet = FiniteSymbols(("0", "1"))
    with LanguageBuilder(input_domain=alphabet) as builder:
        zero, one = builder.symbol("0"), builder.symbol("1")
        language = builder.finish(builder.concat(builder.star(builder.union(zero, one)), one))
    machine = ExistentialAcceptor(alphabet, compiler.lower(language, to=MachineIR))
    minimal = automata.minimize(automata.determinize(machine))
    assert minimal.accepts(("0", "1")) and not minimal.accepts(("1", "0"))
    encoded = compiler.lower(minimal, to=EncodedIR)
    assert accepts(encoded, (0, 1)) and not accepts(encoded, (1, 0))
    print(f"naughtynodes {installed.version}: installed native wheel and compiler pipeline OK")


if __name__ == "__main__":
    main()
