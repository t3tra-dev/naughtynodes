"""AlgebraicIR-to-MachineIR lowering; this adapter may depend on both stages."""

from naughtynodes.machine.lowering.from_algebraic.core import CONTRACT, lower, supports

__all__ = ["CONTRACT", "lower", "supports"]
