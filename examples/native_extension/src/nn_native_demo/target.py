"""The dense executable target contract, independent of source IRs and packing adapters."""

from collections.abc import Iterable
from dataclasses import dataclass

from naughtynodes.foundation import Context, DefinitionKey, Evaluation, ResourceBudget, Stage
from naughtynodes.foundation.diagnostics import ContractError
from naughtynodes.foundation.evaluation import IRHandle
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.acceptance import acceptor_schema
from nn_native_demo._dense import DenseTable
from nn_native_demo.native import run


@dataclass(frozen=True, slots=True)
class Program:
    table: DenseTable
    symbols: tuple[str, ...]
    observation: Observation

    def accepts(
        self, word: Iterable[str], *, budget: ResourceBudget | None = None, evaluation: Evaluation | None = None
    ) -> bool:
        request = Evaluation.request(budget, evaluation)
        request.observe(
            ("nn_native_demo", self.table.identity),
            states=self.table.state_count,
            transitions=self.table.transition_count,
            bytes=self.table.byte_count,
        )
        mapping = {value: index for index, value in enumerate(self.symbols)}
        indices: list[int] = []
        for symbol in word:
            request.consume(operations=1)
            if symbol not in mapping:
                raise ContractError("Input is outside the executable's symbol domain.")
            indices.append(mapping[symbol])
        return run(self.table, tuple(indices), request)


def _publish(context: Context, program: Program, evaluation: Evaluation) -> None:
    require_immutable((program.symbols, program.observation), evaluation)
    domain = program.observation.input
    if (
        domain.context is not context
        or type(program.symbols) is not tuple
        or any(type(symbol) is not str for symbol in program.symbols)
        or program.observation != acceptor_schema(domain).observation
        or program.table.context_id != context.identity
        or program.table.domain_id != domain.identity
        or context.domain_values(domain) != program.symbols
    ):
        raise ContractError("Executable table and symbol correspondence belong to different domains.")


STAGE = Stage(DefinitionKey("nn_native_demo", "executable"), Program, validate=_publish)


@dataclass(frozen=True, slots=True)
class ProgramIR(IRHandle[Program]):
    pass
