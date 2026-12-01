"""High-level adjacent-pair rewrite semantics: global rank, then leftmost position."""

from dataclasses import dataclass

from naughtynodes.foundation import Context, DefinitionKey, Evaluation, Snapshot, Stage, Type
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic
from naughtynodes.foundation.evaluation import IRHandle, Ref
from naughtynodes.foundation.ir import Transaction
from naughtynodes.foundation.semantics import Observation
from naughtynodes.foundation.storage import require_immutable
from naughtynodes.semantics.rewrite import ranked_schema
from naughtynodes.transition import MachineSchema


@dataclass(frozen=True, slots=True)
class RankedMerge:
    left: int
    right: int
    output: int
    rank: int


@dataclass(frozen=True, slots=True)
class RankedBody:
    domain: Type[object]
    rules: tuple[RankedMerge, ...]

    @property
    def observation(self) -> Observation | None:
        return ranked_schema(self.domain).observation

    def __post_init__(self) -> None:
        size = self.domain.context.domain_size(self.domain)
        if size is None or type(self.rules) is not tuple:
            raise ContractError("Ranked rules require an immutable rule tuple and finite token domain.")
        pairs: set[tuple[int, int]] = set()
        for rule in self.rules:
            if (
                any(type(token) is not int or not 0 <= token < size for token in (rule.left, rule.right, rule.output))
                or type(rule.rank) is not int
                or rule.rank < 0
                or (rule.left, rule.right) in pairs
            ):
                raise ContractError("Ranked pairs must be unique, in the token domain, and have natural ranks.")
            pairs.add((rule.left, rule.right))

    def rewrite(self, word: tuple[int, ...], evaluation: Evaluation) -> tuple[int, ...]:
        """Independent rescan reference. Each rewrite strictly decreases token count."""
        size = self.domain.context.domain_size(self.domain)
        assert size is not None
        for position, token in enumerate(word):
            evaluation.consume(operations=1)
            if type(token) is not int or not 0 <= token < size:
                message = "Ranked rewrite input is outside the token domain."
                raise ContractError(
                    message, diagnostic=Diagnostic("input-domain", message, (("position", str(position)),))
                )
        result = word
        while True:
            selected: tuple[int, int, RankedMerge] | None = None
            for position in range(len(result) - 1):
                for rule in self.rules:
                    evaluation.consume(operations=1)
                    if (result[position], result[position + 1]) == (rule.left, rule.right):
                        if selected is None or (rule.rank, position) < selected[:2]:
                            selected = rule.rank, position, rule
            if selected is None:
                return result
            _, position, rule = selected
            evaluation.consume(operations=len(result), transitions=1, bytes=4 * (len(result) - 1))
            result = result[:position] + (rule.output,) + result[position + 2 :]


def _publish(context: Context, body: RankedBody, evaluation: Evaluation) -> None:
    if body.domain.context is not context:
        raise ContractError("Ranked body belongs to another context.")
    require_immutable(body, evaluation)


STAGE = Stage(DefinitionKey("naughtynodes", "ranked-rewrite-program"), RankedBody, validate=_publish)


@dataclass(frozen=True, slots=True)
class RankedIR(IRHandle[RankedBody]):
    domain: Type[object]

    @property
    def schema(self) -> MachineSchema:
        return ranked_schema(self.domain)

    def __post_init__(self) -> None:
        if self.reference.stage != STAGE or self.domain.context is not self.context:
            raise ContractError("Ranked programs require their own IR stage and context.")

    def inspect_snapshot(self, evaluation: Evaluation) -> Snapshot[RankedBody]:
        snapshot = super(RankedIR, self).inspect_snapshot(evaluation)
        if snapshot.body.domain != self.domain:
            raise ContractError("Ranked execution changed its token domain.")
        return snapshot

    @staticmethod
    def from_rules(domain: Type[object], rules: tuple[RankedMerge, ...]) -> "RankedIR":
        snapshot = Transaction[RankedBody](domain.context, STAGE, lambda _: None).commit(RankedBody(domain, rules))
        return RankedIR(Ref.ready(domain.context, STAGE, snapshot, lambda _: None), domain)
