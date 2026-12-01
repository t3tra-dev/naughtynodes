"""The independent module's exception and resource boundary, without IR dependencies."""

from naughtynodes.foundation import Evaluation
from naughtynodes.foundation.diagnostics import ContractError, Diagnostic, ResourceLimit
from nn_native_demo._dense import DenseTable, Failure, failure_limited, failure_operations


def run(table: DenseTable, word: tuple[int, ...], evaluation: Evaluation) -> bool:
    for label in word:
        evaluation.consume(operations=1)
        if type(label) is not int or not 0 <= label <= (1 << 32) - 1:
            raise ContractError("Dense input indices must fit uint32.")
    try:
        limit = evaluation.remaining.max_operations
        result = table.run(word, None if limit is None else min(limit, (1 << 64) - 1))
    except Failure as error:
        used = failure_operations(error)
        evaluation.consume(operations=used)
        diagnostic = Diagnostic("nn-native-demo", str(error), (("operations", str(used)),))
        evaluation.record(diagnostic)
        kind = ResourceLimit if failure_limited(error) else ContractError
        raise kind(str(error), diagnostic=diagnostic) from error
    evaluation.consume(operations=result.operations)
    return result.accepted
