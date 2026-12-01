"""An out-of-tree package adds operations, lowering rules, kernels, and a backend."""

import json
import shutil
import subprocess
from dataclasses import replace

import pytest
from nn_demo import JavaScriptModule, kernels, language_rules, twice, twice_schema

from naughtynodes import automata, compiler
from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import AlgebraicIR
from naughtynodes.algebraic.operations import language_ops
from naughtynodes.algebraic.repr import STAGE as ALGEBRAIC_STAGE
from naughtynodes.algorithms import Kernel, Kernels
from naughtynodes.foundation.diagnostics import (
    ConstructionError,
    ContractError,
    MissingImplementation,
    PreconditionError,
    ResourceLimit,
)
from naughtynodes.foundation.evaluation import Evaluation, ResourceBudget
from naughtynodes.foundation.ir import RegionBuilder, Snapshot
from naughtynodes.foundation.registry import DefinitionKey
from naughtynodes.machine import MachineIR
from naughtynodes.machine.lowering.from_algebraic import lower
from naughtynodes.machine.lowering.from_algebraic.rules import LanguageLowerings, LanguageRule
from naughtynodes.machine.opt import DETERMINIZE, determinize
from naughtynodes.machine.repr import STAGE, MachineBody
from naughtynodes.models import ExistentialAcceptor
from naughtynodes.properties import Checkers, Deterministic
from naughtynodes.semantics.acceptance import acceptor_schema


def test_external_package_supplies_op_lowering_kernel_and_backend(alphabet: FiniteSymbols[str]) -> None:
    source = twice(alphabet, "0")
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(compiler.lower(source, to=MachineIR))
    host = compiler.Compiler(language_rules=language_rules(alphabet))
    nfa = ExistentialAcceptor(alphabet, host.lower(source, to=MachineIR))
    assert nfa.accepts(("0", "0")) and not nfa.accepts(("0",))
    events: list[str] = []
    dispatch = kernels(events)
    dfa = determinize(nfa.ir, kernels=dispatch)
    assert ExistentialAcceptor(alphabet, dfa).accepts(("0", "0"))
    assert events == []  # Refuted determinism skips the conditional fast path.
    copy = determinize(dfa, kernels=dispatch)
    assert ExistentialAcceptor(alphabet, copy).accepts(("0", "0"))
    assert events == ["deterministic fast path"]
    assert isinstance(automata.equivalent(nfa, ExistentialAcceptor(alphabet, copy)), automata.Equivalent)
    artifact = host.compile(source, target=JavaScriptModule())
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to verify the external JavaScript backend.")
    script = artifact + "console.log(JSON.stringify([pattern.test('00'), pattern.test('0'), pattern.test('000')]));"
    script = script.replace("export default ", "const pattern = ")
    result = subprocess.run([node, "--input-type=module", "-e", script], check=True, text=True, capture_output=True)
    assert json.loads(result.stdout) == [True, False, False]


def test_rule_registry_is_frozen_in_plans_and_checks_exact_schemas(alphabet: FiniteSymbols[str]) -> None:
    rules = LanguageLowerings()
    source = twice(alphabet, "0")
    pending = lower(source, rules=rules)
    ops = language_ops(alphabet.type)
    rule = LanguageRule(twice_schema(alphabet), lambda b, values, attrs: b.emit(b.ops.concat, *values, *values))
    rules.register(rule)
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(pending)
    assert ExistentialAcceptor(alphabet, lower(source, rules=rules)).accepts(("0", "0"))
    with pytest.raises(ContractError, match="already"):
        rules.register(rule)
    changed = replace(rule.schema, operands=())
    builder = RegionBuilder(alphabet.context, ALGEBRAIC_STAGE)
    root = builder.emit(changed)
    expression = AlgebraicIR.from_region(builder.finish(), root, acceptor_schema(alphabet.type))
    with pytest.raises(MissingImplementation):
        Evaluation().snapshot(lower(expression, rules=rules))
    foreign = RegionBuilder(alphabet.context, ALGEBRAIC_STAGE)
    foreign_value = foreign.emit(ops.epsilon)
    invalid = LanguageLowerings()
    invalid.register(LanguageRule(rule.schema, lambda b, values, attrs: foreign_value))
    with pytest.raises(ConstructionError, match="another region"):
        Evaluation().snapshot(lower(source, rules=invalid))


def test_generated_language_rules_compose_and_fail_transactionally(alphabet: FiniteSymbols[str]) -> None:
    twice = twice_schema(alphabet)
    quadruple = replace(twice, definition=DefinitionKey("tests", "quadruple-language"))
    rules = language_rules(alphabet)
    rules.register(LanguageRule(quadruple, lambda b, args, _a: b.emit(twice, b.emit(twice, args[0]))))
    builder = RegionBuilder(alphabet.context, ALGEBRAIC_STAGE)
    ops = language_ops(alphabet.type)
    atom = builder.emit(ops.symbol, attributes=(("index", 0),))
    root = builder.emit(quadruple, atom)
    source = AlgebraicIR.from_region(builder.finish(), root, acceptor_schema(alphabet.type))
    original = Evaluation().snapshot(source)
    pending = lower(source, rules=rules)
    for budget in (ResourceBudget(max_bytes=0), ResourceBudget(max_bytes=2048)):
        with pytest.raises(ResourceLimit):
            Evaluation(budget).snapshot(pending)
        assert not pending.reference.cached
    lowered = ExistentialAcceptor(alphabet, pending)
    assert lowered.accepts(("0",) * 4) and not lowered.accepts(("0",) * 2)

    cyclic = LanguageLowerings()
    cyclic.register(LanguageRule(twice, lambda b, args, _a: b.emit(quadruple, args[0])))
    cyclic.register(LanguageRule(quadruple, lambda b, args, _a: b.emit(twice, args[0])))
    failed = lower(source, rules=cyclic)
    with pytest.raises(MissingImplementation, match="Cyclic normalization"):
        Evaluation().snapshot(failed)
    assert not failed.reference.cached and Evaluation().snapshot(source) is original

    # Newly emitted operations must belong to the registered Algebraic vocabulary.
    undeclared = replace(twice, definition=DefinitionKey("tests", "undeclared"))
    bad = LanguageLowerings()
    bad.register(LanguageRule(quadruple, lambda b, args, _a: b.emit(undeclared, args[0])))
    with pytest.raises(ContractError, match="declared algebraic"):
        Evaluation().snapshot(lower(source, rules=bad))


def test_kernel_selection_rejects_ambiguity_and_unproven_prerequisites(acceptor: ExistentialAcceptor[str]) -> None:
    dispatch = Kernels[MachineBody, None, Snapshot[MachineBody]](DETERMINIZE.definition, STAGE)
    unused: list[str] = []
    builtins = kernels(unused)
    conditional = Kernel[MachineBody, None, Snapshot[MachineBody]](
        DefinitionKey("tests", "conditional"),
        lambda snapshot: True,
        lambda snapshot, arg, evaluation: builtins.run(acceptor.ir, arg, evaluation),
        requires=(Deterministic,),
    )
    dispatch.register(conditional)
    with pytest.raises(PreconditionError):
        Evaluation().snapshot(determinize(acceptor.ir, kernels=dispatch, checkers=Checkers()))
    dispatch.register(replace(conditional, definition=DefinitionKey("tests", "duplicate")))
    with pytest.raises(ContractError, match="Ambiguous"):
        Evaluation().snapshot(determinize(acceptor.ir, kernels=dispatch))
    assert unused == []
