"""Command-line model loading; importing a named module follows normal Python semantics."""

import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

from naughtynodes.foundation import Evaluation, ResourceBudget
from naughtynodes.foundation.diagnostics import ContractError, DiagnosticError
from naughtynodes.terminal import color_enabled, safe, show
from naughtynodes.visualization import inspect_model


def load(reference: str) -> object:
    module, separator, name = reference.partition(":")
    if (
        not separator
        or not all(part.isidentifier() for part in module.split("."))
        or not all(part.isidentifier() for part in name.split("."))
    ):
        raise ContractError("Use an importable module and an attribute: package.module:machine")
    try:
        value: object = import_module(module)
        for attribute in name.split("."):
            value = getattr(value, attribute)
        return value
    except Exception as error:
        raise ContractError(f"Cannot load {reference}: {type(error).__name__}: {error}") from error


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="naughtynodes", description="Inspect automata and their verified properties.")
    commands = parser.add_subparsers(dest="command", required=True)
    display = commands.add_parser("show", help="display a machine as a Unicode state diagram")
    display.add_argument("machine", help="importable.module:machine (an object, not a function call)")
    display.add_argument("--no-pager", action="store_true", help="print the complete diagram without keyboard input")
    display.add_argument(
        "--color", choices=("auto", "always", "never"), default="auto", help="ANSI decoration (default: auto)"
    )
    display.add_argument(
        "--max-states", type=_positive, default=10_000, help="inspection state budget (default: 10000)"
    )
    display.add_argument(
        "--max-operations", type=_positive, default=1_000_000, help="inspection work budget (default: 1000000)"
    )
    display.add_argument(
        "--max-bytes", type=_positive, default=64 * 1024 * 1024, help="reported allocation budget (default: 67108864)"
    )
    args = parser.parse_args(argv)
    # Console entry points start in bin/, whereas modules are normally in the user's project.
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    try:
        request = Evaluation(
            ResourceBudget(
                max_operations=args.max_operations,
                max_states=args.max_states,
                max_transitions=100_000,
                max_bytes=args.max_bytes,
            )
        )
        lines = inspect_model(load(args.machine), args.machine, request, color=color_enabled(args.color))
        show(lines, paginate=not args.no_pager)
    except BrokenPipeError:
        # Avoid a second failing flush during interpreter shutdown, e.g. show | head.
        descriptor = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(descriptor, sys.stdout.fileno())
        finally:
            os.close(descriptor)
        return 0
    except KeyboardInterrupt:
        return 130
    except DiagnosticError as error:
        print(f"naughtynodes: {safe(str(error))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
