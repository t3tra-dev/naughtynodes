"""Fixed regular rules, input length and chunk size; reported bytes are separate from process peak RSS."""

import argparse
import json
import subprocess
import sys
from time import perf_counter

from naughtynodes.algebra import FiniteSymbols
from naughtynodes.algebraic import LanguageBuilder
from naughtynodes.foundation import Evaluation
from naughtynodes.models import Lexer


def measure(length: int, chunk: int) -> dict[str, int | float | None]:
    domain = FiniteSymbols(tuple("ab"))
    with LanguageBuilder(input_domain=domain) as b:
        a = b.symbol("a")
        pattern = b.finish(b.concat(b.concat(a, b.star(a)), b.symbol("b")))
    with Lexer.builder(input_domain=domain) as b:
        b.rule("short", ("a",))
        b.rule("long", pattern)
        lexer = b.finish()
    word = "a" * length
    request = Evaluation()
    start = perf_counter()
    stream = lexer.stream(evaluation=request) if chunk else None
    if stream is not None:
        stream.feed(())  # Materialize once before measuring input traversal.
    else:
        lexer.tokenize((), evaluation=request)
    setup = perf_counter() - start
    before = request.usage
    start = perf_counter()
    if stream is not None:
        tokens = 0
        for offset in range(0, length, chunk):
            tokens += len(stream.feed(word[offset : offset + chunk]).tokens)
        tokens += len(stream.finish().tokens)
    else:
        tokens = len(lexer.tokenize(word, evaluation=request).tokens)
    elapsed = perf_counter() - start
    assert tokens == length
    peak_bytes: int | None = None
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak * (1 if sys.platform == "darwin" else 1024))
    return {
        "input_length": length,
        "chunk_size": chunk,
        "setup_seconds": setup,
        "query_seconds": elapsed,
        "operations": request.usage.operations - before.operations,
        "reported_query_bytes": request.usage.bytes - before.bytes,
        "process_peak_rss_bytes": peak_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, nargs=2)
    args = parser.parse_args()
    if args.case:
        print(json.dumps(measure(*args.case)))
        return
    rows: list[object] = []
    for size in (1000, 10000):
        for chunk in (0, 1, 128):
            result = subprocess.run(
                [sys.executable, __file__, "--case", str(size), str(chunk)], capture_output=True, text=True, check=True
            )
            rows.append(json.loads(result.stdout))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
