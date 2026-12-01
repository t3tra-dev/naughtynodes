"""Run wheel tests from their source root, including across Windows drives."""

import subprocess
import sys
from pathlib import Path


def main() -> int:
    # cibuildwheel's test venv can live on a different Windows drive from the
    # extracted sdist; cmd.exe's plain `cd` would not switch the active drive.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "examples/native_extension/tests", *sys.argv[1:]],
        cwd=Path(__file__).resolve().parents[1],
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
