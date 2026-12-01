"""Real PTYs verify input decoding, page movement, resize and terminal restoration."""

import os
import re
import select
import signal
import struct
import subprocess
import sys
from pathlib import Path
from time import monotonic

import pytest

from naughtynodes.terminal import getch

pytestmark = pytest.mark.skipif(os.name != "posix", reason="termios/tty requires POSIX")


def read_until(fd: int, marker: bytes) -> bytes:
    data = bytearray()
    deadline = monotonic() + 10
    while marker not in data and monotonic() < deadline:
        if select.select([fd], [], [], 0.1)[0]:
            data.extend(os.read(fd, 65536))
    assert marker in data, bytes(data)
    return bytes(data)


def test_arrow_and_eof_decoding() -> None:
    read, write = os.pipe()
    try:
        for sequence, key in ((b"\x1b[A", "up"), (b"\x1bOD", "left"), (b"\x1b[6~", "down"), (b"q", "q")):
            os.write(write, sequence)
            assert getch(read) == key
        assert getch(read, 0) is None
        os.close(write)
        write = -1
        assert getch(read) == "q"
    finally:
        os.close(read)
        if write >= 0:
            os.close(write)


@pytest.mark.parametrize("interrupt", (False, True))
def test_pagination_resize_and_exit_restore_termios(interrupt: bool) -> None:
    import fcntl
    import termios

    master, slave = os.openpty()
    process: subprocess.Popen[bytes] | None = None
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 18, 48, 0, 0))
        original = termios.tcgetattr(slave)
        process = subprocess.Popen(
            [sys.executable, "-m", "naughtynodes", "show", "examples.showcase:acceptor"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={**{key: value for key, value in os.environ.items() if key != "NO_COLOR"}, "TERM": "xterm-256color"},
        )
        first = read_until(master, b"pages")
        assert b"\x1b[?1049h" in first and b"1,1 /" in first
        assert b"\x1b[36m" in first  # Decorated original frame.
        assert not termios.tcgetattr(slave)[3] & termios.ICANON
        os.write(master, b"\x1b[C")
        right = read_until(master, b"pages")
        assert b"\x1b[35m" in right  # Clipped minimization frame restores its active SGR.
        coordinates = re.findall(rb"(\d+),(\d+) /", right)
        assert int(coordinates[-1][0]) > 1 and int(coordinates[-1][1]) == 1
        os.write(master, b"\x1b[B")
        down = read_until(master, b"pages")
        assert int(re.findall(rb"(\d+),(\d+) /", down)[-1][1]) > 1
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 20, 64, 0, 0))
        resized = read_until(master, b"pages")
        assert int(re.findall(rb"(\d+),(\d+) /", resized)[-1][0]) < int(coordinates[-1][0])
        if interrupt:
            process.send_signal(signal.SIGINT)
        else:
            os.write(master, b"q")
        assert process.wait(timeout=10) == (130 if interrupt else 0)
        assert b"\x1b[0m\x1b[?25h\x1b[?1049l" in read_until(master, b"\x1b[?1049l")
        restored = termios.tcgetattr(slave)
        # Darwin itself sets PENDIN when restoring canonical mode, even with no viewer involved.
        restored[3] &= ~termios.PENDIN
        original[3] &= ~termios.PENDIN
        assert restored == original
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
        os.close(slave)


def test_console_script_searches_the_working_directory(tmp_path: Path) -> None:
    (tmp_path / "my_machine.py").write_text(
        "from naughtynodes.algebra import FiniteSymbols\n"
        "from naughtynodes.models import ExistentialAcceptor\n"
        "with ExistentialAcceptor.builder(input_domain=FiniteSymbols(('x',))) as b:\n"
        "    q = b.state()\n    b.set_initial(q)\n    b.set_final(q)\n    machine = b.finish()\n"
    )
    script = Path(sys.executable).parent / "naughtynodes"
    result = subprocess.run(
        [str(script), "show", "my_machine:machine"], cwd=tmp_path, text=True, capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert "my_machine:machine" in result.stdout and "1 states" in result.stdout
    assert "\x1b" not in result.stdout


def test_closed_output_pipe_exits_without_a_shutdown_traceback() -> None:
    process = subprocess.Popen(
        [sys.executable, "-m", "naughtynodes", "show", "examples.showcase:acceptor"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    process.stdout.close()
    assert process.wait(timeout=10) == 0
    assert process.stderr.read() == b""
    process.stderr.close()
