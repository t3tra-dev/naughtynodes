"""Cell-aware text, SGR decoration and a small POSIX viewport; no model dependencies."""

import os
import re
import select
import sys
import unicodedata
from collections.abc import Generator
from contextlib import contextmanager
from enum import Enum
from typing import Literal, TextIO


class Style(Enum):
    TITLE = "1"
    MUTED = "2"
    ORIGINAL = "36"
    MINIMIZED = "35"
    ACCEPTING = "1;32"
    SUCCESS = "32"
    FAILURE = "31"
    NOTICE = "33"


_SGR = re.compile(r"(\x1b\[[0-9;]*m)")
_RESET = "\x1b[0m"


def paint(text: str, style: Style, enabled: bool = True) -> str:
    """Decorate already sanitized text with a bounded, renderer-owned SGR sequence."""
    return f"\x1b[{style.value}m{text}{_RESET}" if enabled and text else text


def unstyle(text: str) -> str:
    return _SGR.sub("", text)


def color_enabled(mode: Literal["auto", "always", "never"] = "auto", output: TextIO | None = None) -> bool:
    stream = sys.stdout if output is None else output
    if mode != "auto":
        return mode == "always"
    return stream is not None and stream.isatty() and os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ


def safe(text: str) -> str:
    """Model labels cannot inject terminal controls, newlines or bidi formatting."""
    return "".join(
        f"\\u{ord(char):04x}" if unicodedata.category(char)[0] == "C" or char in "\u2028\u2029" else char
        for char in text
    )


def _width(char: str) -> int:
    if unicodedata.category(char) in ("Mn", "Me"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def cell_width(text: str) -> int:
    return sum(_width(char) for char in unstyle(text))


def crop(text: str, left: int, width: int) -> str:
    """Slice cells, restore SGR at the left boundary, and reset it at the right boundary."""
    if width <= 0:
        return ""
    result: list[str] = []
    active: list[str] = []
    position = 0
    visible = False
    started = styled = False
    for part in _SGR.split(text):
        if _SGR.fullmatch(part):
            if part in ("\x1b[m", _RESET):
                active.clear()
            if part not in ("\x1b[m", _RESET):
                active.append(part)
            if started and position < left + width:
                result.append(part)
                styled = True
        else:
            for char in part:
                size = _width(char)
                if not size:
                    if visible:
                        result.append(char)
                    continue
                end = position + size
                visible = left <= position and end <= left + width
                intersects = end > left and position < left + width
                if intersects and not started:
                    result.extend(active)
                    styled = bool(active)
                    started = True
                if visible:
                    result.append(char)
                elif intersects:
                    result.append(" " * (min(end, left + width) - max(position, left)))
                position = end
                if position > left + width:
                    break
        if position > left + width:
            break
    return "".join(result) + (_RESET if styled else "")


def getch(fd: int, timeout: float = 0.25) -> str | None:
    """Read one key, including CSI/SS3 arrows. The caller owns cbreak mode."""
    if not select.select([fd], [], [], timeout)[0]:
        return None
    first = os.read(fd, 1)
    if not first:
        return "q"
    if first != b"\x1b":
        return first.decode("ascii", errors="ignore")
    sequence = bytearray(first)
    while len(sequence) < 32 and select.select([fd], [], [], 0.05)[0]:
        part = os.read(fd, 1)
        if not part:
            return "q"
        sequence.extend(part)
        if len(sequence) == 2 and part not in (b"[", b"O"):
            break
        if len(sequence) > 2 and 0x40 <= part[0] <= 0x7E:
            break
    return {
        b"\x1b": "q",
        b"\x1b[A": "up",
        b"\x1bOA": "up",
        b"\x1b[B": "down",
        b"\x1bOB": "down",
        b"\x1b[C": "right",
        b"\x1bOC": "right",
        b"\x1b[D": "left",
        b"\x1bOD": "left",
        b"\x1b[5~": "up",
        b"\x1b[6~": "down",
        b"\x1b[H": "home",
        b"\x1bOH": "home",
        b"\x1b[1~": "home",
        b"\x1b[F": "end",
        b"\x1bOF": "end",
        b"\x1b[4~": "end",
    }.get(bytes(sequence), "")


@contextmanager
def _screen(input_: TextIO, output: TextIO) -> Generator[None]:
    import termios
    import tty

    fd = input_.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        output.write("\x1b[?1049h\x1b[?25l")
        output.flush()
        yield
    finally:
        # Restore input even if output has gone away (a closed terminal/pipe).
        try:
            output.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            output.flush()
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, previous)


def show(
    lines: tuple[str, ...], *, paginate: bool = True, input_: TextIO | None = None, output: TextIO | None = None
) -> None:
    input_ = sys.stdin if input_ is None else input_
    output = sys.stdout if output is None else output
    if input_ is None or output is None:
        raise RuntimeError("Terminal inspection requires standard input and output streams.")
    interactive = paginate and os.name == "posix" and os.environ.get("TERM") != "dumb"
    interactive = interactive and input_.isatty() and output.isatty()
    if not interactive:
        output.write("\n".join(lines) + "\n")
        output.flush()
        return
    size = os.get_terminal_size(output.fileno())
    total_width = max(map(cell_width, lines), default=0)
    if total_width < size.columns and len(lines) < size.lines:
        output.write("\n".join(lines) + "\n")
        output.flush()
        return
    x = y = 0
    with _screen(input_, output):
        previous: tuple[int, int, int, int] | None = None
        while True:
            size = os.get_terminal_size(output.fileno())
            width, height = max(1, size.columns - 1), max(1, size.lines - 1)
            x = min(x, max(0, total_width - width))
            y = min(y, max(0, len(lines) - height))
            current = x, y, width, height
            if current != previous:
                rows = [crop(line, x, width) for line in lines[y : y + height]]
                rows.extend("" for _ in range(height - len(rows)))
                status = f"{x + 1},{y + 1} / {total_width},{len(lines)} · ←→↑↓ pages · q/Esc quit"
                frame = (*rows, crop(status, 0, width)) if size.lines > 1 else tuple(rows)
                output.write("\x1b[H\x1b[2J" + "\r\n".join(frame))
                output.flush()
                previous = current
            key = getch(input_.fileno())
            if key in ("q", "Q", "\x04"):
                return
            if key == "left":
                x = max(0, x - max(1, width - 4))
            elif key == "right":
                x = min(max(0, total_width - width), x + max(1, width - 4))
            elif key == "up":
                y = max(0, y - max(1, height - 2))
            elif key == "down":
                y = min(max(0, len(lines) - height), y + max(1, height - 2))
            elif key == "home":
                x = y = 0
            elif key == "end":
                y = max(0, len(lines) - height)
