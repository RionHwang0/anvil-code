"""Terminal clipboard and mouse-mode compatibility helpers."""
from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess
import sys
from typing import Mapping


FALSE_VALUES = {"0", "false", "no", "off"}
TERMINAL_MODE_RESET = (
    "\x1b[?1000l"
    "\x1b[?1002l"
    "\x1b[?1003l"
    "\x1b[?1006l"
    "\x1b[?1015l"
    "\x1b[?1004l"
    "\x1b[?2004l"
    "\x1b[?25h"
)


@dataclass(frozen=True)
class ClipboardResult:
    copied: bool
    method: str | None = None


def restore_terminal_modes(stream: object | None = None) -> bool:
    """Best-effort cleanup when a full-screen TUI exits unexpectedly."""
    target = sys.stdout if stream is None else stream
    write = getattr(target, "write", None)
    flush = getattr(target, "flush", None)
    if not callable(write):
        return False
    try:
        write(TERMINAL_MODE_RESET)
        if callable(flush):
            flush()
    except (OSError, ValueError):
        return False
    return True


def copy_with_system_clipboard(
    text: str,
    *,
    environ: Mapping[str, str] | None = None,
    platform_name: str | None = None,
    timeout: float = 2.0,
) -> ClipboardResult:
    """Copy through an available local clipboard command without a shell."""
    env = dict(os.environ if environ is None else environ)
    current_platform = platform_name if platform_name is not None else sys.platform
    command: list[str] | None = None
    method: str | None = None

    if current_platform == "darwin" and shutil.which("pbcopy"):
        command = ["pbcopy"]
        method = "pbcopy"
    elif current_platform.startswith("linux"):
        if env.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
            command = ["wl-copy"]
            method = "wl-copy"
        elif env.get("DISPLAY") and shutil.which("xclip"):
            command = ["xclip", "-selection", "clipboard"]
            method = "xclip"
        elif env.get("DISPLAY") and shutil.which("xsel"):
            command = ["xsel", "--clipboard", "--input"]
            method = "xsel"

    elif current_platform == "win32" and shutil.which("clip"):
        try:  # clip.exe reads UTF-16 text
            subprocess.run(["clip"], input=text.encode("utf-16"), check=True, timeout=timeout,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return ClipboardResult(False, "clip")
        return ClipboardResult(True, "clip")

    if command is None:
        return ClipboardResult(False)
    try:
        subprocess.run(
            command,
            input=text,
            text=True,
            check=True,
            timeout=timeout,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return ClipboardResult(False, method)
    return ClipboardResult(True, method)
