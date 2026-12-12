"""Where shell commands run on each operating system.

Linux and macOS use bash. Windows uses Git Bash when Git for Windows is
installed (commands then behave as they do on Linux) and PowerShell otherwise.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

IS_WINDOWS = os.name == "nt"
SHELL_ENV = "ANVIL_CODE_SHELL"  # "bash" or "powershell" to force one; a path to bash.exe also works
POWERSHELL_UTF8 = (
    "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;"
    "$OutputEncoding=[System.Text.Encoding]::UTF8;"
    "$ProgressPreference='SilentlyContinue';"
)


@dataclass(frozen=True)
class Shell:
    kind: str  # "bash" or "powershell"
    executable: str

    @property
    def label(self) -> str:
        if self.kind == "powershell":
            return "PowerShell"
        return "Git Bash" if IS_WINDOWS else "bash"


def _git_bash_candidates() -> list[Path]:
    candidates: list[Path] = []
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent  # <Git>/cmd/git.exe or <Git>/bin/git.exe
        candidates += [root / "bin" / "bash.exe", root.parent / "bin" / "bash.exe"]
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
        base = os.environ.get(variable)
        if base:
            sub = Path(base) / "Programs" / "Git" if variable == "LocalAppData" else Path(base) / "Git"
            candidates.append(sub / "bin" / "bash.exe")
    found = shutil.which("bash")
    if found and "system32" not in found.lower():  # System32\bash.exe starts WSL, not Git Bash
        candidates.append(Path(found))
    return candidates


@lru_cache(maxsize=1)
def current_shell() -> Shell:
    if not IS_WINDOWS:
        return Shell("bash", "/bin/bash" if os.path.exists("/bin/bash") else (shutil.which("bash") or "/bin/sh"))
    wanted = os.environ.get(SHELL_ENV, "").strip()
    powershell = shutil.which("powershell") or shutil.which("pwsh") or "powershell.exe"
    if wanted.lower() == "powershell":
        return Shell("powershell", powershell)
    if wanted and wanted.lower() != "bash" and Path(wanted).is_file():
        return Shell("bash", wanted)
    for candidate in _git_bash_candidates():
        if candidate.is_file():
            return Shell("bash", str(candidate))
    return Shell("powershell", powershell)


def shell_arguments(command: str, shell: Shell | None = None) -> dict:
    """Keyword arguments for subprocess.Popen / run that execute ``command``
    in the platform's shell, in its own process group, with UTF-8 output."""
    shell = shell or current_shell()
    if not IS_WINDOWS:
        return {"args": command, "shell": True, "executable": shell.executable, "start_new_session": True}
    if shell.kind == "bash":
        args = [shell.executable, "-c", command]
    else:
        args = [shell.executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-Command", POWERSHELL_UTF8 + command]
    return {
        "args": args,
        "shell": False,
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "encoding": "utf-8",
        "errors": "replace",
    }


def shell_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if IS_WINDOWS:
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if current_shell().kind == "bash":
            env.setdefault("MSYS_NO_PATHCONV", "0")
            env.setdefault("LANG", "C.UTF-8")
    env.update(extra or {})
    return env


def kill_process_tree(process: subprocess.Popen, force: bool = False) -> None:
    """Stop a command and everything it started. Raises OSError-family errors
    when the process is already gone, like the calls it replaces."""
    if IS_WINDOWS:
        arguments = ["taskkill", "/PID", str(process.pid), "/T"] + (["/F"] if force else [])
        done = subprocess.run(arguments, capture_output=True, check=False,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode != 0 and not force:
            # console programs ignore the polite request; ask firmly
            subprocess.run(arguments + ["/F"], capture_output=True, check=False,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return
    os.killpg(os.getpgid(process.pid), signal.SIGKILL if force else signal.SIGTERM)


def command_for_shell(program: str, shell: Shell | None = None) -> str:
    """How to write a program path so the shell runs it."""
    shell = shell or current_shell()
    if shell.kind == "powershell":
        return "& '" + program.replace("'", "''") + "'"
    if IS_WINDOWS:
        return "'" + program.replace("\\", "/") + "'"
    import shlex

    return shlex.quote(program)


