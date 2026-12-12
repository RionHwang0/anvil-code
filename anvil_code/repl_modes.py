"""Core runtime policy for the REPL's permission modes."""
from contextvars import ContextVar
from pathlib import Path

READ_ONLY_TOOLS = frozenset({
    "Read", "Glob", "Grep", "LS", "TaskOutput", "TodoWrite", "AskUserQuestion", "ExitPlanMode",
})
PLAN_ONLY_TOOLS = frozenset({"ExitPlanMode"})
permission_mode: ContextVar[str] = ContextVar("repl_permission_mode", default="default")

# While the screen runs a turn, nothing may ask on the terminal itself: the
# screen owns it. Tools run on several threads, so this is a plain counter.
_screen_turns = 0


def screen_turn_started() -> None:
    global _screen_turns
    _screen_turns += 1


def screen_turn_finished() -> None:
    global _screen_turns
    _screen_turns = max(0, _screen_turns - 1)


def screen_turn_active() -> bool:
    return _screen_turns > 0


def accepts_workspace_edit(kind: str, subject: str, pattern: str, workspace: Path) -> bool:
    # Only waive the REPL's generic edit prompt. Keep explicit ask/deny rules.
    if kind not in {"write", "edit"} or pattern != "*":
        return False
    try:
        return Path(subject).resolve().is_relative_to(workspace.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


