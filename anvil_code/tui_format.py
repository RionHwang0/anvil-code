"""Pure formatting helpers for the terminal UI."""
from __future__ import annotations

import os
import re
import unicodedata


ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def strip_ansi(text: str) -> str:
    """Remove terminal color and cursor codes that tools print."""
    return ANSI_ESCAPE_RE.sub("", text) if "\x1b" in text else text


def escape_markup(text: object) -> str:
    """Make arbitrary text safe to place inside Textual markup.

    Tool output is full of square brackets (progress bars, "[1m", lists). The
    library escapers leave some of those to be read as tags, which aborts
    rendering; here every opening bracket is neutralized.
    """
    cleaned = strip_ansi(str(text)).replace("[", "\\[")
    if cleaned.endswith("\\"):
        cleaned += "\u200b"  # keep a trailing backslash from escaping what follows
    return cleaned


def prompt_guide(app_name: str, value: str) -> str:
    if value:
        return ""
    return f"Ask {app_name} · / commands · @ files · ! shell"


def truncate_middle_path(path: str, width: int) -> str:
    if len(path) <= width:
        return path
    if width <= 8:
        return path[-width:]
    parts = path.split(os.sep)
    if len(parts) <= 2:
        return path[: max(1, width - 1)] + "…"
    tail = parts[-1] or parts[-2]
    head = parts[0]
    candidate = f"{head}{os.sep}…{os.sep}{tail}"
    if len(candidate) <= width:
        return candidate
    return f"…{os.sep}{tail[-max(1, width - 3):]}"


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in ("F", "W") else 1 for char in text)


def pad_display(text: str, width: int) -> str:
    return text + (" " * max(0, width - display_width(text)))


def permission_title(kind: str, subject: str) -> str:
    normalized = kind.strip().lower()
    lowered_subject = subject.strip().lower()
    editable_suffixes = (".py", ".js", ".ts", ".tsx", ".md", ".json", ".yaml", ".yml", ".html", ".css")
    if normalized in {"write", "edit", "apply_patch"} or lowered_subject.endswith(editable_suffixes):
        if normalized == "write":
            return "Write file"
        if normalized == "apply_patch":
            return "Apply patch"
        return "Edit file"
    if normalized in {"bash", "shell", "command"}:
        return "Run command"
    if normalized == "read":
        return "Read file"
    return "Use tool"


def home_relative(path: str) -> str:
    home = os.path.expanduser("~")
    if path == home:
        return "~"
    if home and path.startswith(home + os.sep):
        return "~" + path[len(home):]
    return path


def welcome_text(
    app_name: str,
    tool_warning_count: int,
    additional_dir_count: int,
    model: str = "",
    cwd: str = "",
) -> str:
    """Identity block shown once at the top of the transcript."""
    logo = ["▄▄▄██████▄", "   ▀███▀  ", "  ▄█████▄ "]
    location = home_relative(cwd or os.getcwd())
    if display_width(location) > 60:
        location = "…" + os.sep + os.sep.join(location.split(os.sep)[-3:])
    if additional_dir_count:
        location += f"  [dim]+{additional_dir_count} extra dir(s)[/]"
    details = [
        f"[bold]{app_name}[/]",
        f"[dim]{model}[/]" if model else "[dim]Interactive coding assistant[/]",
        f"[dim]{location}[/]",
    ]
    width = max(display_width(line) for line in logo)
    rows = [f"[#60a5fa]{pad_display(logo[index], width)}[/]  {details[index]}" for index in range(len(logo))]
    if tool_warning_count:
        rows.append(f"[yellow]{tool_warning_count} tool warning(s)[/] [dim]see /doctor[/]")
    rows.append("[dim]/help for commands · ? for shortcuts[/]")
    return "\n".join(rows)


def format_count(value: int) -> str:
    """Compact token counts: 950, 1.2k, 34k, 1.2m."""
    number = max(0, int(value))
    if number < 1000:
        return str(number)
    if number < 10_000:
        return f"{number / 1000:.1f}k"
    if number < 1_000_000:
        return f"{number // 1000}k"
    return f"{number / 1_000_000:.1f}m"


def format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    minutes, rest = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {rest}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m"


def tool_call_text(name: str, preview: str = "", width: int = 96) -> tuple[str, str]:
    """Split a tool call into its name and a one-line argument summary."""
    cleaned = " ".join(str(preview or "").split())
    if len(cleaned) > width:
        cleaned = cleaned[: width - 1] + "…"
    return name, cleaned


def result_summary(detail: str, width: int = 96, tool: str = "") -> str:
    """One line describing a tool result; the full text stays behind ctrl+o."""
    lines = [line for line in str(detail or "").splitlines() if line.strip()]
    if not lines:
        return ""
    count = len(str(detail).splitlines())
    if tool == "Read" and count > 1:
        return f"Read {count} lines (ctrl+o to expand)"
    if tool in {"Grep", "Glob", "LS"} and count > 1:
        noun = "lines" if tool == "Grep" else "entries"
        return f"Found {count} {noun} (ctrl+o to expand)"
    first = " ".join(lines[0].split())
    suffix = f" … +{len(lines) - 1} lines (ctrl+o to expand)" if len(lines) > 1 else ""
    room = max(16, width - len(suffix))
    if len(first) > room:
        first = first[: room - 1] + "…"
    return first + suffix


def display_path(path: str, cwd: str | None = None) -> str:
    """Workspace-relative when inside the workspace, home-relative otherwise."""
    base = (cwd or os.getcwd()).rstrip(os.sep)
    if base and path.startswith(base + os.sep):
        return path[len(base) + 1:]
    return home_relative(path)


def shorten_workspace_paths(text: str, cwd: str | None = None) -> str:
    base = (cwd or os.getcwd()).rstrip(os.sep)
    if not base or base == os.sep:
        return text
    real = os.path.realpath(base)
    for prefix in {base, real}:
        text = text.replace(prefix + os.sep, "")
    return text


def split_tool_diff(detail: str) -> tuple[str, list[str]]:
    """Separate a tool result into its message and the unified diff it carries."""
    marker = "\nDiff:\n"
    if marker not in detail:
        return detail, []
    message, _, diff = detail.partition(marker)
    lines = [
        line for line in diff.splitlines()
        if line.strip() and not line.startswith(("--- ", "+++ "))
    ]
    return message, lines


def parse_command_catalog(help_text: str, described_text: str = "") -> list[tuple[str, str]]:
    """Build the slash-command menu from the runtime's own help output."""
    descriptions: dict[str, str] = {}
    for line in str(described_text or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].startswith("/"):
            descriptions.setdefault(parts[0], parts[1].strip())
    catalog: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line in str(help_text or "").splitlines():
        if not line.startswith(" "):
            continue
        for item in line.split("  "):
            item = item.strip()
            if not item.startswith("/"):
                continue
            name, _, usage = item.partition(" ")
            if len(name) < 2 or name in seen or not all(ch.isalnum() or ch in "-_?" for ch in name[1:]):
                continue
            seen.add(name)
            catalog.append((name, descriptions.get(name) or usage.strip()))
    for name, description in descriptions.items():
        if name not in seen:
            seen.add(name)
            catalog.append((name, description))
    return catalog


def match_commands(catalog: list[tuple[str, str]], typed: str, limit: int = 8) -> list[tuple[str, str]]:
    """Exact match first, then prefix matches, then substring matches."""
    needle = typed.lower()
    exact = [item for item in catalog if item[0].lower() == needle]
    prefix = [item for item in catalog if item[0].lower().startswith(needle) and item not in exact]
    inner = [
        item for item in catalog
        if needle[1:] and needle[1:] in item[0].lower() and item not in exact and item not in prefix
    ]
    return (exact + prefix + inner)[:limit]


SHORTCUT_ROWS = (
    ("! for shell command", "shift+tab to cycle modes", "ctrl+o to expand tool output"),
    ("/ for commands", "\\⏎ or ctrl+j for newline", "ctrl+l to clear the screen"),
    ("@ for file paths", "esc to interrupt", "ctrl+y to copy last response"),
    ("↑/↓ for history", "pgup/pgdn to scroll", "ctrl+c twice to exit"),
)


def shortcuts_text() -> str:
    widths = [max(display_width(row[index]) for row in SHORTCUT_ROWS) + 4 for index in range(3)]
    return "\n".join(
        "".join(pad_display(cell, widths[index]) for index, cell in enumerate(row)).rstrip()
        for row in SHORTCUT_ROWS
    )


