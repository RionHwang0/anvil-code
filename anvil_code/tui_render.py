"""Drawing helpers for the screen: markdown, previews, small text checks."""
from __future__ import annotations

import io
import os
import shutil
from anvil_code.image_input import pasted_image_paths
from anvil_code.runtime_logging import logger
from anvil_code.tui_format import (
    escape_markup,
    display_width,
)
from rich.console import Console
from rich.markdown import Heading, Markdown
from rich.text import Text


class AgentHeading(Heading):
    """Left-aligned bold headings; the default centers them in a panel."""

    def __rich_console__(self, console, options):
        text = self.text
        text.justify = "left"
        text.stylize("bold")
        yield text

class AgentMarkdown(Markdown):
    elements = {**Markdown.elements, "heading_open": AgentHeading}

def render_markdown(source: str, width: int, bullet: bool) -> Text:
    """Render Markdown to styled text so the terminal selection still works."""
    console = Console(
        width=max(20, width),
        file=io.StringIO(),
        force_terminal=True,
        color_system="truecolor",
        legacy_windows=False,
    )
    try:
        segments = list(console.render(AgentMarkdown(source, code_theme="ansi_dark", hyperlinks=False)))
    except Exception:
        logger.debug("Markdown rendering failed; showing plain text", exc_info=True)
        segments = []
    body = Text()
    if segments:
        for segment in segments:
            if segment.control:
                continue
            body.append(segment.text, segment.style)
    else:
        body.append(source)
    lines = [line for line in body.split("\n")]
    while lines and not lines[-1].plain.strip():
        lines.pop()
    while lines and not lines[0].plain.strip():
        lines.pop(0)
    result = Text()
    for index, line in enumerate(lines):
        line.rstrip()
        if index:
            result.append("\n")
        result.append("⏺ " if (index == 0 and bullet) else "  ")
        result.append_text(line)
    if not lines:
        result.append("⏺ " if bullet else "  ")
    return result

def open_fence_prefix(text: str) -> str:
    """Return the opening fence line when ``text`` ends inside a code block."""
    opener = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            opener = "" if opener else stripped
    return opener + "\n" if opener else ""

def render_permission_preview(preview: str) -> str:
    preview_lines = preview.splitlines()
    content_width = max(40, min(112, shutil.get_terminal_size((100, 40)).columns - 10))

    def fill_line(line: str) -> str:
        return line + (" " * max(0, content_width - display_width(line)))

    rendered: list[str] = []
    for line in preview_lines:
        if line.startswith(("--- ", "+++ ")):
            # The file is named in the prompt's heading.
            continue
        if line.startswith("@@"):
            escaped = escape_markup(line)
            rendered.append(f"[bold #60a5fa]{escaped}[/]")
        elif line.startswith("+") and not line.startswith("+++"):
            escaped = escape_markup(fill_line(line))
            rendered.append(f"[#d8ffe5 on #12452a]{escaped}[/]")
        elif line.startswith("-") and not line.startswith("---"):
            escaped = escape_markup(fill_line(line))
            rendered.append(f"[#ffe0e0 on #5a1f1f]{escaped}[/]")
        elif line.startswith(("+++", "---")):
            escaped = escape_markup(line)
            rendered.append(f"[#93c5fd]{escaped}[/]")
        elif "permission preview truncated" in line or "lines hidden" in line:
            escaped = escape_markup(line)
            rendered.append(f"[yellow]{escaped}[/]")
        elif line.startswith(" "):
            escaped = escape_markup(line)
            rendered.append(f"[#94a3b8]{escaped}[/]")
        else:
            escaped = escape_markup(line)
            rendered.append(escaped)
    return "\n".join(rendered)

def dashed_rule(label: str = "") -> str:
    if label:
        return f"[dim]╶─── {escape_markup(label)} {'─' * 48}╴[/]"
    return f"[dim]╶{'─' * 64}╴[/]"

def is_probable_image_path_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 4096:
        return False
    lowered = stripped.lower()
    return any(
        suffix in lowered
        for suffix in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic")
    )

def is_pure_image_paste_text(text: str) -> bool:
    if not is_probable_image_path_text(text):
        return False
    try:
        paths = pasted_image_paths(text, os.getcwd())
    except Exception:
        return False
    return bool(paths)

def tool_activity(name: str) -> str:
    return {
        "Read": "Reading",
        "Write": "Writing",
        "Edit": "Editing",
        "ApplyPatch": "Patching",
        "Bash": "Running",
        "Grep": "Searching",
        "Glob": "Finding files",
        "LS": "Listing",
    }.get(name, f"Running {name}")

def permission_question(kind: str, subject: str) -> str:
    normalized = kind.strip().lower()
    name = os.path.basename(subject.rstrip(os.sep)) or subject
    if normalized == "write":
        return f"Do you want to create or overwrite {name}?"
    if normalized in {"edit", "apply_patch"}:
        return f"Do you want to make this edit to {name}?"
    if normalized in {"bash", "shell", "command"}:
        return "Do you want to run this command?"
    return "Do you want to proceed?"
