"""Path expansion and workspace-scope checks."""
from __future__ import annotations
from anvil_code.prompt_sections import format_instruction_context
from anvil_code.prompt_sections import project_instruction_candidates
from anvil_code.prompt_sections import instruction_search_dirs

import os
import tempfile
from pathlib import Path

from anvil_code.file_utils import (
    find_fuzzy_edit_candidate,
    truncate_output_with_metadata,
    write_text_preserve_newlines,
)
from anvil_code.path_utils import (
    expand_path as package_expand_path,
    path_permission_scope,
    suggest_path_under_cwd as package_suggest_path_under_cwd,
    workspace_roots,
)
from anvil_code.app import (
    runtime_env,
    config_store,
)


# ── 경로 헬퍼 (Source-Code utils/path.ts 기반) ───────────────────────────────

def expand_path(path: str, base_dir: str = None) -> str:
    return package_expand_path(path, base_dir)


def _workspace_roots() -> list[Path]:
    return workspace_roots(os.getcwd(), config_store.load_config().get("additionalWorkingDirectories", []))


def _path_permission_scope(subject: str) -> dict[str, object]:
    return path_permission_scope(subject, _workspace_roots())

def suggest_path_under_cwd(requested_path: str) -> str | None:
    return package_suggest_path_under_cwd(requested_path, os.getcwd())


def _truncate_output_with_metadata(
    text: str,
    prefix: str = "tool-output",
    max_chars: int | None = None,
) -> tuple[str, dict | None]:
    limit = max_chars or config_store.configured_int(["toolOutput", "maxChars"], runtime_env.MAX_TOOL_OUTPUT_CHARS)
    output_dir = Path(tempfile.gettempdir()) / runtime_env.APP_DIR_NAME / "outputs"
    return truncate_output_with_metadata(text, output_dir, limit, prefix)


def _truncate_output(text: str, prefix: str = "tool-output", max_chars: int | None = None) -> str:
    truncated, _metadata = _truncate_output_with_metadata(text, prefix, max_chars)
    return truncated


def _write_text_preserve_newlines(path: str, content: str) -> None:
    write_text_preserve_newlines(path, content)


def _find_fuzzy_edit_candidate(
    content: str,
    old_str: str,
    threshold: float = 0.92,
    min_gap: float = 0.03,
) -> tuple[str, float] | None:
    # Only whitespace differences (indentation, spacing, trailing spaces) are
    # bridged. Text that merely resembles old_string is never replaced.
    candidate = find_fuzzy_edit_candidate(content, old_str, threshold, min_gap)
    if candidate and "".join(candidate[0].split()) != "".join(old_str.split()):
        return None
    return candidate


PROJECT_INSTRUCTION_FILENAMES = ("ANVIL_CODE.md", "ASSISTANT.md", "AGENTS.md")


MAX_READ_INSTRUCTION_ATTACHMENTS = 3


MAX_READ_INSTRUCTION_CHARS = 2_000


def instruction_search_dirs_from_cwd(directory: str) -> list[Path]:
    return instruction_search_dirs(directory, os.getcwd())


def instruction_context_for_path(path: str) -> str:
    target = Path(path)
    directory = str(target if target.is_dir() else target.parent)
    instruction_paths: list[Path] = []
    for _filename, candidate in project_instruction_candidates(
        instruction_search_dirs_from_cwd(directory),
        PROJECT_INSTRUCTION_FILENAMES,
    ):
        instruction_paths.append(candidate)
    previews: list[dict[str, object]] = []
    for instruction_path in instruction_paths:
        if len(previews) >= MAX_READ_INSTRUCTION_ATTACHMENTS:
            break
        try:
            raw = instruction_path.read_text(encoding="utf-8-sig")
        except Exception as e:
            previews.append({"path": instruction_path, "error": str(e)})
            continue
        content = raw.strip()
        if not content:
            continue
        truncated = len(content) > MAX_READ_INSTRUCTION_CHARS
        previews.append({
            "path": instruction_path,
            "content": content[:MAX_READ_INSTRUCTION_CHARS],
            "truncated": truncated,
            "original_chars": len(content),
        })
    return format_instruction_context(instruction_paths, previews, MAX_READ_INSTRUCTION_ATTACHMENTS)
