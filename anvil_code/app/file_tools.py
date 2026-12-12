"""The file tools: Read, Write, Edit, ApplyPatch, Glob, Grep, LS."""
from __future__ import annotations
from anvil_code.document_text import DocumentReadError
from anvil_code.document_text import document_text
from anvil_code.document_text import is_document
import re
import threading

import os
import subprocess
import glob as glob_module
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

from anvil_code.diagnostics import format_diagnostics
from anvil_code.file_utils import (
    adapt_edit_newlines,
    attachment_metadata,
    detect_binary_media,
    format_directory_listing,
    format_text_line_window,
    glob_permission_subject,
    patch_target_paths,
    read_text_preserve_newlines,
    stream_text_line_window,
    unified_diff_text,
)
from anvil_code.snapshots import file_integrity
from anvil_code.tool_execution import (
    edit_fuzzy_matched_payload,
    format_apply_patch_result_message,
    format_edit_result_message,
    format_write_result_message,
)
from anvil_code.tools.common import tool_error, tool_success
from anvil_code.app import (
    config_store,
    runtime_env,
    path_rules,
    permission_gate,
    session_store,
    snapshot_store,
)


GLOB_EXCLUDE = {"node_modules", ".git", "dist", "__pycache__", ".venv", ".env"}
MAX_READ_BYTES = 500_000
MAX_READ_SIGNATURE_BYTES = 8192


def tool_ls(inp: dict) -> str:
    """List a directory through the same contract as the root LS tool."""
    cwd = os.getcwd()
    current_cwd = cwd or os.getcwd()
    dir_path = path_rules.expand_path(inp.get("path", ""))
    session_id = inp.get("__session_id")
    denied = permission_gate.check_permission("read", dir_path, session_id)
    if denied:
        return tool_error(denied)
    if not os.path.exists(dir_path):
        suggestion = path_rules.suggest_path_under_cwd(dir_path)
        msg = f"디렉토리를 열 수 없습니다: {dir_path}. Current working directory: {current_cwd}."
        if suggestion:
            msg += f" 혹시 이 경로를 의도하셨나요? {suggestion}"
        return tool_error(msg)
    try:
        if os.name != "nt" and shutil.which("ls"):
            result = subprocess.run(["ls", "-la", dir_path], capture_output=True, text=True)
            return tool_success(result.stdout.strip())
        return tool_success(python_directory_listing(dir_path))
    except Exception as e:
        return tool_error(str(e))


def python_directory_listing(dir_path: str) -> str:
    """Directory listing without the ``ls`` program (Windows): kind, size, modified time, name."""
    import time

    if os.path.isfile(dir_path):
        entries = [Path(dir_path)]
    else:
        entries = sorted(Path(dir_path).iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.lower()))
    lines = [f"total {len(entries)}"]
    for entry in entries:
        try:
            info = entry.stat()
            size, modified = info.st_size, time.strftime("%Y-%m-%d %H:%M", time.localtime(info.st_mtime))
        except OSError:
            size, modified = 0, "?"
        is_dir = entry.is_dir()
        lines.append(f"{'d' if is_dir else '-'} {size:>12} {modified} {entry.name}{'/' if is_dir else ''}")
    return "\n".join(lines)


def tool_glob(inp: dict) -> str:
    """Find files by glob pattern through the same contract as the root Glob tool."""
    cwd = os.getcwd()
    current_cwd = cwd or os.getcwd()
    pattern = inp.get("pattern", "")
    raw_path = inp.get("path")
    base_path = path_rules.expand_path(raw_path) if raw_path else current_cwd
    session_id = inp.get("__session_id")
    permission_subject = glob_permission_subject(base_path, pattern)
    denied = permission_gate.check_permission("read", permission_subject, session_id)
    if denied:
        return tool_error(denied)

    if raw_path:
        if not os.path.exists(base_path):
            suggestion = path_rules.suggest_path_under_cwd(base_path)
            msg = f"디렉토리가 존재하지 않습니다: {raw_path}. Current working directory: {current_cwd}."
            if suggestion:
                msg += f" 혹시 이 경로를 의도하셨나요? {suggestion}"
            return tool_error(msg)
        if not os.path.isdir(base_path):
            return tool_error(f"경로가 디렉토리가 아닙니다: {raw_path}")

    try:
        full_pattern = os.path.join(base_path, pattern)
        matches = glob_module.glob(full_pattern, recursive=True)
        excluded = GLOB_EXCLUDE if GLOB_EXCLUDE is not None else GLOB_EXCLUDE
        filtered = sorted(
            match for match in matches
            if not any(part in excluded for part in Path(match).parts)
        )
        if not filtered:
            return tool_error(
                f"패턴 '{pattern}'과 일치하는 파일이 없습니다 (경로: {base_path}). "
                f"Current working directory: {current_cwd}."
            )
        return tool_success("\n".join(filtered))
    except Exception as e:
        return tool_error(str(e))


GREP_DEFAULT_HEAD_LIMIT = 200
GREP_MAX_LINE_CHARS = 400
GREP_EXCLUDED_DIRS = (
    "node_modules", ".git", "dist", "__pycache__", ".venv",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".anvil-code",
)


def _grep_int(inp: dict, key: str, default: int = 0, maximum: int = 10_000) -> int:
    try:
        value = int(inp.get(key, default))
    except (TypeError, ValueError):
        return default
    return max(0, min(maximum, value))


GREP_MAX_FILE_BYTES = 5_000_000


def python_grep(
    pattern: str,
    search_path: str,
    *,
    output_mode: str = "files_with_matches",
    include: Optional[str] = None,
    case_sensitive: bool = False,
    multiline: bool = False,
    before: int = 0,
    after: int = 0,
) -> subprocess.CompletedProcess:
    """Content search without external programs, printing what grep would."""
    import fnmatch
    import re

    flags = (0 if case_sensitive else re.IGNORECASE) | (re.DOTALL | re.MULTILINE if multiline else 0)
    try:
        regex = re.compile(pattern, flags)
    except re.error as error:
        return subprocess.CompletedProcess([], 2, "", f"정규식 오류: {error}")

    def files():
        if os.path.isfile(search_path):
            yield search_path
            return
        for folder, directories, names in os.walk(search_path):
            directories[:] = sorted(name for name in directories if name not in GREP_EXCLUDED_DIRS)
            for name in sorted(names):
                if include and not fnmatch.fnmatch(name, include):
                    continue
                yield os.path.join(folder, name)

    output: list[str] = []
    for path in files():
        try:
            if os.path.getsize(path) > GREP_MAX_FILE_BYTES:
                continue
            with open(path, "rb") as handle:
                raw = handle.read()
        except OSError:
            continue
        if b"\0" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")  # Windows line endings
        lines = text.splitlines()
        if multiline:
            hits = sorted({text.count("\n", 0, match.start()) for match in regex.finditer(text)})
        else:
            hits = [index for index, line in enumerate(lines) if regex.search(line)]
        if not hits:
            continue
        if output_mode == "files_with_matches":
            output.append(path)
            continue
        if output_mode == "count":
            output.append(f"{path}:{len(hits)}")
            continue
        hit_set = set(hits)
        shown: list[int] = sorted({index for hit in hits
                                   for index in range(max(0, hit - before), min(len(lines), hit + after + 1))})
        previous = None
        for index in shown:
            if previous is not None and index > previous + 1:
                output.append("--")
            mark = ":" if index in hit_set else "-"
            output.append(f"{path}{mark}{index + 1}{mark}{lines[index]}")
            previous = index
        if (before or after) and output and output[-1] != "--":
            output.append("--")
    while output and output[-1] == "--":
        output.pop()
    return subprocess.CompletedProcess([], 0 if output else 1, "\n".join(output), "")


def tool_grep(inp: dict) -> str:
    """Search file contents through the same contract as the root Grep tool."""
    cwd = os.getcwd()
    current_cwd = cwd or os.getcwd()
    command_which = shutil.which or shutil.which
    pattern = inp.get("pattern", "")
    raw_path = inp.get("path")
    output_mode = inp.get("output", "files_with_matches")
    search_path = path_rules.expand_path(raw_path) if raw_path else current_cwd
    include = inp.get("include")
    case_sensitive = inp.get("case_sensitive", False)
    multiline = bool(inp.get("multiline", False))
    context = _grep_int(inp, "context", maximum=50)
    before = _grep_int(inp, "before", context, maximum=50)
    after = _grep_int(inp, "after", context, maximum=50)
    head_limit = _grep_int(inp, "head_limit", GREP_DEFAULT_HEAD_LIMIT) or GREP_DEFAULT_HEAD_LIMIT
    offset = _grep_int(inp, "offset", maximum=1_000_000)
    session_id = inp.get("__session_id")
    denied = permission_gate.check_permission("read", search_path, session_id)
    if denied:
        return tool_error(denied)

    if raw_path and not os.path.exists(search_path):
        suggestion = path_rules.suggest_path_under_cwd(search_path)
        msg = f"경로가 존재하지 않습니다: {raw_path}. Current working directory: {current_cwd}."
        if suggestion:
            msg += f" 혹시 이 경로를 의도하셨나요? {suggestion}"
        return tool_error(msg)

    try:
        if command_which("rg"):
            args = ["rg", "--color=never", "--hidden"]
            for excluded in GREP_EXCLUDED_DIRS:
                args += ["--glob", f"!{excluded}"]
            if not case_sensitive:
                args.append("-i")
            if multiline:
                args += ["--multiline", "--multiline-dotall"]
            if include:
                args += ["--glob", include]
            if output_mode == "files_with_matches":
                args.append("--files-with-matches")
            elif output_mode == "count":
                args.append("--count")
            else:
                args += ["--line-number", "--with-filename"]
                if before:
                    args += ["-B", str(before)]
                if after:
                    args += ["-A", str(after)]
            args += ["--", pattern, search_path]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        elif multiline or not command_which("grep"):
            # No ripgrep (and for plain searches no grep either, as on Windows): search here.
            result = python_grep(
                pattern, search_path, output_mode=output_mode, include=include, case_sensitive=case_sensitive,
                multiline=multiline, before=before, after=after,
            )
        else:
            if output_mode == "files_with_matches":
                mode_flag = "-rl"
            elif output_mode == "count":
                mode_flag = "-rc"
            else:
                mode_flag = "-rnH"
            flags = [mode_flag, "--color=never", "-E"]
            if not case_sensitive:
                flags.append("-i")
            if include:
                flags.append(f"--include={include}")
            if output_mode == "content":
                if before:
                    flags += ["-B", str(before)]
                if after:
                    flags += ["-A", str(after)]
            flags += [f"--exclude-dir={excluded}" for excluded in GREP_EXCLUDED_DIRS]
            result = subprocess.run(
                ["grep"] + flags + ["--", pattern, search_path],
                capture_output=True,
                text=True,
                timeout=30,
            )
        if result.stdout.strip():
            lines = result.stdout.strip().splitlines()
            if output_mode == "files_with_matches":
                lines = sorted(lines)
            elif output_mode == "count":
                lines = [line for line in lines if not line.endswith(":0")]
            total = len(lines)
            # Results are paged: a broad pattern must not flood the context.
            page = lines[offset:offset + head_limit]
            # Paths under the working directory are shown relative to it (the
            # same form Read accepts); anything else stays absolute.
            prefix = current_cwd.rstrip(os.sep) + os.sep
            shown = []
            for line in page:
                if prefix and line.startswith(prefix):
                    line = line[len(prefix):]
                if len(line) > GREP_MAX_LINE_CHARS:
                    line = line[:GREP_MAX_LINE_CHARS] + f" …(+{len(line) - GREP_MAX_LINE_CHARS}자)"
                shown.append(line)
            remaining = total - offset - len(page)
            footer = ""
            if remaining > 0:
                footer = (
                    f"\n\n(전체 {total}줄 중 {offset + 1}~{offset + len(page)}줄을 표시했습니다. "
                    f"이어 보려면 offset: {offset + len(page)}, 또는 패턴·경로·include로 범위를 좁히세요.)"
                )
            if not page:
                return tool_success(f"(offset {offset} 이후에는 결과가 없습니다. 전체 {total}줄)")
            if output_mode == "files_with_matches":
                return tool_success(
                    f"매칭 파일 {total}개:\n" + "\n".join(shown) + footer +
                    "\n\n(내용을 보려면 Read 도구로 특정 파일을 읽거나 output: content로 재검색하세요.)"
                )
            return tool_success("\n".join(shown) + footer)
        if result.returncode == 1:
            return tool_error(
                f"'{pattern}'을 찾지 못했습니다 (경로: {search_path}, 모드: {output_mode}). "
                f"Current working directory: {current_cwd}. 다른 키워드나 경로로 재시도하세요."
            )
        return tool_error(result.stderr.strip() or f"검색 실패: {pattern}")
    except Exception as e:
        return tool_error(str(e))


def _tool_read_impl(inp: dict) -> str:
    """Read text or directory content through the same contract as the root Read tool."""
    cwd = os.getcwd()
    current_cwd = cwd or os.getcwd()
    file_path = path_rules.expand_path(inp.get("file_path", ""))
    session_id = inp.get("__session_id")
    offset = max(0, int(inp.get("offset", 1)) - 1)
    limit = max(0, int(inp.get("limit", 2000)))
    try:
        denied = permission_gate.check_permission("read", file_path, session_id)
        if denied:
            return tool_error(denied)
        target = Path(file_path)
        if target.is_dir():
            output = format_directory_listing(list(target.iterdir()), offset, limit)
            output += path_rules.instruction_context_for_path(file_path)
            return tool_success(output)

        file_size = target.stat().st_size
        if file_size > MAX_READ_BYTES:
            with target.open("rb") as f:
                signature = f.read(MAX_READ_SIGNATURE_BYTES)
            media_type = detect_binary_media(signature, file_path)
            if media_type:
                attachment_metadata(signature, file_path, media_type)
                return tool_error(
                    f"텍스트로 읽을 수 없는 파일입니다: {file_path} "
                    f"(type: {media_type}, size: {file_size} bytes)"
                )
            try:
                output, has_more = stream_text_line_window(target, offset, limit)
            except UnicodeDecodeError:
                return tool_error(
                    f"UTF-8 텍스트로 디코딩할 수 없습니다: {file_path} "
                    f"(size: {file_size} bytes). 바이너리 또는 다른 인코딩 파일일 수 있습니다."
                )
            if not output:
                output = "(요청한 범위에 읽을 줄이 없습니다)"
            if has_more:
                output += "\n... (추가 줄 있음; offset/limit으로 범위를 조정하세요)"
            output += (
                "\n<read_window "
                f'streamed="true" file_size_bytes="{file_size}" '
                f'offset="{offset + 1}" limit="{limit}" />'
            )
            output += path_rules.instruction_context_for_path(file_path)
            return tool_success(output)

        raw = target.read_bytes()
        if len(raw) > MAX_READ_BYTES:
            return tool_error(
                f"파일이 너무 큽니다 ({len(raw)} bytes). offset/limit으로 범위를 지정하세요."
            )
        media_type = detect_binary_media(raw, file_path)
        if media_type:
            attachment_metadata(raw, file_path, media_type)
            return tool_error(
                f"텍스트로 읽을 수 없는 파일입니다: {file_path} "
                f"(type: {media_type}, size: {len(raw)} bytes)"
            )
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            return tool_error(
                f"UTF-8 텍스트로 디코딩할 수 없습니다: {file_path} "
                f"(size: {len(raw)} bytes). 바이너리 또는 다른 인코딩 파일일 수 있습니다."
            )
        output = format_text_line_window(content, offset, limit)
        output += path_rules.instruction_context_for_path(file_path)
        return tool_success(output)
    except FileNotFoundError:
        return tool_error(
            f"파일을 찾을 수 없습니다: {file_path}. Note: your current working directory is {current_cwd}."
        )
    except Exception as e:
        return tool_error(str(e))


def _tool_write_impl(inp: dict) -> str:
    """Write a UTF-8 text file through the same contract as the root Write tool."""
    file_path = path_rules.expand_path(inp.get("file_path", ""))
    content = inp.get("content", "")
    session_id = inp.get("__session_id")
    turn_id = inp.get("__turn_id")
    try:
        with snapshot_store.acquire_file_locks([file_path], session_id, "Write"):
            target = Path(file_path)
            before_integrity = file_integrity(target)
            old = target.read_text(encoding="utf-8") if target.exists() else ""
            diff = unified_diff_text(old, content, file_path)
            denied = permission_gate.check_permission("write", file_path, session_id, preview=diff)
            if denied:
                return tool_error(denied)
            snapshot = snapshot_store.create_file_snapshot(session_id, file_path, "Write", turn_id)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            diagnostics = snapshot_store._run_file_diagnostics(file_path, session_id)
            try:
                final_content = target.read_text(encoding="utf-8")
                diff = unified_diff_text(old, final_content, file_path)
            except Exception:
                pass
            after_integrity = file_integrity(target)
            snapshot_step_id = snapshot.get("step_id") if snapshot else None
            snapshot_store.log_file_changed_event(
                session_id,
                file_path,
                "Write",
                before_integrity,
                after_integrity,
                turn_id,
                snapshot_step_id,
            )
        diagnostics_text = format_diagnostics(diagnostics)
        msg = format_write_result_message(
            file_path,
            content.count(chr(10)) + 1,
            snapshot_step_id,
            diagnostics_text,
            diff,
            lambda diff_text: path_rules._truncate_output(diff_text, "write-diff", 12_000),
        )
        return tool_success(msg)
    except Exception as e:
        return tool_error(str(e))


def _tool_edit_impl(inp: dict) -> str:
    """Edit a text file through the same contract as the root Edit tool."""
    cwd = os.getcwd()
    current_cwd = cwd or os.getcwd()
    file_path = path_rules.expand_path(inp.get("file_path", ""))
    old_str = inp.get("old_string", "")
    new_str = inp.get("new_string", "")
    replace_all = inp.get("replace_all", False)
    session_id = inp.get("__session_id")
    turn_id = inp.get("__turn_id")
    try:
        with snapshot_store.acquire_file_locks([file_path], session_id, "Edit"):
            before_integrity = file_integrity(Path(file_path))
            content = read_text_preserve_newlines(file_path)
            match_old, match_new = adapt_edit_newlines(old_str, new_str, content)
            count = content.count(match_old)
            fuzzy_score: Optional[float] = None
            if count == 0:
                fuzzy = path_rules._find_fuzzy_edit_candidate(content, match_old)
                if fuzzy:
                    match_old, fuzzy_score = fuzzy
                    count = 1
                    if session_id:
                        session_store.log_event(
                            session_id,
                            "edit.fuzzy_matched",
                            edit_fuzzy_matched_payload(file_path, fuzzy_score, old_str, match_old),
                        )
                else:
                    first_line = (old_str.split("\n")[0] or "").strip()[:30]
                    similar = [line for line in content.split("\n") if first_line and first_line in line][:3]
                    hint = ("\n유사한 줄:\n" + "\n".join(similar)) if similar else ""
                    return tool_error(
                        f"old_string을 찾을 수 없습니다.{hint}\n파일을 먼저 Read로 읽고 정확한 문자열을 확인하세요."
                    )
            if count > 1 and not replace_all:
                return tool_error(
                    f"old_string이 {count}곳에 있습니다. replace_all: true를 사용하거나 주변 컨텍스트를 더 포함하세요."
                )
            updated = content.replace(match_old, match_new) if replace_all else content.replace(match_old, match_new, 1)
            diff = unified_diff_text(content, updated, file_path)
            denied = permission_gate.check_permission("edit", file_path, session_id, preview=diff)
            if denied:
                return tool_error(denied)
            snapshot = snapshot_store.create_file_snapshot(session_id, file_path, "Edit", turn_id)
            path_rules._write_text_preserve_newlines(file_path, updated)
            diagnostics = snapshot_store._run_file_diagnostics(file_path, session_id)
            try:
                final_content = read_text_preserve_newlines(file_path)
                diff = unified_diff_text(content, final_content, file_path)
            except Exception:
                pass
            after_integrity = file_integrity(Path(file_path))
            snapshot_step_id = snapshot.get("step_id") if snapshot else None
            snapshot_store.log_file_changed_event(
                session_id,
                file_path,
                "Edit",
                before_integrity,
                after_integrity,
                turn_id,
                snapshot_step_id,
            )
        diagnostics_text = format_diagnostics(diagnostics)
        msg = format_edit_result_message(
            file_path,
            count,
            fuzzy_score,
            snapshot_step_id,
            diagnostics_text,
            diff,
            lambda diff_text: path_rules._truncate_output(diff_text, "edit-diff", 12_000),
        )
        return tool_success(msg)
    except FileNotFoundError:
        return tool_error(
            f"파일을 찾을 수 없습니다: {file_path}. Note: your current working directory is {current_cwd}."
        )
    except Exception as e:
        return tool_error(str(e))


def tool_apply_patch(inp: dict) -> str:
    """Apply a unified diff through the same contract as the root ApplyPatch tool."""
    cwd = os.getcwd()
    patch_text = str(inp.get("patch", ""))
    current_cwd = cwd or os.getcwd()
    workdir = path_rules.expand_path(str(inp.get("workdir") or current_cwd))
    session_id = inp.get("__session_id")
    turn_id = inp.get("__turn_id")
    if not patch_text.strip():
        return tool_error("patch 내용이 필요합니다.")
    if not os.path.isdir(workdir):
        return tool_error(f"workdir가 디렉토리가 아닙니다: {workdir}")

    targets = patch_target_paths(patch_text)
    if not targets:
        return tool_error("unified diff의 대상 파일을 찾을 수 없습니다.")

    snapshots: list[str] = []
    diagnostics: list[dict[str, Any]] = []
    try:
        full_targets = [path_rules.expand_path(target, workdir) for target in targets]
        snapshot_by_path: dict[str, str] = {}
        for target, full_path in zip(targets, full_targets, strict=True):
            if not Path(full_path).resolve().is_relative_to(Path(workdir).resolve()):
                return tool_error(f"workdir 밖의 패치 대상은 허용되지 않습니다: {target}")

        with snapshot_store.acquire_file_locks(full_targets, session_id, "ApplyPatch"):
            before_integrity_by_path = {
                full_path: file_integrity(Path(full_path))
                for full_path in full_targets
            }
            for full_path in full_targets:
                permission_kind = "edit" if Path(full_path).exists() else "write"
                denied = permission_gate.check_permission(permission_kind, full_path, session_id, preview=patch_text)
                if denied:
                    return tool_error(denied)

            with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".patch") as f:
                f.write(patch_text)
                patch_path = f.name
            try:
                check = subprocess.run(
                    ["git", "apply", "--check", patch_path],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if check.returncode != 0:
                    return tool_error(check.stderr.strip() or check.stdout.strip() or "patch check failed")

                for full_path in full_targets:
                    snapshot = snapshot_store.create_file_snapshot(session_id, full_path, "ApplyPatch", turn_id)
                    if snapshot:
                        snapshots.append(str(snapshot["step_id"]))
                        snapshot_by_path[full_path] = str(snapshot["step_id"])

                result = subprocess.run(
                    ["git", "apply", patch_path],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode != 0:
                    return tool_error(result.stderr.strip() or result.stdout.strip() or "patch apply failed")
                for full_path in full_targets:
                    diagnostics.extend(snapshot_store._run_file_diagnostics(full_path, session_id))
                    snapshot_store.log_file_changed_event(
                        session_id,
                        full_path,
                        "ApplyPatch",
                        before_integrity_by_path.get(full_path),
                        file_integrity(Path(full_path)),
                        turn_id,
                        snapshot_by_path.get(full_path),
                    )
            finally:
                try:
                    os.unlink(patch_path)
                except Exception:
                    pass
    except Exception as e:
        return tool_error(str(e))

    diagnostics_text = format_diagnostics(diagnostics)
    return tool_success(format_apply_patch_result_message(
        [path_rules.expand_path(target, workdir) for target in targets],
        snapshots,
        diagnostics_text,
    ))


_READ_FILE_STATE: dict[tuple[str, str], tuple[int, int]] = {}


_READ_FILE_STATE_LOCK = threading.Lock()


def _file_state(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def note_file_seen(session_id: object, file_path: str) -> None:
    """Remember the version of a file this session has read or written."""
    if not session_id:
        return
    try:
        resolved = os.path.realpath(path_rules.expand_path(file_path))
    except Exception:
        return
    state = _file_state(resolved)
    if state is None or not os.path.isfile(resolved):
        return
    with _READ_FILE_STATE_LOCK:
        if len(_READ_FILE_STATE) > 20_000:
            _READ_FILE_STATE.clear()
        _READ_FILE_STATE[(str(session_id), resolved)] = state


def managed_question_set_reason(file_path: str) -> str | None:
    """Evaluation question sets are changed through `qa-eval dataset`, which
    keeps their change log and version; direct edits would bypass both."""
    try:
        path = Path(os.path.realpath(path_rules.expand_path(file_path)))
    except Exception:
        return None
    if path.suffix != ".jsonl" or path.parent.name != "datasets":
        return None
    if not (path.parent.parent / "config.json").is_file() or not path.is_file():
        return None
    return (
        f"평가 질문지는 직접 고치지 않습니다: {file_path}. "
        f"`{runtime_env.qa_eval_command()} dataset add|update|retire|import` 명령을 쓰세요 (변경 기록과 판 번호가 남습니다)."
    )


def stale_edit_reason(session_id: object, file_path: str, tool: str) -> str | None:
    """Why an existing file may not be changed yet, or None when it is safe.

    A file must have been read in this session, and must not have changed
    since, so an edit is never based on content the model has not seen.
    Sessions without an id (direct calls) are not tracked.
    """
    managed = managed_question_set_reason(file_path)
    if managed:
        return managed
    if not session_id:
        return None
    try:
        resolved = os.path.realpath(path_rules.expand_path(file_path))
    except Exception:
        return None
    current = _file_state(resolved)
    if current is None or not os.path.isfile(resolved):
        return None  # new file
    with _READ_FILE_STATE_LOCK:
        seen = _READ_FILE_STATE.get((str(session_id), resolved))
    if seen is None:
        return f"{tool} 전에 이 파일을 Read로 먼저 읽어야 합니다: {file_path}"
    if seen != current:
        return (
            f"이 파일은 마지막으로 읽은 뒤 변경되었습니다: {file_path}. "
            f"Read로 다시 읽어 현재 내용을 확인한 뒤 {tool}을 다시 시도하세요."
        )
    return None


def _tool_failed(result: object) -> bool:
    return isinstance(result, str) and result.startswith("<tool_error>")


READ_MAX_LINE_CHARS = 2_000


_READ_LINE_RE = re.compile(r"^(\d+)\t")


def limit_read_output(result: str, max_chars: int) -> str:
    """Bound what one Read puts into the context.

    Very long lines are shortened, and when the numbered lines exceed the
    budget the output stops at a line boundary and says where to continue.
    """
    if len(result) <= max_chars and "\n" in result and max(map(len, result.split("\n"))) <= READ_MAX_LINE_CHARS:
        return result
    kept: list[str] = []
    used = 0
    last_number = 0
    cut = False
    for line in result.split("\n"):
        match = _READ_LINE_RE.match(line)
        if len(line) > READ_MAX_LINE_CHARS:
            line = line[:READ_MAX_LINE_CHARS] + f" …(이 줄의 나머지 {len(line) - READ_MAX_LINE_CHARS}자 생략)"
        if match and used + len(line) + 1 > max_chars and kept:
            cut = True
            break
        kept.append(line)
        used += len(line) + 1
        if match:
            last_number = int(match.group(1))
    if not cut:
        return "\n".join(kept)
    return (
        "\n".join(kept)
        + f"\n... (한 번에 읽을 수 있는 분량을 넘어 {last_number}번 줄에서 멈췄습니다. "
        f"이어 읽으려면 offset: {last_number + 1}. 특정 내용을 찾는 중이면 Grep으로 위치를 먼저 찾으세요.)"
    )


def _read_document(inp: dict) -> str | None:
    """Read an office document, notebook or PDF as numbered text. None: not a document."""
    file_path = path_rules.expand_path(str(inp.get("file_path", "")))
    if not is_document(file_path) or not os.path.isfile(file_path):
        return None
    if file_path.lower().endswith(".pdf") and not shutil.which("pdftotext"):
        return None  # reported by the regular reader as a file that is not text
    denied = permission_gate.check_permission("read", file_path, inp.get("__session_id"))
    if denied:
        return tool_error(denied)
    try:
        content = document_text(file_path)
    except DocumentReadError as exc:
        return tool_error(f"{file_path}: {exc}")
    except Exception as exc:
        return tool_error(f"{file_path}: 문서를 읽지 못했습니다 ({type(exc).__name__}: {exc})")
    try:
        offset = max(0, int(inp.get("offset", 1)) - 1)
        limit = max(0, int(inp.get("limit", 2000)))
    except (TypeError, ValueError):
        offset, limit = 0, 2000
    total = content.count("\n") + 1
    window = format_text_line_window(content, offset, limit) or "(요청한 범위에 읽을 줄이 없습니다)"
    note = f"\n(문서에서 꺼낸 텍스트입니다: {Path(file_path).suffix.lower()}, 전체 {total}줄. 서식과 그림은 포함되지 않습니다.)"
    if offset + limit < total:
        note += f"\n... (추가 줄 있음; offset: {offset + limit + 1})"
    return tool_success(window + note)


def tool_read(inp: dict) -> str:
    document = _read_document(inp)
    if document is not None:
        if not _tool_failed(document):
            document = limit_read_output(document, max(2_000, config_store.configured_int(["toolOutput", "readMaxChars"], 60_000)))
        return document
    result = _tool_read_impl(inp)
    if not _tool_failed(result):
        note_file_seen(inp.get("__session_id"), str(inp.get("file_path", "")))
        result = limit_read_output(result, max(2_000, config_store.configured_int(["toolOutput", "readMaxChars"], 60_000)))
    return result


def tool_write(inp: dict) -> str:
    reason = stale_edit_reason(inp.get("__session_id"), str(inp.get("file_path", "")), "Write")
    if reason:
        return tool_error(reason)
    result = _tool_write_impl(inp)
    if not _tool_failed(result):
        note_file_seen(inp.get("__session_id"), str(inp.get("file_path", "")))
    return result


def _line_number_prefix_hint(old_string: str) -> str:
    lines = [line for line in old_string.split("\n") if line.strip()]
    if lines and all(re.match(r"^\s*\d+\t", line) for line in lines):
        return (
            "\nold_string의 각 줄이 Read 출력의 줄 번호와 탭으로 시작합니다. "
            "줄 번호와 그 뒤의 탭은 파일 내용이 아니므로 빼고 다시 시도하세요."
        )
    return ""


_READ_PREFIX_RE = re.compile(r"^\d*\t", re.MULTILINE)


def without_read_prefixes(inp: dict) -> dict:
    """Undo a common slip: Read's line-number column copied into the edit strings.

    When old_string does not occur in the file as written but does once the
    leading number and tab are removed from each line, the same prefix is
    removed from new_string too. Otherwise the replacement would carry a stray
    tab into the file.
    """
    old = inp.get("old_string")
    new = inp.get("new_string")
    if not isinstance(old, str) or not isinstance(new, str) or "\t" not in old:
        return inp
    try:
        content = read_text_preserve_newlines(path_rules.expand_path(str(inp.get("file_path", ""))))
    except Exception:
        return inp
    if old in content or old.replace("\n", "\r\n") in content:
        return inp
    cleaned_old = _READ_PREFIX_RE.sub("", old)
    if cleaned_old == old or not cleaned_old.strip():
        return inp
    if cleaned_old not in content and cleaned_old.replace("\n", "\r\n") not in content:
        return inp
    return {**inp, "old_string": cleaned_old, "new_string": _READ_PREFIX_RE.sub("", new)}


def tool_edit(inp: dict) -> str:
    reason = stale_edit_reason(inp.get("__session_id"), str(inp.get("file_path", "")), "Edit")
    if reason:
        return tool_error(reason)
    inp = without_read_prefixes(inp)
    result = _tool_edit_impl(inp)
    if _tool_failed(result):
        hint = _line_number_prefix_hint(str(inp.get("old_string", "")))
        if hint and "old_string을 찾을 수 없습니다" in result:
            result = result.replace("</tool_error>", hint + "\n</tool_error>", 1)
    else:
        note_file_seen(inp.get("__session_id"), str(inp.get("file_path", "")))
    return result
