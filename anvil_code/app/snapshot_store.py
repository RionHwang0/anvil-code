"""File snapshots taken before edits, diffs, and restoring earlier file states."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from anvil_code.config import (
    config_string_equals_at_path,
    strip_jsonc,
)
from anvil_code.diagnostics import (
    diagnostics_completed_payload,
)
from anvil_code.file_utils import (
    unified_diff_text,
)
from anvil_code.snapshots import (
    active_snapshot_events,
    file_changed_payload,
    file_lock_acquired_payload,
    file_lock_key,
    file_lock_released_payload,
    file_lock_timeout_payload,
    file_integrity,
    format_session_diff_entries,
    format_snapshot_backup_missing,
    format_snapshot_revert_failed_message,
    format_snapshot_reverted_message,
    integrity_changed,
    session_diff_entries_from_events,
    snapshot_failed_payload,
    snapshot_created_log_payload,
    snapshot_created_record,
    snapshot_revert_failed_payload,
    snapshot_reverted_log_payload,
    snapshot_reverted_record,
    snapshot_state_summary_from_events,
    verify_file_integrity,
)
from anvil_code.app import (
    path_rules,
    config_store,
    runtime_env,
    session_store,
)


# ── 스냅샷과 되돌리기 ─────────────────────────────────────────────────────────

def _snapshot_session_dir(session_id: str) -> Path:
    return runtime_env.SNAPSHOT_DIR / session_id


def _snapshot_manifest_path(session_id: str) -> Path:
    return _snapshot_session_dir(session_id) / "manifest.jsonl"


def _git_snapshot_object_bytes(git_object: object) -> tuple[bytes | None, str]:
    if not isinstance(git_object, dict):
        return None, "스냅샷 Git 객체 메타데이터가 없습니다."
    repo = str(git_object.get("repo") or "").strip()
    oid = str(git_object.get("oid") or "").strip()
    if not repo or not re.fullmatch(r"[0-9a-fA-F]{40,64}", oid):
        return None, "스냅샷 Git 객체 메타데이터가 올바르지 않습니다."
    if not shutil.which("git"):
        return None, "git 실행 파일을 찾을 수 없습니다."
    try:
        type_result = subprocess.run(
            ["git", "-C", repo, "cat-file", "-t", oid],
            capture_output=True,
            timeout=5,
        )
        if type_result.returncode != 0 or type_result.stdout.strip() != b"blob":
            return None, f"스냅샷 Git 객체를 읽을 수 없습니다: {oid}"
        content_result = subprocess.run(
            ["git", "-C", repo, "cat-file", "-p", oid],
            capture_output=True,
            timeout=10,
        )
        if content_result.returncode != 0:
            return None, f"스냅샷 Git 객체를 읽을 수 없습니다: {oid}"
        return content_result.stdout, ""
    except Exception as e:
        return None, f"스냅샷 Git 객체를 읽을 수 없습니다: {e}"


def snapshot_events(session_id: str) -> list[dict]:
    manifest = _snapshot_manifest_path(session_id)
    if not manifest.exists():
        return []
    events = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except Exception:
            continue
    return events


def _append_snapshot_event(session_id: str, event: dict) -> None:
    manifest = _snapshot_manifest_path(session_id)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def _verify_bytes_integrity(content: bytes, expected: dict | None, label: str) -> tuple[bool, str]:
    if not expected:
        return True, ""
    if expected.get("sha256") and hashlib.sha256(content).hexdigest() != expected.get("sha256"):
        return False, f"무결성 확인 실패: sha256 불일치: {label}"
    if expected.get("size") is not None and len(content) != expected.get("size"):
        return False, f"무결성 확인 실패: size 불일치: {label}"
    return True, ""


def log_file_changed_event(
    session_id: str | None,
    file_path: str,
    operation: str,
    before_integrity: dict | None,
    after_integrity: dict | None,
    turn_id: str | None = None,
    snapshot_step_id: str | None = None,
) -> None:
    if not session_id or not integrity_changed(before_integrity, after_integrity):
        return
    payload = file_changed_payload(
        file_path,
        operation,
        before_integrity,
        after_integrity,
        turn_id,
        snapshot_step_id,
    )
    session_store.log_event(session_id, "file.changed", payload)


def snapshot_state_summary(session_id: str) -> dict[str, object]:
    events = snapshot_events(session_id)
    return snapshot_state_summary_from_events(events)


def update_session_snapshot_state(session_id: str | None) -> dict[str, object]:
    if not session_id:
        return {}
    summary = snapshot_state_summary(session_id)
    session_store.update_session_metadata(session_id, **summary)
    return summary


class FileLockTimeout(TimeoutError):
    pass


_FILE_LOCKS_LOCK = threading.Lock()
_FILE_LOCKS: dict[str, threading.RLock] = {}


def _configured_float(path_keys: list[str], default: float) -> float:
    value: object = config_store.load_config()
    for key in path_keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    try:
        parsed = float(value)  # type: ignore[arg-type]
        return parsed if parsed > 0 else default
    except Exception:
        return default


def _file_lock_for_key(key: str) -> threading.RLock:
    with _FILE_LOCKS_LOCK:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


@contextmanager
def acquire_file_locks(
    paths: list[str],
    session_id: str | None = None,
    operation: str = "file-change",
):
    unique_keys = sorted({file_lock_key(path) for path in paths if str(path).strip()})
    timeout = _configured_float(["fileLocks", "timeoutSeconds"], runtime_env.DEFAULT_FILE_LOCK_TIMEOUT)
    deadline = time.monotonic() + timeout
    acquired: list[tuple[str, threading.RLock]] = []
    started = time.monotonic()
    try:
        for key in unique_keys:
            remaining = max(0.0, deadline - time.monotonic())
            lock = _file_lock_for_key(key)
            if not lock.acquire(timeout=remaining):
                session_store.log_event(session_id, "file_lock.timeout", file_lock_timeout_payload(
                    operation, key, unique_keys, timeout
                ))
                raise FileLockTimeout(f"파일 잠금 대기 시간이 초과되었습니다: {key}")
            acquired.append((key, lock))
        if unique_keys:
            session_store.log_event(session_id, "file_lock.acquired", file_lock_acquired_payload(
                operation,
                unique_keys,
                int((time.monotonic() - started) * 1000),
            ))
        yield
    finally:
        for _key, lock in reversed(acquired):
            lock.release()
        if acquired:
            session_store.log_event(session_id, "file_lock.released", file_lock_released_payload(
                operation,
                [key for key, _lock in acquired],
            ))


def create_file_snapshot(
    session_id: str | None,
    file_path: str,
    operation: str,
    turn_id: str | None = None,
) -> dict | None:
    if not session_id or not config_store.configured_bool(["snapshots", "enabled"], True):
        return None
    target = Path(file_path)
    step_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
    step_dir = _snapshot_session_dir(session_id) / step_id
    backup_path = step_dir / "before"
    record = snapshot_created_record(
        datetime.now(timezone.utc).isoformat(),
        step_id,
        operation,
        str(target),
        target.exists(),
        str(backup_path),
        turn_id,
    )
    try:
        step_dir.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.is_dir():
                record["error"] = "target is a directory"
                return None
            shutil.copy2(target, backup_path)
            integrity = file_integrity(backup_path)
            if integrity:
                record["before_integrity"] = integrity
        _append_snapshot_event(session_id, record)
        session_store.log_event(session_id, "snapshot.created", snapshot_created_log_payload(record))
        update_session_snapshot_state(session_id)
        return record
    except Exception as e:
        session_store.log_event(session_id, "snapshot.failed", snapshot_failed_payload(operation, str(target), e))
        return None


def revert_snapshot_event(session_id: str, event: dict) -> tuple[bool, str]:
    step_id = str(event.get("step_id") or "")
    target = Path(str(event.get("target") or ""))
    backup = Path(str(event.get("backup") or ""))
    existed = bool(event.get("existed"))
    after_backup = _snapshot_session_dir(session_id) / step_id / "after"
    try:
        if target.exists() and target.is_file():
            shutil.copy2(target, after_backup)
            after_integrity = file_integrity(after_backup)
            after_git_object = None
        else:
            after_integrity = None
            after_git_object = None
        if existed:
            target.parent.mkdir(parents=True, exist_ok=True)
            before_integrity = event.get("before_integrity") if isinstance(event.get("before_integrity"), dict) else None
            if backup.exists():
                ok, integrity_message = verify_file_integrity(backup, before_integrity)
                if not ok:
                    return False, integrity_message
                shutil.copy2(backup, target)
            else:
                content, _git_message = _git_snapshot_object_bytes(event.get("before_git_object"))
                if content is None:
                    return False, format_snapshot_backup_missing(backup)
                ok, integrity_message = _verify_bytes_integrity(content, before_integrity, f"git:{event.get('step_id')}")
                if not ok:
                    return False, integrity_message
                target.write_bytes(content)
            action = "복원"
        else:
            if target.exists():
                target.unlink()
            action = "삭제"
        revert_event = snapshot_reverted_record(
            datetime.now(timezone.utc).isoformat(),
            step_id,
            str(target),
            action,
            str(after_backup),
            after_backup.exists(),
            after_integrity,
            after_git_object,
        )
        _append_snapshot_event(session_id, revert_event)
        session_store.log_event(session_id, "snapshot.reverted", snapshot_reverted_log_payload(revert_event))
        update_session_snapshot_state(session_id)
        return True, format_snapshot_reverted_message(action, target)
    except Exception as e:
        session_store.log_event(session_id, "snapshot.revert_failed", snapshot_revert_failed_payload(step_id, str(target), e))
        return False, format_snapshot_revert_failed_message(e)


def _active_snapshot_events(session_id: str) -> list[dict]:
    return active_snapshot_events(snapshot_events(session_id))


def session_diff_entries(session_id: str) -> list[dict]:
    return session_diff_entries_from_events(snapshot_events(session_id), unified_diff_text)


def format_session_diffs(session_id: str, include_diff: bool = False, limit: int = 10) -> str:
    entries = session_diff_entries(session_id)
    return format_session_diff_entries(
        session_id,
        entries,
        include_diff,
        limit,
        lambda diff_text: path_rules._truncate_output(diff_text, "session-diff", 4_000),
    )


def diagnostic_after_edit_enabled() -> bool:
    return config_string_equals_at_path(config_store.load_config(), ["diagnostics", "afterEdit"], "auto", "auto")


def _run_file_diagnostics(file_path: str, session_id: str | None = None) -> list[dict]:
    if not diagnostic_after_edit_enabled():
        return []
    path = Path(file_path)
    diagnostics: list[dict] = []
    try:
        if not path.exists() or not path.is_file():
            return []
        suffix = path.suffix.lower()
        if suffix == ".py":
            # Checked in this process: the packaged program has no separate
            # Python to start, and no .pyc files are left behind.
            try:
                compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
            except (SyntaxError, ValueError) as error:
                line = getattr(error, "lineno", None)
                text = (getattr(error, "text", None) or "").strip()
                message = f"{type(error).__name__}: {getattr(error, 'msg', None) or error}"
                if line:
                    message += f" ({path.name}, line {line})"
                if text:
                    message += f"\n    {text}"
                diagnostics.append({"tool": "py_compile", "severity": "error", "message": message})
        elif suffix in {".json", ".jsonc"}:
            text = path.read_text(encoding="utf-8-sig")
            if suffix == ".jsonc":
                text = strip_jsonc(text)
            json.loads(text)
    except json.JSONDecodeError as e:
        diagnostics.append({
            "tool": "json",
            "severity": "error",
            "message": f"{e.msg} at line {e.lineno}, column {e.colno}",
        })
    except UnicodeDecodeError:
        diagnostics.append({
            "tool": "decode",
            "severity": "warning",
            "message": "UTF-8 diagnostics skipped for non-UTF-8 file",
        })
    except Exception as e:
        diagnostics.append({
            "tool": "diagnostics",
            "severity": "warning",
            "message": str(e),
        })

    if session_id:
        session_store.log_event(session_id, "diagnostics.completed", diagnostics_completed_payload(str(path), diagnostics))
    return diagnostics
