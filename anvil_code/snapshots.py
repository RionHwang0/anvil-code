"""Snapshot and file-state helpers for Anvil Code."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path


def file_integrity(path: Path) -> dict[str, object] | None:
    try:
        if not path.exists() or not path.is_file():
            return None
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
        stat = path.stat()
        return {
            "size": size,
            "sha256": digest.hexdigest(),
            "mtime_ns": stat.st_mtime_ns,
        }
    except Exception:
        return None


def file_lock_key(path: str) -> str:
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:
        return str(Path(path).expanduser().absolute())


def file_lock_timeout_payload(
    operation: str,
    target: str,
    targets: list[str],
    timeout_seconds: float,
) -> dict[str, object]:
    return {
        "operation": operation,
        "target": target,
        "targets": targets,
        "timeout_seconds": timeout_seconds,
    }


def file_lock_acquired_payload(
    operation: str,
    targets: list[str],
    wait_ms: int,
) -> dict[str, object]:
    return {
        "operation": operation,
        "targets": targets,
        "count": len(targets),
        "wait_ms": wait_ms,
    }


def file_lock_released_payload(
    operation: str,
    targets: list[str],
) -> dict[str, object]:
    return {
        "operation": operation,
        "targets": targets,
        "count": len(targets),
    }


def snapshot_created_record(
    ts: str,
    step_id: str,
    operation: str,
    target: str,
    existed: bool,
    backup: str,
    turn_id: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "type": "snapshot.created",
        "ts": ts,
        "step_id": step_id,
        "operation": operation,
        "target": target,
        "existed": existed,
        "backup": backup,
    }
    if turn_id:
        record["turn_id"] = turn_id
    return record


def snapshot_created_log_payload(record: dict) -> dict[str, object]:
    return {
        "step_id": record.get("step_id"),
        "turn_id": record.get("turn_id"),
        "operation": record.get("operation"),
        "target": record.get("target"),
        "existed": record.get("existed"),
        "before_integrity": record.get("before_integrity"),
        "before_git_object": record.get("before_git_object"),
    }


def snapshot_failed_payload(operation: str, target: str, error: object) -> dict[str, object]:
    return {
        "operation": operation,
        "target": target,
        "error": str(error),
    }


def snapshot_reverted_record(
    ts: str,
    step_id: str,
    target: str,
    action: str,
    after_backup: str,
    after_existed: bool,
    after_integrity: dict | None = None,
    after_git_object: dict | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "type": "snapshot.reverted",
        "ts": ts,
        "step_id": step_id,
        "target": target,
        "action": action,
        "after_backup": after_backup,
        "after_existed": after_existed,
    }
    if after_integrity:
        record["after_integrity"] = after_integrity
    if after_git_object:
        record["after_git_object"] = after_git_object
    return record


def snapshot_reverted_log_payload(record: dict) -> dict[str, object]:
    return {
        "step_id": record.get("step_id"),
        "target": record.get("target"),
        "action": record.get("action"),
        "after_integrity": record.get("after_integrity"),
        "after_git_object": record.get("after_git_object"),
    }


def snapshot_revert_failed_payload(step_id: str, target: str, error: object) -> dict[str, object]:
    return {
        "step_id": step_id,
        "target": target,
        "error": str(error),
    }


def format_snapshot_reverted_message(action: str, target: object) -> str:
    return f"변경을 되돌렸습니다 ({action}): {target}"


def format_snapshot_revert_failed_message(error: object) -> str:
    return f"되돌리기 실패: {error}"


def format_snapshot_backup_missing(path: object) -> str:
    return f"스냅샷 파일을 찾을 수 없습니다: {path}"


def verify_file_integrity(path: Path, expected: dict | None) -> tuple[bool, str]:
    if not expected:
        return True, ""
    actual = file_integrity(path)
    if not actual:
        return False, f"무결성 확인 실패: 파일을 읽을 수 없습니다: {path}"
    if expected.get("sha256") and actual.get("sha256") != expected.get("sha256"):
        return False, f"무결성 확인 실패: sha256 불일치: {path}"
    if expected.get("size") is not None and actual.get("size") != expected.get("size"):
        return False, f"무결성 확인 실패: size 불일치: {path}"
    return True, ""


def integrity_changed(before: dict | None, after: dict | None) -> bool:
    if before is None and after is None:
        return False
    if before is None or after is None:
        return True
    return before.get("sha256") != after.get("sha256") or before.get("size") != after.get("size")


def file_changed_payload(
    file_path: str,
    operation: str,
    before_integrity: dict | None,
    after_integrity: dict | None,
    turn_id: str | None = None,
    snapshot_step_id: str | None = None,
) -> dict[str, object]:
    return {
        "operation": operation,
        "target": str(Path(file_path)),
        "turn_id": turn_id,
        "snapshot_step_id": snapshot_step_id,
        "before_integrity": before_integrity,
        "after_integrity": after_integrity,
    }


def reverted_step_ids(events: list[dict]) -> set[str]:
    state: dict[str, bool] = {}
    for event in events:
        step_id = str(event.get("step_id") or "")
        if not step_id:
            continue
        if event.get("type") == "snapshot.reverted":
            state[step_id] = True
        elif event.get("type") == "snapshot.unreverted":
            state[step_id] = False
    return {step_id for step_id, is_reverted in state.items() if is_reverted}


def snapshot_state_summary_from_events(events: list[dict]) -> dict[str, object]:
    created = [
        event for event in events
        if event.get("type") == "snapshot.created"
    ]
    reverted = reverted_step_ids(events)
    active = [
        event for event in created
        if str(event.get("step_id") or "") not in reverted
    ]
    return {
        "snapshot_count": len(created),
        "active_snapshot_count": len(active),
        "reverted_snapshot_count": len(reverted),
        "active_snapshot_file_count": len({
            str(event.get("target") or "")
            for event in active
            if event.get("target")
        }),
        "last_snapshot_step_id": str(created[-1].get("step_id") or "") if created else None,
    }


def active_snapshot_events(events: list[dict]) -> list[dict]:
    reverted = reverted_step_ids(events)
    return [
        event for event in events
        if event.get("type") == "snapshot.created"
        and str(event.get("step_id") or "") not in reverted
    ]


def turn_label(event: dict) -> str:
    return str(event.get("turn_id") or "ungrouped")


def format_session_diff_entries(
    session_id: str,
    entries: list[dict],
    include_diff: bool = False,
    limit: int = 10,
    diff_formatter=None,
) -> str:
    lines = [f"세션 변경 요약: {session_id}"]
    if not entries:
        lines.append("  변경된 파일 없음")
        return "\n".join(lines)

    total_added = sum(int(entry.get("added", 0)) for entry in entries)
    total_removed = sum(int(entry.get("removed", 0)) for entry in entries)
    changed_files = len({entry.get("target") for entry in entries})
    lines.append(f"  files: {changed_files}, +{total_added}/-{total_removed}")
    for entry in entries[-limit:]:
        lines.append(
            f"  {entry['status']}  +{entry['added']}/-{entry['removed']}  "
            f"{entry['operation']}  {entry['target']}  ({entry['step_id']})"
        )
        if include_diff and entry.get("diff"):
            diff_text = str(entry["diff"])
            lines.append(diff_formatter(diff_text) if diff_formatter else diff_text)
    return "\n".join(lines)


def diff_stats(diff_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def session_diff_entries_from_events(
    events: list[dict],
    diff_builder: Callable[[str, str, str], str],
) -> list[dict]:
    entries = []
    reverted = reverted_step_ids(events)
    for event in events:
        if event.get("type") != "snapshot.created":
            continue
        step_id = str(event.get("step_id") or "")
        if step_id in reverted:
            continue
        target = Path(str(event.get("target") or ""))
        backup = Path(str(event.get("backup") or ""))
        before = ""
        after = ""
        existed = bool(event.get("existed"))
        status = "modified" if existed else "added"
        try:
            if existed:
                before = backup.read_text(encoding="utf-8") if backup.exists() else ""
            if target.exists():
                after = target.read_text(encoding="utf-8")
            elif existed:
                status = "deleted"
            diff = diff_builder(before, after, str(target))
            added, removed = diff_stats(diff)
            entries.append({
                "step_id": step_id,
                "operation": event.get("operation"),
                "target": str(target),
                "status": status,
                "added": added,
                "removed": removed,
                "diff": diff,
            })
        except UnicodeDecodeError:
            entries.append({
                "step_id": step_id,
                "operation": event.get("operation"),
                "target": str(target),
                "status": "binary",
                "added": 0,
                "removed": 0,
                "diff": "(binary or non-utf8 file)",
            })
        except Exception as e:
            entries.append({
                "step_id": step_id,
                "operation": event.get("operation"),
                "target": str(target),
                "status": "error",
                "added": 0,
                "removed": 0,
                "diff": str(e),
            })
    return entries
