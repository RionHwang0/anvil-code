"""Removing saved sessions and their records once they are older than a number of days."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from anvil_code.atomic_io import atomic_write_text
from anvil_code.session_index import session_index_path, session_metadata_path

DAY_SECONDS = 86_400


def _newest_mtime(path: Path) -> float:
    newest = path.stat().st_mtime
    if path.is_dir():
        for child in path.rglob("*"):
            try:
                newest = max(newest, child.stat().st_mtime)
            except OSError:
                continue
    return newest


def _remove(path: Path) -> bool:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return True
    except OSError:
        return False


def remove_old_runtime_files(
    *,
    session_dir: Path,
    event_dir: Path,
    snapshot_dir: Path,
    task_log_dir: Path,
    days: int,
    keep_session_ids: frozenset[str] = frozenset(),
    now: float | None = None,
) -> dict[str, int]:
    """Delete what has not been touched for `days` days. 0 or less keeps everything.

    A session goes together with its event log, snapshots and index entry, so
    nothing is left pointing at a conversation that no longer exists. Sessions
    named in `keep_session_ids` (the one being started) are never removed.
    """
    removed = {"sessions": 0, "events": 0, "snapshots": 0, "task_logs": 0}
    if days <= 0:
        return removed
    cutoff = (time.time() if now is None else now) - days * DAY_SECONDS

    def is_old(path: Path) -> bool:
        try:
            return _newest_mtime(path) < cutoff
        except OSError:
            return False

    gone: set[str] = set()
    if session_dir.is_dir():
        for path in session_dir.glob("*.json"):
            session_id = path.stem
            if path == session_index_path(session_dir) or session_id in keep_session_ids or not is_old(path):
                continue
            if _remove(path):
                gone.add(session_id)
                removed["sessions"] += 1
                _remove(session_metadata_path(session_dir, session_id))
        # Records of sessions that never saved a conversation (or lost it) age out on their own.
        for meta_path in session_metadata_path(session_dir, "x").parent.glob("*.json"):
            if meta_path.stem in keep_session_ids or (session_dir / f"{meta_path.stem}.json").exists():
                continue
            if is_old(meta_path):
                _remove(meta_path)
        index_path = session_index_path(session_dir)
        if gone and index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                index = None
            if isinstance(index, dict) and gone & set(index):
                atomic_write_text(
                    index_path,
                    json.dumps({key: value for key, value in index.items() if key not in gone}, ensure_ascii=False, indent=2),
                )
    for directory, pattern, counter in (
        (event_dir, "*.jsonl", "events"),
        (snapshot_dir, "*", "snapshots"),
        (task_log_dir, "*.log", "task_logs"),
    ):
        if not directory.is_dir():
            continue
        for path in directory.glob(pattern):
            if path.stem in keep_session_ids or path.name in keep_session_ids:
                continue
            if (path.stem in gone or path.name in gone or is_old(path)) and _remove(path):
                removed[counter] += 1
    return removed
