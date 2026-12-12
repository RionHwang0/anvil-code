"""Session persistence, filtering, and display helpers for Anvil Code."""
from __future__ import annotations

import json
from pathlib import Path

from anvil_code.atomic_io import atomic_write_text


def session_index_path(session_dir: Path) -> Path:
    return session_dir / "session-index.json"


def session_metadata_dir(session_dir: Path) -> Path:
    return session_dir / ".session-meta"


def session_metadata_path(session_dir: Path, session_id: str) -> Path:
    safe_id = "".join(char for char in session_id if char.isalnum() or char in "-_.")
    return session_metadata_dir(session_dir) / f"{safe_id or 'session'}.json"


def save_session_messages(session_dir: Path, session_id: str, messages: list) -> Path:
    session_dir.mkdir(parents=True, exist_ok=True)
    path = session_dir / f"{session_id}.json"
    atomic_write_text(path, json.dumps(messages, ensure_ascii=False, indent=2))
    return path


def load_session_messages(session_dir: Path, session_id: str) -> list | None:
    path = session_dir / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, list) else None


def list_session_ids(session_dir: Path) -> list[str]:
    if not session_dir.exists():
        return []
    return sorted(p.stem for p in session_dir.glob("*.json") if p.name != "session-index.json")


def load_session_index(session_dir: Path) -> dict[str, dict]:
    path = session_index_path(session_dir)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    else:
        data = {}
    index = data if isinstance(data, dict) else {}
    metadata_root = session_metadata_dir(session_dir)
    if metadata_root.exists():
        for metadata_path in metadata_root.glob("*.json"):
            try:
                entry = json.loads(metadata_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(entry, dict):
                continue
            session_id = str(entry.pop("_session_id", metadata_path.stem))
            index[session_id] = {**dict(index.get(session_id) or {}), **entry}
    return index


def update_session_metadata_record(
    session_dir: Path,
    session_id: str,
    fields: dict[str, object],
    now_iso: str,
) -> dict[str, object]:
    """Update one session without rewriting the global session index."""
    path = session_metadata_path(session_dir, session_id)
    existing: dict | None = None
    if path.exists():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                value.pop("_session_id", None)
                existing = value
        except Exception:
            existing = None
    if existing is None:
        existing = load_session_index(session_dir).get(session_id)
    entry = session_metadata_entry(existing, fields, now_iso)
    atomic_write_text(
        path,
        json.dumps({"_session_id": session_id, **entry}, ensure_ascii=False, indent=2, default=str),
    )
    return entry


def session_metadata_entry(existing: dict | None, fields: dict[str, object], now_iso: str) -> dict[str, object]:
    entry: dict[str, object] = dict(existing or {})
    entry.setdefault("created_at", now_iso)
    entry["updated_at"] = now_iso
    for key, value in fields.items():
        if value is not None:
            entry[key] = value
    return entry


def session_busy_payload(status: str, now_iso: str, fields: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "busy": True,
        "busy_status": status,
        "busy_since": now_iso,
        **(fields or {}),
    }


def session_idle_payload(status: str, now_iso: str, fields: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "busy": False,
        "busy_status": status,
        "busy_cleared_at": now_iso,
        **(fields or {}),
    }


def task_job_identity_fields(process_id: int, process_started_at: str) -> dict[str, object]:
    return {
        "task_job_process_id": process_id,
        "task_job_process_started_at": process_started_at,
    }


def task_job_metadata(
    task_job_id: str,
    parent_session_id: str | None,
    agent_name: str,
    task: str,
    started_at: str,
    process_id: int,
    process_started_at: str,
) -> dict[str, object]:
    return {
        "task_job_id": task_job_id,
        "task_job_status": "running",
        "task_job_started_at": started_at,
        "task_job_parent_session_id": parent_session_id,
        "task_job_agent": agent_name,
        "task_job_task_chars": len(task),
        **task_job_identity_fields(process_id, process_started_at),
    }


