"""JSONL session event and part log helpers for Anvil Code."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def session_jsonl_path(base_dir: Path, session_id: str) -> Path:
    return base_dir / f"{session_id}.jsonl"


def append_jsonl_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def write_jsonl_record_if_enabled(path: Path, record: dict, enabled: bool = True) -> bool:
    if not enabled:
        return False
    try:
        append_jsonl_record(path, record)
        return True
    except Exception:
        return False


def write_event_record_if_enabled(
    base_dir: Path,
    session_id: str,
    event_type: str,
    payload: dict | None = None,
    enabled: bool = True,
) -> bool:
    return write_jsonl_record_if_enabled(
        session_jsonl_path(base_dir, session_id),
        event_record(session_id, event_type, payload),
        enabled,
    )


def event_record(session_id: str, event_type: str, payload: dict | None = None) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "type": event_type,
        "payload": payload or {},
    }


