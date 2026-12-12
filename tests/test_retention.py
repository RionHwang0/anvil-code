"""Old sessions and their records are removed together; recent ones and the current session stay."""
from __future__ import annotations

import os
import time

from anvil_code import app

os.environ.setdefault("OPENAI_API_KEY", "test-key")


def _age(path, days):
    stamp = time.time() - days * 86_400
    os.utime(path, (stamp, stamp))


def _session(base, session_id, days):
    app.session_store.save_session(session_id, [{"role": "user", "content": "hi"}])
    app.session_store.log_event(session_id, "session.started", {})
    snapshot = app.runtime_env.SNAPSHOT_DIR / session_id
    snapshot.mkdir(parents=True)
    (snapshot / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    paths = [
        app.runtime_env.SESSION_DIR / f"{session_id}.json",
        app.runtime_env.EVENT_DIR / f"{session_id}.jsonl",
        snapshot / "manifest.jsonl",
        snapshot,
    ]
    for path in paths:
        _age(path, days)
    return paths


def test_old_sessions_go_with_their_records_and_recent_ones_stay(runtime, monkeypatch):
    monkeypatch.setattr(app.config_store, "configured_int", lambda keys, default: 30 if keys == ["retention", "days"] else default)
    old = _session(runtime, "old-one", 45)
    recent = _session(runtime, "recent-one", 3)
    current = _session(runtime, "current-one", 45)
    app.runtime_env.TASK_LOG_DIR.mkdir(parents=True)
    old_log, new_log = app.runtime_env.TASK_LOG_DIR / "b_old.log", app.runtime_env.TASK_LOG_DIR / "b_new.log"
    old_log.write_text("x", encoding="utf-8")
    new_log.write_text("x", encoding="utf-8")
    _age(old_log, 45)

    app.session_store.update_session_metadata("child-without-conversation", role="task")
    orphan = app.runtime_env.SESSION_DIR / ".session-meta" / "child-without-conversation.json"
    _age(orphan, 45)

    removed = app.session_store.remove_old_records("current-one")

    assert not orphan.exists()

    assert removed == {"sessions": 1, "events": 1, "snapshots": 1, "task_logs": 1}
    assert not old_log.exists() and new_log.exists()
    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in recent + current)
    assert "old-one" not in app.session_store.list_sessions()
    assert "old-one" not in app.session_store._load_session_index()


def test_nothing_is_removed_unless_a_number_of_days_is_set(runtime):
    old = _session(runtime, "old-one", 400)
    assert app.config_store.configured_int(["retention", "days"], 30) == 0
    assert sum(app.session_store.remove_old_records().values()) == 0
    assert all(path.exists() for path in old)
