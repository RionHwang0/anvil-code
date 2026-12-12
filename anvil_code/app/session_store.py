"""Saved sessions, the session index, background task records and the event log."""
from __future__ import annotations
import threading

import os
from datetime import datetime, timezone

from anvil_code.image_input import (
    ImageAttachment,
    read_image_attachment,
)
from anvil_code.ocr_client import (
    augment_prompt_with_ocr,
    ocr_config_from_app_config,
)
from anvil_code.runtime_logging import logger
from anvil_code.session_log import (
    write_event_record_if_enabled,
)
from anvil_code.session_index import (
    list_session_ids,
    load_session_index,
    load_session_messages,
    save_session_messages,
    session_busy_payload,
    session_idle_payload,
    update_session_metadata_record,
)
from anvil_code.retention import remove_old_runtime_files
from anvil_code.app import (
    config_store,
    runtime_env,
)


# ── 세션 지속성 ───────────────────────────────────────────────────────────────

def save_session(session_id: str, messages: list) -> None:
    save_session_messages(runtime_env.SESSION_DIR, session_id, messages)
    update_session_metadata(session_id, message_count=len(messages))

def load_session(session_id: str) -> list | None:
    return load_session_messages(runtime_env.SESSION_DIR, session_id)

def list_sessions() -> list:
    return list_session_ids(runtime_env.SESSION_DIR)


def _load_session_index() -> dict[str, dict]:
    return load_session_index(runtime_env.SESSION_DIR)


def update_session_metadata(session_id: str, **fields: object) -> None:
    if not session_id:
        return
    try:
        with runtime_env.SESSION_INDEX_LOCK:
            update_session_metadata_record(
                runtime_env.SESSION_DIR,
                session_id,
                dict(fields),
                datetime.now(timezone.utc).isoformat(),
            )
    except Exception:
        logger.warning("Failed to update session metadata for %s", session_id, exc_info=True)


def set_session_busy(session_id: str | None, status: str, **fields: object) -> None:
    if not session_id:
        return
    payload = session_busy_payload(status, datetime.now(timezone.utc).isoformat(), dict(fields))
    update_session_metadata(session_id, **payload)
    log_event(session_id, "session.busy", payload)


def clear_session_busy(session_id: str | None, status: str = "idle", **fields: object) -> None:
    if not session_id:
        return
    payload = session_idle_payload(status, datetime.now(timezone.utc).isoformat(), dict(fields))
    update_session_metadata(session_id, **payload)
    log_event(session_id, "session.idle", payload)


# ── 세션 이벤트 로그 ─────────────────────────────────────────────────────────


def log_event(session_id: str, event_type: str, payload: dict | None = None) -> None:
    write_event_record_if_enabled(
        runtime_env.EVENT_DIR,
        session_id,
        event_type,
        payload,
        config_store.configured_bool(["events", "enabled"], True),
    )


def log_task_event(event_type: str, payload: dict[str, object]) -> None:
    session_id = str(payload.get("session_id") or "")
    if session_id:
        log_event(session_id, event_type, payload)


def _image_input_max_bytes() -> int:
    return config_store.configured_int(["imageInput", "maxBytes"], 20 * 1024 * 1024)


def attach_image_for_prompt(
    pending: list[ImageAttachment],
    raw_path: str,
    session_id: str | None = None,
) -> str:
    image = read_image_attachment(
        raw_path,
        image_id=(pending[-1].id + 1 if pending else 1),
        cwd=os.getcwd(),
        max_bytes=_image_input_max_bytes(),
    )
    pending.append(image)
    return f"{image.ref} {image.name} attached. OCR will run with GLM-OCR on submit."


def detach_image_for_prompt(pending: list[ImageAttachment], raw: str = "") -> str:
    target = raw.strip()
    if not pending:
        return "attached images: none"
    if not target or target.lower() in {"all", "*"}:
        count = len(pending)
        pending.clear()
        return f"detached {count} image(s)."
    try:
        image_id = int(target.lstrip("#"))
    except ValueError:
        return "usage: /detach <image-id|all>"
    before = len(pending)
    pending[:] = [image for image in pending if image.id != image_id]
    if len(pending) == before:
        return f"image not found: {image_id}"
    return f"detached [Image #{image_id}]"


def prepare_user_message_with_images(
    user_input: str,
    pending: list[ImageAttachment],
    session_id: str | None = None,
    progress_callback=None,
    should_cancel=None,
) -> tuple[str, str]:
    if not pending:
        return user_input, ""
    attachments = list(pending)
    ocr_config = ocr_config_from_app_config(config_store.load_config(), os.environ)
    augmented, results = augment_prompt_with_ocr(
        user_input,
        attachments,
        ocr_config,
        progress_callback=progress_callback,
        should_cancel=should_cancel,
    )
    ok_count = sum(1 for result in results if result.ok)
    pending.clear()
    summary = f"images {len(attachments)} · OCR {ok_count}/{len(attachments)}"
    return augmented, summary


def remove_old_records(keep_session_id: str = "") -> dict[str, int]:
    """Remove sessions and their records older than `retention.days`; the session being started stays."""
    return remove_old_runtime_files(
        session_dir=runtime_env.SESSION_DIR,
        event_dir=runtime_env.EVENT_DIR,
        snapshot_dir=runtime_env.SNAPSHOT_DIR,
        task_log_dir=runtime_env.TASK_LOG_DIR,
        days=config_store.configured_int(["retention", "days"], 0),
        keep_session_ids=frozenset({keep_session_id} if keep_session_id else ()),
    )


def remove_old_records_in_background(keep_session_id: str = "") -> None:
    """Start-up must not wait for this, and a failure here must never stop a session."""
    def run() -> None:
        try:
            with runtime_env.SESSION_INDEX_LOCK:
                remove_old_records(keep_session_id)
        except Exception:
            logger.warning("Failed to remove old session records", exc_info=True)

    threading.Thread(target=run, name="remove-old-records", daemon=True).start()
