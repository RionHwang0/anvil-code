"""Thread-safe buffering and coalescing for provider runtime events."""
from __future__ import annotations

from datetime import datetime, timezone
import queue
from collections.abc import Callable
from typing import Any

from anvil_code.runtime_logging import logger


class RuntimeEventBuffer:
    """Move high-frequency provider events onto the UI thread in batches."""

    def __init__(self) -> None:
        self._events: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

    def put(self, event: dict[str, Any]) -> None:
        self._events.put(dict(event))

    def drain(
        self,
        handler: Callable[[dict[str, Any]], None],
        max_events: int | None = 256,
    ) -> int:
        processed = 0
        deltas: list[str] = []
        content_chars = 0

        def flush_deltas() -> None:
            nonlocal content_chars
            if not deltas:
                return
            handler({
                "type": "assistant.delta",
                "delta": "".join(deltas),
                "content_chars": content_chars,
            })
            deltas.clear()
            content_chars = 0

        while max_events is None or processed < max_events:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            processed += 1
            if str(event.get("type") or "") == "assistant.delta":
                delta = str(event.get("delta") or "")
                if delta:
                    deltas.append(delta)
                    content_chars = int(
                        event.get("content_chars")
                        or content_chars + len(delta)
                    )
                continue
            flush_deltas()
            handler(event)
        flush_deltas()
        return processed


def emit_runtime_event(event_sink, event_type: str, **payload: object) -> None:
    if not event_sink:
        return
    try:
        event_sink({
            "type": event_type,
            "ts": datetime.now(timezone.utc).isoformat(),
            **payload,
        })
    except Exception:
        logger.warning("Runtime event delivery failed: %s", event_type, exc_info=True)
