"""Bounded transcript and streaming-tail state for the Textual UI."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


class BoundedTranscript:
    def __init__(self, limit: int = 800) -> None:
        self.limit = max(50, int(limit))
        self.plain: deque[str] = deque(maxlen=self.limit)
        self.markup: deque[str] = deque(maxlen=self.limit)
        self.dropped = 0

    def append(self, markup: str, plain: str) -> None:
        if len(self.plain) == self.limit:
            self.dropped += 1
        self.plain.append(plain)
        self.markup.append(markup)

    def clear(self) -> None:
        self.plain.clear()
        self.markup.clear()
        self.dropped = 0

    def replace_last_markup(self, markup: str) -> None:
        if self.markup:
            self.markup[-1] = markup


@dataclass
class StreamingTextBuffer:
    segment_limit: int = 4096
    chunks: list[str] = field(default_factory=list)
    segment: str = ""
    _pending_parts: deque[str] = field(default_factory=deque)
    _pending_size: int = 0

    @property
    def pending_size(self) -> int:
        return self._pending_size

    @property
    def has_pending(self) -> bool:
        return self._pending_size > 0

    def reset(self) -> None:
        self.chunks.clear()
        self.segment = ""
        self._pending_parts.clear()
        self._pending_size = 0

    def queue(self, text: str) -> None:
        if text:
            self._pending_parts.append(text)
            self._pending_size += len(text)

    def take(self, size: int) -> str:
        remaining = min(max(0, size), self._pending_size)
        if not remaining:
            return ""
        parts: list[str] = []
        while remaining and self._pending_parts:
            current = self._pending_parts.popleft()
            if len(current) <= remaining:
                parts.append(current)
                remaining -= len(current)
                self._pending_size -= len(current)
                continue
            parts.append(current[:remaining])
            self._pending_parts.appendleft(current[remaining:])
            self._pending_size -= remaining
            remaining = 0
        chunk = "".join(parts)
        if chunk:
            self.chunks.append(chunk)
            self.segment += chunk
        return chunk

    def flush(self) -> str:
        return self.take(self._pending_size)

    def trim_display_segment(self, limit: int, marker: str = "\n... earlier streamed text hidden from the UI ...\n") -> bool:
        """Bound the rendered tail without discarding the canonical full text."""
        maximum = max(1024, int(limit))
        if len(self.segment) <= maximum:
            return False
        tail_size = max(1, maximum - len(marker))
        self.segment = marker + self.segment[-tail_size:]
        return True

    def full_text(self) -> str:
        return "".join(self.chunks) + "".join(self._pending_parts)

    def split_segment(self) -> tuple[str, str] | None:
        if len(self.segment) <= self.segment_limit:
            return None
        split_at = self.segment.rfind("\n", 0, self.segment_limit)
        if split_at < self.segment_limit // 2:
            split_at = self.segment_limit
        else:
            split_at += 1
        sealed = self.segment[:split_at]
        self.segment = self.segment[split_at:]
        return sealed, self.segment
