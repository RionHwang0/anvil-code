"""Thread-safe control state for one interactive model turn."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Callable
from uuid import uuid4

from .runtime_logging import run_cleanup as run_cleanup_callback


@dataclass(frozen=True)
class SteeringMessage:
    """A user instruction queued for an active model turn."""

    id: str
    text: str


class TurnController:
    """Coordinate steering and interruption without concurrent model turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_turn_id: str | None = None
        self._phase = "idle"
        self._pending: deque[SteeringMessage] = deque()
        self._interrupt_requested = False
        self._stream_closer: Callable[[], None] | None = None
        self._interrupt_callbacks: set[Callable[[], None]] = set()

    def start_turn(self) -> str:
        with self._lock:
            if self._active_turn_id is not None:
                raise RuntimeError("A model turn is already active")
            turn_id = f"interactive-{uuid4().hex[:12]}"
            self._active_turn_id = turn_id
            self._phase = "model"
            self._interrupt_requested = False
            return turn_id

    def is_active(self) -> bool:
        with self._lock:
            return self._active_turn_id is not None

    def active_turn_id(self) -> str | None:
        with self._lock:
            return self._active_turn_id

    def set_phase(self, turn_id: str, phase: str) -> bool:
        with self._lock:
            if self._active_turn_id != turn_id:
                return False
            self._phase = phase
            return True

    def phase(self) -> str:
        with self._lock:
            return self._phase

    def queue_steering(self, text: str, turn_id: str | None = None) -> SteeringMessage:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Steering text must not be empty")
        with self._lock:
            if self._active_turn_id is None:
                raise RuntimeError("There is no active model turn")
            if turn_id is not None and self._active_turn_id != turn_id:
                raise RuntimeError("The target model turn is no longer active")
            message = SteeringMessage(id=f"steer-{uuid4().hex[:10]}", text=cleaned)
            self._pending.append(message)
            return message

    def pending(self, turn_id: str | None = None) -> list[SteeringMessage]:
        with self._lock:
            if turn_id is not None and self._active_turn_id != turn_id:
                return []
            return list(self._pending)

    def pop_latest(self, turn_id: str | None = None) -> SteeringMessage | None:
        with self._lock:
            if turn_id is not None and self._active_turn_id != turn_id:
                return None
            if not self._pending:
                return None
            return self._pending.pop()

    def drain_steering(self, turn_id: str) -> list[SteeringMessage]:
        with self._lock:
            if self._active_turn_id != turn_id:
                return []
            messages = list(self._pending)
            self._pending.clear()
            return messages

    def request_interrupt(self, turn_id: str | None = None) -> bool:
        closer: Callable[[], None] | None
        callbacks: list[Callable[[], None]]
        with self._lock:
            if self._active_turn_id is None:
                return False
            if turn_id is not None and self._active_turn_id != turn_id:
                return False
            self._interrupt_requested = True
            self._phase = "interrupting"
            closer = self._stream_closer
            callbacks = list(self._interrupt_callbacks)
        def run_cleanup() -> None:
            if closer is not None:
                run_cleanup_callback(closer, "stream closer")
            for callback in callbacks:
                run_cleanup_callback(callback, "turn interrupt callback")

        # Stream and process cleanup may block in network or OS waits. Never run
        # it on Textual's event-loop thread.
        if closer is not None or callbacks:
            threading.Thread(
                target=run_cleanup,
                name=f"anvil-code-interrupt-{self._active_turn_id or 'turn'}",
                daemon=True,
            ).start()
        return True

    def add_interrupt_callback(self, turn_id: str, callback: Callable[[], None]) -> bool:
        """Register cleanup for active work and run it immediately if interrupted."""
        call_now = False
        with self._lock:
            if self._active_turn_id != turn_id:
                return False
            self._interrupt_callbacks.add(callback)
            call_now = self._interrupt_requested
        if call_now:
            run_cleanup_callback(callback, "late turn interrupt callback")
        return True

    def remove_interrupt_callback(self, turn_id: str, callback: Callable[[], None]) -> bool:
        with self._lock:
            if self._active_turn_id != turn_id:
                return False
            self._interrupt_callbacks.discard(callback)
            return True

    def set_stream_closer(
        self,
        turn_id: str,
        closer: Callable[[], None] | None,
    ) -> bool:
        with self._lock:
            if self._active_turn_id != turn_id:
                return False
            self._stream_closer = closer
            return True

    def interrupt_requested(self, turn_id: str) -> bool:
        with self._lock:
            return self._active_turn_id == turn_id and self._interrupt_requested

    def clear_interrupt(self, turn_id: str) -> bool:
        with self._lock:
            if self._active_turn_id != turn_id:
                return False
            self._interrupt_requested = False
            return True

    def finish_turn(self, turn_id: str) -> list[SteeringMessage]:
        """Finish a turn and atomically return any late steering messages."""
        with self._lock:
            if self._active_turn_id != turn_id:
                return []
            remaining = list(self._pending)
            self._pending.clear()
            self._active_turn_id = None
            self._phase = "idle"
            self._interrupt_requested = False
            self._stream_closer = None
            self._interrupt_callbacks.clear()
            return remaining
