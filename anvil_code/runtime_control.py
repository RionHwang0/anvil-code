"""Cancellation primitives shared by model, tool, OCR, and UI runtimes."""
from __future__ import annotations

import subprocess
import threading
from collections.abc import Callable

from .runtime_logging import logger, run_cleanup

from anvil_code.platform_shell import kill_process_tree


class OperationCancelled(RuntimeError):
    """Raised when cooperative work observes a cancellation request."""


class CancellationToken:
    """Thread-safe cooperative cancellation with resource cleanup callbacks."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[], None]] = []
        self._reason = "cancelled"

    @property
    def event(self) -> threading.Event:
        return self._event

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        return self._reason

    def cancel(self, reason: str = "cancelled") -> bool:
        callbacks: list[Callable[[], None]]
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason or "cancelled"
            self._event.set()
            callbacks = list(reversed(self._callbacks))
            self._callbacks.clear()
        for callback in callbacks:
            run_cleanup(callback, "cancellation callback")
        return True

    def add_callback(self, callback: Callable[[], None]) -> Callable[[], None]:
        call_now = False
        with self._lock:
            if self._event.is_set():
                call_now = True
            else:
                self._callbacks.append(callback)
        if call_now:
            callback()

        def remove() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return remove

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise OperationCancelled(self.reason)


def terminate_process_tree(process: subprocess.Popen, grace_seconds: float = 0.5) -> None:
    """Terminate a subprocess group, then force-kill it if it remains alive."""
    if process.poll() is not None:
        return
    try:
        kill_process_tree(process)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except (ProcessLookupError, OSError):
            logger.debug("Unable to terminate process %s", process.pid, exc_info=True)
            return
    try:
        process.wait(timeout=max(0.0, grace_seconds))
        return
    except subprocess.TimeoutExpired:
        logger.debug("Process %s ignored graceful termination", process.pid)
    try:
        kill_process_tree(process, force=True)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except (ProcessLookupError, OSError):
            logger.debug("Unable to kill process %s", process.pid, exc_info=True)


