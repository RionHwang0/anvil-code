"""Managed background task support for long-running shell commands."""
from __future__ import annotations

import re
import subprocess

from anvil_code.platform_shell import shell_arguments, shell_environment
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

from anvil_code.tools.bash_analysis import ANSI_ESCAPE_RE
from anvil_code.runtime_control import CancellationToken, terminate_process_tree
from anvil_code.runtime_logging import logger


PROMPT_PATTERNS = [
    re.compile(r"\(y/n\)", re.I),
    re.compile(r"\[y/n\]", re.I),
    re.compile(r"\(yes/no\)", re.I),
    re.compile(r"\b(?:Do you|Would you|Shall I|Are you sure|Ready to)\b.*\?\s*$", re.I),
    re.compile(r"Press (any key|Enter)", re.I),
    re.compile(r"Continue\?", re.I),
    re.compile(r"Overwrite\?", re.I),
]

LONG_RUNNING_PATTERNS = [
    re.compile(r"\b(npm|pnpm|yarn)\s+(install|dev|start|serve|build)\b"),
    re.compile(r"\b(docker|podman)\s+(build|run|compose)\b"),
    re.compile(r"\b(pytest|tox|gradle|mvn|make)\b"),
    re.compile(r"\b(uvicorn|gunicorn|python\s+-m\s+http\.server|tail\s+-f|watch)\b"),
]


EventCallback = Callable[[str, dict[str, object]], None]
RuntimeEventCallback = Callable[[dict[str, object]], None]


def looks_like_prompt(tail: str) -> bool:
    last_line = tail.rstrip().split("\n")[-1] if tail.strip() else ""
    return any(pattern.search(last_line) for pattern in PROMPT_PATTERNS)


def should_auto_background(command: str) -> bool:
    return any(pattern.search(command) for pattern in LONG_RUNNING_PATTERNS)


def task_output_path(base_dir: Path, task_id: str) -> Path:
    return base_dir / "tasks" / f"{task_id}.log"


@dataclass
class ManagedTask:
    task_id: str
    command: str
    description: str
    workdir: str
    output_path: Path
    process: subprocess.Popen
    started_at: float
    timeout: float
    session_id: str | None = None
    tool_call_id: str | None = None
    background: bool = False
    status: str = "running"
    exit_code: int | None = None
    ended_at: float | None = None
    last_size: int = 0
    last_growth_at: float = field(default_factory=time.monotonic)
    notified: bool = False
    stalled: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def elapsed_seconds(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


class TaskNotificationQueue:
    def __init__(self, max_items: int = 1000) -> None:
        self._items: deque[tuple[str | None, str]] = deque(maxlen=max(20, max_items))
        self._lock = threading.Lock()

    def enqueue(self, message: str, session_id: str | None = None) -> None:
        """Keep a notice for the session that started the work (no session: anyone may take it)."""
        with self._lock:
            self._items.append((session_id or None, message))

    def _mine(self, owner: str | None, session_id: str | None) -> bool:
        return session_id is None or owner is None or owner == session_id

    def drain(self, limit: int = 20, session_id: str | None = None) -> list[str]:
        """Take waiting notices. With a session id, only that session's; others stay for their owner."""
        items: list[str] = []
        with self._lock:
            kept: list[tuple[str | None, str]] = []
            while self._items:
                owner, message = self._items.popleft()
                if len(items) < limit and self._mine(owner, session_id):
                    items.append(message)
                else:
                    kept.append((owner, message))
            self._items.extend(kept)
        return items

    def pending(self, session_id: str | None = None) -> int:
        """How many notices wait, without taking them."""
        with self._lock:
            return sum(1 for owner, _ in self._items if self._mine(owner, session_id))


class TaskRegistry:
    def __init__(
        self,
        base_dir: Path,
        notifications: TaskNotificationQueue | None = None,
        max_history: int = 200,
    ) -> None:
        self.base_dir = base_dir
        self.notifications = notifications or TaskNotificationQueue()
        self.max_history = max(20, max_history)
        self._tasks: dict[str, ManagedTask] = {}
        self._lock = threading.RLock()

    def start_bash(
        self,
        *,
        command: str,
        description: str,
        workdir: str,
        timeout: float,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        run_in_background: bool = False,
        foreground_budget: float = 8.0,
        stall_seconds: float = 45.0,
        event_callback: EventCallback | None = None,
        runtime_event_callback: RuntimeEventCallback | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> tuple[str, ManagedTask]:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        task_id = f"b_{uuid4().hex[:10]}"
        output_path = task_output_path(self.base_dir, task_id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_file = output_path.open("w", encoding="utf-8", errors="replace")
        try:
            process = subprocess.Popen(
                cwd=workdir,
                # the marker lets programs know the agent started them
                env=shell_environment({"ANVIL_CODE_AGENT_SHELL": "1"}),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                **shell_arguments(command),
            )
        except Exception:
            output_file.close()
            raise
        task = ManagedTask(
            task_id=task_id,
            command=command,
            description=description or command[:80],
            workdir=workdir,
            output_path=output_path,
            process=process,
            started_at=time.monotonic(),
            timeout=timeout,
            session_id=session_id,
            tool_call_id=tool_call_id,
            background=run_in_background,
        )
        with self._lock:
            self._tasks[task_id] = task
            self._prune_completed_locked()
        remove_cancel_callback = (
            cancellation_token.add_callback(lambda: terminate_process_tree(process))
            if cancellation_token is not None
            else None
        )
        self._emit(event_callback, session_id, "task.started", self.snapshot(task_id))
        self._emit_runtime(runtime_event_callback, "task.started", **self.snapshot(task_id))

        reader = threading.Thread(
            target=self._reader_loop,
            args=(task, output_file, event_callback, runtime_event_callback),
            daemon=True,
            name=f"anvil-code-task-reader-{task_id}",
        )
        reader.start()
        watcher = threading.Thread(
            target=self._watch_loop,
            args=(task, stall_seconds, event_callback, runtime_event_callback),
            daemon=True,
            name=f"anvil-code-task-watch-{task_id}",
        )
        watcher.start()

        # Only an explicit request skips the wait. Test runners and builds are
        # watched for the foreground budget first, so a quick run returns its
        # output in the same step instead of costing extra rounds to fetch it.
        if run_in_background:
            self.background(task_id, "requested", event_callback, runtime_event_callback)
            if remove_cancel_callback is not None:
                remove_cancel_callback()
            return "backgrounded", task

        deadline = time.monotonic() + min(max(0.1, foreground_budget), max(0.1, timeout))
        last_tail_at = 0.0
        last_tail = ""
        while time.monotonic() < deadline:
            # Show the command's latest output while it is being waited on.
            if runtime_event_callback is not None and time.monotonic() - last_tail_at >= 0.5:
                last_tail_at = time.monotonic()
                tail = self.read_tail(task_id, 1_500)
                if tail and tail != last_tail:
                    last_tail = tail
                    self._emit_runtime(runtime_event_callback, "tool.output", tool_call_id=tool_call_id, tail=tail)
            if cancellation_token is not None and cancellation_token.cancelled:
                terminate_process_tree(process)
                reader.join(timeout=1.0)
                if remove_cancel_callback is not None:
                    remove_cancel_callback()
                return "completed", task
            if process.poll() is not None:
                reader.join(timeout=1.0)
                if remove_cancel_callback is not None:
                    remove_cancel_callback()
                return "completed", task
            time.sleep(0.05)

        if process.poll() is None:
            self.background(task_id, "timeout", event_callback, runtime_event_callback)
            if remove_cancel_callback is not None:
                remove_cancel_callback()
            return "backgrounded", task
        reader.join(timeout=1.0)
        if remove_cancel_callback is not None:
            remove_cancel_callback()
        return "completed", task

    def background(
        self,
        task_id: str,
        reason: str,
        event_callback: EventCallback | None = None,
        runtime_event_callback: RuntimeEventCallback | None = None,
    ) -> bool:
        task = self.get(task_id)
        if task is None:
            return False
        with task.lock:
            if task.status != "running":
                return False
            task.background = True
        payload = {**self.snapshot(task_id), "reason": reason}
        self._emit(event_callback, task.session_id, "task.backgrounded", payload)
        self._emit_runtime(runtime_event_callback, "task.backgrounded", **payload)
        return True

    def kill(self, task_id: str, reason: str = "user") -> tuple[bool, str]:
        task = self.get(task_id)
        if task is None:
            return False, f"task not found: {task_id}"
        if task.process.poll() is not None:
            return False, f"task already exited: {task_id}"
        try:
            terminate_process_tree(task.process)
            with task.lock:
                task.status = "killed"
                task.ended_at = time.monotonic()
                task.notified = True
            self.notifications.enqueue(self._terminal_notification(task, "killed", reason), task.session_id)
            return True, f"stopped task {task_id}"
        except Exception as exc:
            return False, f"failed to stop task {task_id}: {exc}"

    def get(self, task_id: str) -> ManagedTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> list[dict[str, object]]:
        with self._lock:
            ids = list(self._tasks)
        return [self.snapshot(task_id) for task_id in ids]

    def snapshot(self, task_id: str) -> dict[str, object]:
        task = self.get(task_id)
        if task is None:
            return {"task_id": task_id, "status": "missing"}
        try:
            size = task.output_path.stat().st_size
        except Exception:
            size = task.last_size
        with task.lock:
            return {
                "task_id": task.task_id,
                "command": task.command,
                "description": task.description,
                "workdir": task.workdir,
                "status": task.status,
                "background": task.background,
                "stalled": task.stalled,
                "pid": int(task.process.pid),
                "exit_code": task.exit_code,
                "elapsed_seconds": round(task.elapsed_seconds(), 1),
                "output_file": str(task.output_path),
                "output_size": size,
                "session_id": task.session_id,
                "tool_call_id": task.tool_call_id,
            }

    def format_tasks(self) -> str:
        rows = self.list()
        if not rows:
            return "No managed tasks."
        lines = ["Managed tasks:"]
        for row in rows:
            bg = " background" if row.get("background") else ""
            stalled = " stalled" if row.get("stalled") else ""
            lines.append(
                f"  - {row['task_id']}: {row['status']}{bg}{stalled} "
                f"{row['elapsed_seconds']}s pid={row['pid']} {row['description']}"
            )
            lines.append(f"    output: {row['output_file']}")
        return "\n".join(lines)

    def read_tail(self, task_id: str, max_chars: int = 4000) -> str:
        task = self.get(task_id)
        if task is None:
            return f"task not found: {task_id}"
        return _tail_text(task.output_path, max_chars)

    def drain_notifications(self, session_id: str | None = None) -> list[str]:
        return self.notifications.drain(session_id=session_id)

    def pending_notifications(self, session_id: str | None = None) -> int:
        return self.notifications.pending(session_id)

    def _reader_loop(
        self,
        task: ManagedTask,
        output_file,
        event_callback: EventCallback | None,
        runtime_event_callback: RuntimeEventCallback | None,
    ) -> None:
        try:
            assert task.process.stdout is not None
            for chunk in task.process.stdout:
                output_file.write(chunk)
                output_file.flush()
                with task.lock:
                    task.last_growth_at = time.monotonic()
                    try:
                        task.last_size = task.output_path.stat().st_size
                    except Exception:
                        task.last_size += len(chunk.encode("utf-8", errors="replace"))
        finally:
            try:
                output_file.close()
            except Exception:
                logger.debug("Failed to close task output for %s", task.task_id, exc_info=True)
            code = task.process.wait()
            with task.lock:
                if task.status != "killed":
                    task.status = "completed" if code == 0 else "failed"
                task.exit_code = int(code)
                task.ended_at = time.monotonic()
            payload = self.snapshot(task.task_id)
            event_type = "task.completed" if task.status == "completed" else "task.failed"
            self._emit(event_callback, task.session_id, event_type, payload)
            self._emit_runtime(runtime_event_callback, event_type, **payload)
            if task.background and not task.notified:
                task.notified = True
                self.notifications.enqueue(self._terminal_notification(task, str(task.status), code), task.session_id)
            with self._lock:
                self._prune_completed_locked()

    def _watch_loop(
        self,
        task: ManagedTask,
        stall_seconds: float,
        event_callback: EventCallback | None,
        runtime_event_callback: RuntimeEventCallback | None,
    ) -> None:
        while task.process.poll() is None:
            time.sleep(5.0)
            if task.process.poll() is not None:
                return
            with task.lock:
                no_growth = time.monotonic() - task.last_growth_at
                already_stalled = task.stalled
            if already_stalled or no_growth < stall_seconds:
                continue
            tail = _tail_text(task.output_path, 1024)
            if not looks_like_prompt(tail):
                with task.lock:
                    task.last_growth_at = time.monotonic()
                continue
            with task.lock:
                task.stalled = True
            payload = {**self.snapshot(task.task_id), "last_output": tail}
            self._emit(event_callback, task.session_id, "task.stalled", payload)
            self._emit_runtime(runtime_event_callback, "task.stalled", **payload)
            self.notifications.enqueue(self._stall_notification(task, tail), task.session_id)
            return

    def _terminal_notification(self, task: ManagedTask, status: str, detail: object = None) -> str:
        if status == "completed":
            summary = f'Background command "{_xml_escape(task.description)}" completed'
            if detail is not None:
                summary += f" (exit code {detail})"
        elif status == "failed":
            summary = f'Background command "{_xml_escape(task.description)}" failed'
            if detail is not None:
                summary += f" (exit code {detail})"
        elif status == "killed":
            summary = f'Background command "{_xml_escape(task.description)}" was stopped'
            if detail:
                summary += f" ({_xml_escape(str(detail))})"
        else:
            summary = f'Background command "{_xml_escape(task.description)}" {status}'
        return (
            "<task_notification>\n"
            f"<task_id>{task.task_id}</task_id>\n"
            f"<output_file>{task.output_path}</output_file>\n"
            f"<status>{status}</status>\n"
            f"<summary>{summary}</summary>\n"
            "</task_notification>"
        )

    def _stall_notification(self, task: ManagedTask, tail: str) -> str:
        return (
            "<task_notification>\n"
            f"<task_id>{task.task_id}</task_id>\n"
            f"<output_file>{task.output_path}</output_file>\n"
            f"<summary>Background command \"{_xml_escape(task.description)}\" appears to be waiting for interactive input</summary>\n"
            "</task_notification>\n"
            f"Last output:\n{tail.rstrip()}\n\n"
            "The command is likely blocked on an interactive prompt. "
            "Kill this task and re-run with piped input, e.g. `echo y | command`, "
            "or a non-interactive flag if one exists."
        )

    def _emit(self, callback: EventCallback | None, session_id: str | None, event_type: str, payload: dict[str, object]) -> None:
        if callback is None or not session_id:
            return
        try:
            callback(event_type, payload)
        except Exception:
            logger.debug("Task event callback failed: %s", event_type, exc_info=True)

    def _emit_runtime(self, callback: RuntimeEventCallback | None, event_type: str, **payload: object) -> None:
        if callback is None:
            return
        try:
            callback({"type": event_type, "ts": datetime.now(timezone.utc).isoformat(), **payload})
        except Exception:
            logger.debug("Runtime event callback failed: %s", event_type, exc_info=True)

    def _prune_completed_locked(self) -> None:
        overflow = len(self._tasks) - self.max_history
        if overflow <= 0:
            return
        completed = sorted(
            (
                task for task in self._tasks.values()
                if task.process.poll() is not None and task.ended_at is not None
            ),
            key=lambda task: task.ended_at or task.started_at,
        )
        for task in completed[:overflow]:
            self._tasks.pop(task.task_id, None)


def _tail_text(path: Path, max_chars: int) -> str:
    try:
        data = path.read_bytes()
    except Exception:
        return ""
    text = data[-max_chars * 4 :].decode("utf-8", errors="replace")
    if "\x1b" in text:
        text = ANSI_ESCAPE_RE.sub("", text)
    return text[-max_chars:]


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
