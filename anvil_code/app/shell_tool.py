"""The Bash tool: running a command, live output, moving long runs to the background."""
from __future__ import annotations
from anvil_code.tools.bash_analysis import bash_abort_requested_payload
from anvil_code.platform_shell import kill_process_tree
from anvil_code.tools.bash_analysis import bash_abort_result_message
from anvil_code.tool_execution import bash_elapsed_ms
from anvil_code.tool_execution import bash_request_from_input
from datetime import timezone
from datetime import datetime
from anvil_code.tools.bash_analysis import bash_job_record

import os
import subprocess

from anvil_code.platform_shell import shell_arguments, shell_environment
import threading
import time
from typing import Optional

from anvil_code.task_manager import should_auto_background
from anvil_code.runtime_control import CancellationToken, terminate_process_tree
from anvil_code.tool_execution import bash_timeout_message
from anvil_code.tools.bash_analysis import (
    bash_analysis_context,
    bash_completed_payload,
    bash_failed_payload,
    bash_output_text,
    bash_output_truncated_payload,
    bash_started_payload,
    check_bash_safety,
    format_bash_tool_result,
)
from anvil_code.tools.common import tool_error, tool_success
from anvil_code.app import (
    config_store,
    path_rules,
    permission_gate,
    runtime_env,
    session_store,
)


class LiveOutput:
    """Collect a running command's output and report its latest lines as it runs.

    ``communicate`` only returns output once the command has ended. Here each
    pipe is read on its own thread, so the screen can show progress during a
    long build or test run. The collected text is the same as communicate's.
    """

    def __init__(self, process: subprocess.Popen, event_sink, tool_call_id: str | None, interval: float = 0.5) -> None:
        self.process = process
        self.event_sink = event_sink
        self.tool_call_id = tool_call_id
        self.interval = interval
        self.stdout_parts: list[str] = []
        self.stderr_parts: list[str] = []
        self.recent: list[str] = []
        self.lock = threading.Lock()
        self.last_emit = 0.0
        self.dirty = False
        self.threads = [
            threading.Thread(target=self._read, args=(process.stdout, self.stdout_parts), daemon=True),
            threading.Thread(target=self._read, args=(process.stderr, self.stderr_parts), daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def _read(self, pipe, parts: list[str]) -> None:
        if pipe is None:
            return
        try:
            for line in pipe:
                with self.lock:
                    parts.append(line)
                    self.recent.append(line)
                    del self.recent[:-12]
                    self.dirty = True
        except (OSError, ValueError):
            pass

    def _emit(self) -> None:
        now = time.monotonic()
        if not self.dirty or now - self.last_emit < self.interval:
            return
        with self.lock:
            tail = "".join(self.recent)[-1_500:]
            self.dirty = False
        self.last_emit = now
        try:
            self.event_sink({"type": "tool.output", "tool_call_id": self.tool_call_id, "tail": tail})
        except Exception:
            pass

    def wait(self, timeout: float) -> bool:
        """Wait briefly; True when the command has ended."""
        self._emit()
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    def finish(self) -> tuple[str, str]:
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        for thread in self.threads:
            thread.join(timeout=2)
        with self.lock:
            return "".join(self.stdout_parts), "".join(self.stderr_parts)


class BashRun:
    """One run of the Bash tool. Its steps are methods and the values they share are attributes."""

    def __init__(self, inp: dict) -> None:
        request = _bash_request_from_input(inp)
        self.inp = inp
        self.command = str(request["command"])
        self.workdir = str(request["workdir"])
        self.timeout = float(request["timeout"])
        self.session_id = request.get("session_id")
        self.session_id_text = str(self.session_id) if self.session_id else ""
        self.tool_call_id = str(request.get("tool_call_id") or "") or None
        self.run_in_background = bool(request.get("run_in_background"))
        self.event_sink = request.get("event_sink")
        token = request.get("cancellation_token")
        self.cancellation_token = token if isinstance(token, CancellationToken) else None
        self.analysis: dict[str, object] = {}
        self.started_at = 0.0
        self.process: Optional[subprocess.Popen] = None
        self.live: LiveOutput | None = None
        self.remove_cancel_callback = None

    def cancelled(self) -> bool:
        return self.cancellation_token is not None and self.cancellation_token.cancelled

    def cancelled_error(self) -> str:
        return tool_error(f"도구 실행이 취소되었습니다: {self.cancellation_token.reason}")

    def refusal(self) -> str | None:
        """Why the command may not run: cancelled, unsafe, not permitted, or no such folder."""
        if self.cancelled():
            return self.cancelled_error()
        safety = check_bash_safety(self.command)
        if safety:
            return tool_error(safety)
        denied = permission_gate.check_permission("bash", self.command, self.session_id)
        if denied:
            return tool_error(denied)
        if not os.path.isdir(self.workdir):
            return tool_error(f"workdir이 디렉토리가 아닙니다: {self.workdir}")
        self.analysis = bash_analysis_context(self.command, self.workdir)
        for candidate in list(self.analysis["path_candidates"]):
            denied = permission_gate.check_permission("bash.path", candidate, self.session_id)
            if denied:
                return tool_error(denied)
        return None

    def log(self, event_type: str, payload: dict[str, object]) -> None:
        if self.session_id_text:
            session_store.log_event(self.session_id_text, event_type, payload)

    def log_started(self, pid: int) -> None:
        self.log("bash.started", bash_started_payload(
            self.command,
            self.workdir,
            self.timeout,
            pid,
            list(self.analysis["path_candidates"]),
            list(self.analysis["shell_warnings"]),
            dict(self.analysis["shell_analysis"]),
            list(self.analysis.get("command_wrappers") or []),
        ))

    def log_failed(self, error: str, stdout: str | None, stderr: str | None) -> None:
        process = self.process
        pid = int(process.pid) if process is not None and getattr(process, "pid", None) is not None else None
        self.log("bash.failed", bash_failed_payload(
            self.command, self.workdir, self.timeout, pid, _bash_elapsed_ms(self.started_at), error, stdout, stderr,
        ))

    def completed_result(self, process: subprocess.Popen, stdout: str | None, stderr: str | None, *, log_output_as_shown: bool) -> str:
        """Bound the output, record the run, and word the result for the model."""
        duration_ms = _bash_elapsed_ms(self.started_at)
        out, truncation = path_rules._truncate_output_with_metadata(bash_output_text(stdout, stderr), "bash")
        if truncation:
            self.log("bash.output_truncated", bash_output_truncated_payload(self.command, self.workdir, int(process.pid), truncation))
        logged_stdout, logged_stderr = (out, None) if log_output_as_shown else (stdout, stderr)
        self.log("bash.completed", bash_completed_payload(
            self.command,
            self.workdir,
            self.timeout,
            int(process.pid),
            process.returncode,
            duration_ms,
            logged_stdout,
            logged_stderr,
            bool(truncation),
        ))
        return tool_success(format_bash_tool_result(out, process.returncode))

    def run_as_managed_task(self) -> str:
        """Run under the task registry: asked to go to the background, or likely to run long."""
        status, task = runtime_env.TASK_REGISTRY.start_bash(
            command=self.command,
            description=str(self.inp.get("description") or self.command[:80]),
            workdir=self.workdir,
            timeout=self.timeout,
            session_id=self.session_id_text or None,
            tool_call_id=self.tool_call_id,
            run_in_background=self.run_in_background,
            foreground_budget=float(config_store.configured_int(["bash", "foregroundBudgetSeconds"], 20)),
            stall_seconds=float(config_store.configured_int(["bash", "stallSeconds"], 45)),
            event_callback=session_store.log_task_event,
            runtime_event_callback=self.event_sink if callable(self.event_sink) else None,
            cancellation_token=self.cancellation_token,
        )
        if self.cancelled():
            return self.cancelled_error()
        if status == "backgrounded":
            self.log_started(int(task.process.pid))
            return tool_success(
                "Command is running in the background.\n"
                f"task_id: {task.task_id}\n"
                f"pid: {task.process.pid}\n"
                f"output_file: {task.output_path}\n"
                "You will be notified when it finishes. Use TaskOutput with this task_id to see "
                "its progress, or TaskStop to stop it."
            )
        tail = runtime_env.TASK_REGISTRY.read_tail(task.task_id, 200_000)
        return self.completed_result(task.process, tail, None, log_output_as_shown=True)

    def run_in_foreground(self) -> str:
        """Run and wait, showing output as it arrives, until the command ends, times out or is cancelled."""
        process = self.process = subprocess.Popen(
            cwd=self.workdir,
            # the marker lets programs know the agent started them
            env=shell_environment({"ANVIL_CODE_AGENT_SHELL": "1"}),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            **shell_arguments(self.command),
        )
        _register_bash_job(process, self.session_id_text or None, self.command, self.workdir, self.timeout)
        if self.cancellation_token is not None:
            self.remove_cancel_callback = self.cancellation_token.add_callback(lambda: terminate_process_tree(process))
        self.log_started(int(process.pid))
        deadline = time.monotonic() + self.timeout
        live = self.live = LiveOutput(process, self.event_sink, self.tool_call_id) if callable(self.event_sink) else None
        while True:
            if self.cancelled():
                terminate_process_tree(process)
                live.finish() if live else process.communicate()
                return self.cancelled_error()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(self.command, self.timeout)
            if live is not None:
                if live.wait(min(0.2, remaining)):
                    stdout, stderr = live.finish()
                    break
                continue
            try:
                stdout, stderr = process.communicate(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if self.cancelled():
            return self.cancelled_error()
        return self.completed_result(process, stdout, stderr, log_output_as_shown=False)

    def run(self) -> str:
        refusal = self.refusal()
        if refusal:
            return refusal
        self.started_at = time.monotonic()
        try:
            if runtime_env.TASK_REGISTRY is not None and (self.run_in_background or should_auto_background(self.command)):
                return self.run_as_managed_task()
            return self.run_in_foreground()
        except subprocess.TimeoutExpired:
            if self.process is not None:
                terminate_process_tree(self.process)
                stdout, stderr = self.live.finish() if self.live else self.process.communicate()
                self.log_failed("timeout", stdout, stderr)
            return tool_error(bash_timeout_message(self.timeout))
        except Exception as e:
            self.log_failed(str(e), None, None)
            return tool_error(str(e))
        finally:
            if self.remove_cancel_callback is not None:
                self.remove_cancel_callback()
            _unregister_bash_job(self.process)


def tool_bash(inp: dict) -> str:
    """Run a shell command: in the foreground, or as a background task when asked or likely to run long."""
    return BashRun(inp).run()


_BASH_JOBS_LOCK = threading.Lock()


_BASH_JOBS: dict[int, dict[str, object]] = {}


def _register_bash_job(
    process: subprocess.Popen,
    session_id: str | None,
    command: str,
    workdir: str,
    timeout: float,
) -> None:
    with _BASH_JOBS_LOCK:
        _BASH_JOBS[int(process.pid)] = bash_job_record(
            int(process.pid),
            process,
            session_id,
            command,
            workdir,
            timeout,
            time.monotonic(),
            datetime.now(timezone.utc).isoformat(),
        )


def _unregister_bash_job(process: subprocess.Popen | None) -> None:
    if process is None:
        return
    with _BASH_JOBS_LOCK:
        _BASH_JOBS.pop(int(process.pid), None)


def _bash_request_from_input(inp: dict) -> dict[str, object]:
    default_timeout = config_store.configured_int(["bash", "defaultTimeout"], runtime_env.DEFAULT_BASH_TIMEOUT)
    return bash_request_from_input(inp, os.getcwd(), default_timeout, path_rules.expand_path)


def _bash_elapsed_ms(started_at: float) -> int:
    return bash_elapsed_ms(started_at, time.monotonic())


def abort_bash_job(pid: int, reason: str = "user") -> tuple[bool, str]:
    with _BASH_JOBS_LOCK:
        job = dict(_BASH_JOBS.get(pid) or {})
    process = job.get("process")
    if not isinstance(process, subprocess.Popen):
        return False, bash_abort_result_message("missing", pid)
    if process.poll() is not None:
        _unregister_bash_job(process)
        return False, bash_abort_result_message("exited", pid)
    try:
        try:
            kill_process_tree(process)
        except Exception:
            process.terminate()
        session_id = job.get("session_id")
        if session_id:
            payload = bash_abort_requested_payload(
                pid,
                reason,
                job.get("command_preview"),
                job.get("workdir"),
            )
            session_store.log_event(str(session_id), "bash.abort_requested", payload)
        return True, bash_abort_result_message("requested", pid)
    except Exception as e:
        return False, bash_abort_result_message("failed", pid, e)


def abort_session_bash_jobs(session_id: str) -> int:
    """Stop active foreground Bash jobs owned by one interactive session."""
    with _BASH_JOBS_LOCK:
        pids = [
            int(pid)
            for pid, job in _BASH_JOBS.items()
            if str(job.get("session_id") or "") == session_id
        ]
    stopped = 0
    for pid in pids:
        ok, _message = abort_bash_job(pid, "steering")
        if ok:
            stopped += 1
    return stopped
