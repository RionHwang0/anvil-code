"""Print mode (`anvil -p`): answer one prompt without the screen and print the result."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

from anvil_code.repl_modes import (
    accepts_workspace_edit,
    permission_mode as repl_permission_mode,
)
from anvil_code.runtime_logging import logger
from anvil_code.tools.permissions import merge_permission_overlay
from anvil_code.app import (
    runtime_env,
    session_store,
    permission_gate,
    tool_impls,
    chat_loop,
)

# Steps a script following the run is told about, besides tool calls and text.
_STREAMED_STEPS = {"assistant.completed", "turn.limit_reached", "compaction.completed", "provider.stream.retry"}
_TOOL_STEPS = {"tool.started", "tool.completed", "tool.failed"}
_COUNTED_STEPS = {
    "provider.request.started": "model_requests",
    "tool.started": "tool_calls",
    "tool.failed": "tool_errors",
    "compaction.completed": "compactions",
}


class PrintRun:
    """One unattended run. Its steps are methods and the values they share are attributes.

    Nobody is there to approve anything, so actions that would ask are
    declined: file changes inside the workspace need --permission-mode
    acceptEdits, and everything else that asks needs --auto-approve.
    """

    def __init__(
        self,
        messages: list,
        system_prompt: str,
        model: str,
        session_id: str,
        *,
        permission_mode: str = "default",
        auto_approve: bool = False,
        output_format: str = "text",
        max_turns: int | None = None,
    ) -> None:
        self.messages = messages
        self.system_prompt = system_prompt
        self.model = model
        self.session_id = session_id
        self.permission_mode = permission_mode
        self.auto_approve = auto_approve
        self.output_format = output_format
        self.max_turns = max_turns
        self.stream_lock = threading.Lock()
        self.pending_text: list[str] = []
        self.limit_hit: list[object] = []
        self.stats = {
            "model_requests": 0, "tool_calls": 0, "tool_errors": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "compactions": 0,
        }

    def answer_request(self, kind: str, subject: str, pattern: str, preview: str | None = None) -> tuple[bool, str]:
        """Stand in for the person who is not there."""
        if kind == tool_impls.UI_REQUEST_QUESTION:
            return False, "dismissed"
        if kind == tool_impls.UI_REQUEST_PLAN:
            return False, "unattended"
        if pattern == permission_gate.PERSON_ONLY_PATTERN:
            return False, "unattended"  # nobody is here to sign off
        if self.auto_approve or self.permission_mode == "autoApprove":
            return True, "once"
        if self.permission_mode == "acceptEdits" and accepts_workspace_edit(kind, subject, pattern, Path.cwd()):
            return True, "once"
        return False, "unattended"

    def write_event(self, payload: dict) -> None:
        with self.stream_lock:
            print(json.dumps(payload, ensure_ascii=False), flush=True)

    def flush_text(self) -> None:
        if self.pending_text:
            self.write_event({"type": "assistant", "text": "".join(self.pending_text)})
            self.pending_text.clear()

    def on_event(self, event: dict) -> None:
        """Counts used to compare runs: steps taken, tools used, tokens spent."""
        kind = str(event.get("type") or "")
        if kind in _COUNTED_STEPS:
            self.stats[_COUNTED_STEPS[kind]] += 1
        elif kind == "turn.limit_reached":
            self.limit_hit.append(event.get("max_rounds"))
        elif kind == "assistant.completed":
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                self.stats[key] = int(event.get(key) or 0)
        if self.output_format == "stream-json":
            self.stream_event(kind, event)

    def stream_event(self, kind: str, event: dict) -> None:
        """One JSON line per step, for scripts that follow the run as it happens."""
        if kind == "assistant.delta":
            self.pending_text.append(str(event.get("delta") or ""))
            return
        if kind in _TOOL_STEPS:
            self.flush_text()
            entry = {
                "type": kind.replace(".", "_"),
                "tool": event.get("name"),
                "input": event.get("preview"),
                "tool_call_id": event.get("tool_call_id"),
            }
            if kind != "tool.started":
                entry["output"] = str(event.get("result") or "")[:4_000]
                entry["duration_ms"] = event.get("duration_ms")
            self.write_event(entry)
        elif kind in _STREAMED_STEPS:
            self.flush_text()
            if kind != "assistant.completed":
                self.write_event({"type": kind.replace(".", "_"), **{k: v for k, v in event.items() if k not in {"type", "ts"}}})

    def ask_model(self) -> str:
        """Run the turn. Returns the error text, empty when it ended normally."""
        mode_token = repl_permission_mode.set(self.permission_mode)
        try:
            with permission_gate.permission_requester_context(self.answer_request):
                chat_loop._chat(
                    self.messages,
                    self.system_prompt,
                    self.model,
                    self.session_id,
                    quiet=True,
                    max_rounds=self.max_turns,
                    event_sink=self.on_event,
                    permission_overlay=merge_permission_overlay(
                        {"write": {"*": "ask"}, "edit": {"*": "ask"}, "bash": {"*": "ask"}},
                        permission_gate.get_session_permission_overlay(self.session_id),
                    ),
                )
        except KeyboardInterrupt:
            return "interrupted"
        except Exception as exc:
            return runtime_env.format_repl_error(exc)
        finally:
            repl_permission_mode.reset(mode_token)
        return ""

    def report(self, answer: str, error_text: str, duration_seconds: float) -> int:
        """Print the outcome in the requested format. Returns the exit code."""
        if self.limit_hit and not error_text:
            # Same contract as Claude Code's print mode: running out of turns is an error result, not a success.
            subtype = "error_max_turns"
            error_text = f"Reached max turns ({self.limit_hit[-1]})"
        else:
            subtype = "error_during_execution" if error_text else "success"
        result_payload = {
            "result": answer,
            "subtype": subtype,
            "session_id": self.session_id,
            "is_error": bool(error_text),
            **({"error": error_text} if error_text else {}),
            "stats": {**self.stats, "duration_seconds": duration_seconds},
        }
        if self.output_format == "stream-json":
            self.flush_text()
            self.write_event({"type": "result", **result_payload})
        elif self.output_format == "json":
            print(json.dumps(result_payload, ensure_ascii=False))
        else:
            if answer:
                print(answer)
            if error_text:
                print(error_text, file=sys.stderr)
        return 1 if error_text else 0

    def run(self, prompt: str) -> int:
        run_started = time.monotonic()
        if self.output_format == "stream-json":
            self.write_event({
                "type": "system", "session_id": self.session_id, "model": self.model,
                "cwd": os.getcwd(), "permission_mode": self.permission_mode,
            })
        self.messages.append({"role": "user", "content": prompt})
        start = len(self.messages)
        error_text = self.ask_model()
        try:
            session_store.save_session(self.session_id, self.messages)
        except Exception:
            logger.debug("Failed to save the session after a print run", exc_info=True)
        answer = next(
            (str(m.get("content") or "") for m in reversed(self.messages[start:]) if m.get("role") == "assistant"),
            "",
        )
        return self.report(answer, error_text, round(time.monotonic() - run_started, 1))


def run_print_mode(
    prompt: str,
    messages: list,
    system_prompt: str,
    model: str,
    session_id: str,
    *,
    permission_mode: str = "default",
    auto_approve: bool = False,
    json_output: bool = False,
    output_format: str | None = None,
    max_turns: int | None = None,
) -> int:
    """Answer one prompt without the terminal UI and print the result."""
    if prompt == "-":
        prompt = sys.stdin.read()
    prompt = prompt.strip()
    if not prompt:
        print("--print needs a prompt (as an argument or on standard input)", file=sys.stderr)
        return 2
    return PrintRun(
        messages,
        system_prompt,
        model,
        session_id,
        permission_mode=permission_mode,
        auto_approve=auto_approve,
        output_format=output_format or ("json" if json_output else "text"),
        max_turns=max_turns,
    ).run(prompt)
