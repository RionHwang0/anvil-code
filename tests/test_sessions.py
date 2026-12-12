

import tempfile
import threading
import time
import unittest
from anvil_code import app
from anvil_code.session_format import (
    assistant_auto_continue_payload,
    assistant_completed_payload,
    assistant_error_payload,
    assistant_task_completed_payload,
    assistant_tool_calls_payload,
    session_saved_payload,
    session_started_payload,
    task_background_started_payload,
    task_child_session_started_extra,
    task_completed_payload,
    task_failed_payload,
    task_started_payload,
    turn_completed_payload,
    turn_started_payload,
)
from anvil_code.session_index import (
    list_session_ids,
    load_session_messages,
    save_session_messages,
    session_busy_payload,
    session_idle_payload,
    session_index_path,
    task_job_identity_fields,
    task_job_metadata,
)
from anvil_code.session_log import (
    append_jsonl_record,
    event_record,
    session_jsonl_path,
    write_event_record_if_enabled,
    write_jsonl_record_if_enabled,
)
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class SessionsTests(unittest.TestCase):
    def test_command_metadata_includes_hints_subtask_and_source(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            command_dir = root / ".anvil-code" / "command"
            command_dir.mkdir(parents=True)
            (command_dir / "analyze.md").write_text(
                """---
description: Analyze a target
agent: plan
model: qwen-3.6-35b
subtask: true
background: true
hints: target, "$1"
source: workspace-command
---

Analyze $1 with $ARGUMENTS.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                command = commands["analyze"]
                prompt_section = app.prompt_build._format_command_prompt_section(commands)

            self.assertEqual(command.config["source"], "workspace-command")
            self.assertTrue(command.config["subtask"])
            self.assertTrue(command.config["background"])
            self.assertEqual(command.config["hints"], ["target", "$1", "$ARGUMENTS"])
            self.assertIn("source=workspace-command", prompt_section)
            self.assertIn("subtask=true", prompt_section)
            self.assertIn("background=true", prompt_section)


    def test_session_log_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            event_path = session_jsonl_path(runtime / "events", "jsonl-session")
            append_jsonl_record(event_path, event_record("jsonl-session", "tool.started", {"name": "Read"}))
            with event_path.open("a", encoding="utf-8") as f:
                f.write("{not-json}\n")
            append_jsonl_record(event_path, event_record("jsonl-session", "tool.completed", {"name": "Read"}))


            disabled_path = runtime / "events" / "disabled.jsonl"
            self.assertFalse(write_jsonl_record_if_enabled(
                disabled_path,
                event_record("jsonl-session", "disabled", {}),
                enabled=False,
            ))
            self.assertFalse(disabled_path.exists())

            enabled_path = runtime / "events" / "enabled.jsonl"
            self.assertTrue(write_jsonl_record_if_enabled(
                enabled_path,
                event_record("jsonl-session", "enabled", {}),
            ))

            self.assertTrue(write_event_record_if_enabled(
                runtime / "events",
                "jsonl-session",
                "tool.failed",
                {"name": "Read"},
            ))


    def test_session_format_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            events_dir = runtime / "events"
            with patch.object(app.runtime_env, "EVENT_DIR", events_dir), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.session_store.log_event("format-session", "provider.retry", {
                    "category": "rate_limit",
                    "action": "wait_and_retry",
                    "status": 429,
                    "retryable": True,
                })
                app.session_store.log_event("format-session", "tool.started", {
                    "turn_id": "turn-one",
                    "tool_call_id": "call-one",
                    "name": "Read",
                    "preview": "sample.txt",
                })
                app.session_store.log_event("format-session", "tool.completed", {
                    "turn_id": "turn-one",
                    "tool_call_id": "call-one",
                    "name": "Read",
                    "preview": "sample.txt",
                    "duration_ms": 12,
                    "result_chars": 42,
                    "result_lines": 2,
                })
                app.session_store.log_event("format-session", "tool.started", {
                    "turn_id": "turn-two",
                    "tool_call_id": "call-two",
                    "name": "Bash",
                    "preview": "pytest",
                })
                app.session_store.log_event("format-session", "tool.failed", {
                    "turn_id": "turn-three",
                    "tool_call_id": "call-three",
                    "name": "Edit",
                    "preview": "app.py",
                    "duration_ms": 5,
                    "result_chars": 10,
                    "result_lines": 1,
                    "error": "permission denied",
                })

                tool_calls = [{"name": "Read"}, {"name": "Bash"}]
                self.assertEqual(
                    assistant_completed_payload("stop", "hello", 123),
                    {"finish_reason": "stop", "content_chars": 5, "prompt_tokens": 123},
                )
                self.assertEqual(
                    assistant_auto_continue_payload("length", "hello", 123, 1, 2),
                    {
                        "finish_reason": "length",
                        "content_chars": 5,
                        "prompt_tokens": 123,
                        "auto_continue_index": 1,
                        "max_auto_continues": 2,
                    },
                )
                self.assertEqual(
                    assistant_tool_calls_payload(tool_calls, 123),
                    {"count": 2, "tools": ["Read", "Bash"], "prompt_tokens": 123},
                )
                self.assertEqual(
                    assistant_task_completed_payload("child output", 12, 34, True, False),
                    {
                        "content_chars": 12,
                        "prompt_tokens": 12,
                        "completion_tokens": 34,
                        "tools_enabled": True,
                        "background": False,
                    },
                )
                self.assertEqual(
                    assistant_error_payload("boom", True),
                    {"error": "boom", "background": True},
                )
                self.assertEqual(
                    assistant_error_payload("boom"),
                    {"error": "boom"},
                )
                self.assertEqual(
                    session_saved_payload(3, prompt_tokens=123, reason="manual", initial=True),
                    {
                        "message_count": 3,
                        "prompt_tokens": 123,
                        "reason": "manual",
                        "initial": True,
                    },
                )
                permission_handoff = {"kinds": ["read"], "rule_counts": {"read": 1}}
                self.assertEqual(
                    task_started_payload(
                        "child-session",
                        "reader",
                        "qwen-3.6-35b",
                        "subagent",
                        2,
                        {"read": {"*": "allow"}},
                        permission_handoff,
                        ["read"],
                        "child-session",
                        ["Read"],
                        ["Read"],
                        ["warn"],
                        "inspect file",
                        True,
                    ),
                    {
                        "child_session_id": "child-session",
                        "agent": "reader",
                        "model": "qwen-3.6-35b",
                        "mode": "subagent",
                        "steps": 2,
                        "permission_overlay": True,
                        "permission_handoff": permission_handoff,
                        "derived_permission_kinds": ["read"],
                        "task_job_id": "child-session",
                        "tools": ["Read"],
                        "enabled_tools": ["Read"],
                        "tool_warnings": ["warn"],
                        "task_chars": 12,
                        "background": True,
                    },
                )
                self.assertEqual(
                    task_background_started_payload("child-session", "job-1", "reader", permission_handoff),
                    {
                        "child_session_id": "child-session",
                        "task_job_id": "job-1",
                        "agent": "reader",
                        "permission_handoff": permission_handoff,
                    },
                )
                self.assertEqual(
                    task_child_session_started_extra(
                        "parent-session",
                        "reader",
                        {"read": {"*": "allow"}},
                        permission_handoff,
                        ["read"],
                        "job-1",
                        ["Read", "Bash"],
                        ["Read"],
                        ["warn"],
                        True,
                    ),
                    {
                        "parent_session_id": "parent-session",
                        "agent": "reader",
                        "permission_overlay": True,
                        "permission_handoff": permission_handoff,
                        "derived_permission_kinds": ["read"],
                        "task_job_id": "job-1",
                        "tools": ["Read", "Bash"],
                        "enabled_tools": ["Read"],
                        "tool_warnings": ["warn"],
                        "background": True,
                    },
                )
                self.assertEqual(
                    task_completed_payload(
                        "child-session",
                        "job-1",
                        "reader",
                        "done",
                        True,
                        permission_handoff,
                        False,
                    ),
                    {
                        "child_session_id": "child-session",
                        "task_job_id": "job-1",
                        "agent": "reader",
                        "result_chars": 4,
                        "tools_enabled": True,
                        "permission_handoff": permission_handoff,
                        "background": False,
                    },
                )
                self.assertEqual(
                    task_failed_payload("child-session", "job-1", "reader", "boom", permission_handoff, True),
                    {
                        "child_session_id": "child-session",
                        "task_job_id": "job-1",
                        "agent": "reader",
                        "error": "boom",
                        "permission_handoff": permission_handoff,
                        "background": True,
                    },
                )
                self.assertEqual(
                    turn_started_payload("turn-1", tool_calls, {"read": {"*": "deny"}}),
                    {
                        "turn_id": "turn-1",
                        "count": 2,
                        "tools": ["Read", "Bash"],
                        "permission_overlay": True,
                    },
                )
                self.assertEqual(
                    turn_completed_payload("turn-1", tool_calls, ["a.txt", "b.txt"]),
                    {
                        "turn_id": "turn-1",
                        "tools": ["Read", "Bash"],
                        "changed_files": ["a.txt", "b.txt"],
                        "changed_file_count": 2,
                    },
                )
                self.assertEqual(
                    session_started_payload(
                        "qwen-3.6-35b",
                        "/tmp/project",
                        ".anvil-code",
                        extra={"agent": "review"},
                    ),
                    {
                        "model": "qwen-3.6-35b",
                        "cwd": "/tmp/project",
                        "agent": "review",
                        "extension_dir": ".anvil-code",
                    },
                )

    def test_session_index_helpers(self):

        self.assertEqual(
            session_busy_payload("assistant", "2026-06-26T00:00:01+00:00", {"message_count": 4}),
            {
                "busy": True,
                "busy_status": "assistant",
                "busy_since": "2026-06-26T00:00:01+00:00",
                "message_count": 4,
            },
        )
        self.assertEqual(
            session_idle_payload("idle", "2026-06-26T00:00:02+00:00", {"prompt_tokens": 12}),
            {
                "busy": False,
                "busy_status": "idle",
                "busy_cleared_at": "2026-06-26T00:00:02+00:00",
                "prompt_tokens": 12,
            },
        )
        self.assertEqual(
            task_job_identity_fields(123, "process-start"),
            {
                "task_job_process_id": 123,
                "task_job_process_started_at": "process-start",
            },
        )
        self.assertEqual(
            task_job_metadata(
                "child-session",
                "parent-session",
                "reader",
                "inspect file",
                "2026-06-26T00:00:03+00:00",
                123,
                "process-start",
            ),
            {
                "task_job_id": "child-session",
                "task_job_status": "running",
                "task_job_started_at": "2026-06-26T00:00:03+00:00",
                "task_job_parent_session_id": "parent-session",
                "task_job_agent": "reader",
                "task_job_task_chars": 12,
                "task_job_process_id": 123,
                "task_job_process_started_at": "process-start",
            },
        )
        with tempfile.TemporaryDirectory() as runtime_dir:
            Path(runtime_dir)


    def test_session_persistence_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            session_dir = runtime / "sessions"
            messages = [{"role": "user", "content": "hello"}]

            self.assertEqual(session_index_path(session_dir), session_dir / "session-index.json")
            save_session_messages(session_dir, "pkg-session", messages)
            self.assertEqual(load_session_messages(session_dir, "pkg-session"), messages)
            self.assertEqual(list_session_ids(session_dir), ["pkg-session"])

            with patch.object(app.runtime_env, "SESSION_DIR", session_dir):
                app.session_store.save_session("assistant-session", messages)
                self.assertEqual(app.session_store.load_session("assistant-session"), messages)
                index = app.session_store._load_session_index()
                self.assertEqual(index["assistant-session"]["message_count"], 1)
                index["assistant-session"]["role"] = "parent"

            self.assertEqual(list_session_ids(session_dir), ["assistant-session", "pkg-session"])


    def test_session_busy_state_is_indexed_and_formatted(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.session_store.update_session_metadata("busy-session", role="root", model="qwen-3.6-35b")
                app.session_store.set_session_busy("busy-session", "assistant", message_count=4)
                app.session_store.clear_session_busy("busy-session", "idle", prompt_tokens=12)
                index = app.session_store._load_session_index()

            self.assertFalse(index["busy-session"]["busy"])
            self.assertEqual(index["busy-session"]["busy_status"], "idle")

    def test_task_uses_agent_declared_child_tools(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agent"
            agent_dir.mkdir(parents=True)
            (agent_dir / "reader.md").write_text(
                """---
name: reader
description: Reader child
tools: Read, Task, MissingTool
steps: 2
permissions: {"read": {"*": "allow"}}
---

Read when useful.
""",
                encoding="utf-8",
            )
            calls = []

            def fake_chat(messages, system_prompt, model=app.runtime_env.MODEL, session_id=None, **kwargs):
                calls.append(kwargs)
                messages.append({"role": "assistant", "content": "child done"})
                return 0

            with pushd(root), \
                 patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.chat_loop, "_chat", side_effect=fake_chat):
                result = app.subagent.tool_task({
                    "agent": "reader",
                    "task": "inspect file",
                    "__session_id": "parent-session",
                })

            self.assertIn("child done", result)
            self.assertIn("Permission handoff: read(1 rule)", result)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["permission_overlay"], {"read": {"*": "allow"}})
            openai_tools = calls[0]["openai_tools"]
            self.assertEqual([tool["function"]["name"] for tool in openai_tools], ["Read"])
            self.assertTrue(calls[0]["quiet"])
            self.assertEqual(calls[0]["max_rounds"], 2)


    def test_task_can_run_child_session_in_background(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agent"
            agent_dir.mkdir(parents=True)
            (agent_dir / "reader.md").write_text(
                """---
name: reader
description: Reader child
tools: Read
---

Read when useful.
""",
                encoding="utf-8",
            )
            started = threading.Event()
            release = threading.Event()

            def fake_chat(messages, system_prompt, model=app.runtime_env.MODEL, session_id=None, **kwargs):
                started.set()
                release.wait(timeout=5)
                messages.append({"role": "assistant", "content": "background done"})
                return 0

            with pushd(root), \
                 patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.chat_loop, "_chat", side_effect=fake_chat):
                result = app.subagent.tool_task({
                    "agent": "reader",
                    "task": "inspect file",
                    "background": True,
                    "__session_id": "parent-session",
                })
                self.assertIn("[Task started]", result)
                self.assertIn("Background: true", result)
                self.assertIn("Permission handoff: none", result)
                self.assertIn("Job:", result)
                self.assertTrue(started.wait(timeout=2))
                child_id = next(
                    line.split(":", 1)[1].strip()
                    for line in result.splitlines()
                    if line.startswith("Child session:")
                )
                initial_child_messages = app.session_store.load_session(child_id)
                index = app.session_store._load_session_index()
                self.assertEqual(index[child_id]["task_job_id"], child_id)
                self.assertEqual(index[child_id]["task_job_status"], "running")
                self.assertEqual(index[child_id]["task_job_agent"], "reader")
                self.assertEqual(index[child_id]["task_job_parent_session_id"], "parent-session")
                self.assertEqual(index[child_id]["task_job_task_chars"], len("inspect file"))
                index[child_id]["task_job_process_started_at"] = "previous-process"
                release.set()
                for _ in range(50):
                    index = app.session_store._load_session_index()
                    if index.get(child_id, {}).get("busy_status") == "idle":
                        break
                    time.sleep(0.02)

            self.assertEqual([message["role"] for message in initial_child_messages], ["system", "user"])
            self.assertEqual(initial_child_messages[1]["content"], "inspect file")


