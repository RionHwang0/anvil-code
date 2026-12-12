"""Child agents: the Task tool."""
from __future__ import annotations
from anvil_code.tools.common import REFUSED_INSTRUCTION, tool_error, waits_for_user
from typing import Any
from anvil_code.tools.task_execution import format_task_failed_result
from anvil_code.tools.task_execution import format_task_completed_result
from anvil_code.tools.task_execution import format_task_background_started_result
import threading
from anvil_code.session_format import task_failed_payload
from anvil_code.session_format import assistant_error_payload
from anvil_code.session_format import task_completed_payload
from anvil_code.session_format import assistant_task_completed_payload
from anvil_code.session_format import task_background_started_payload
from anvil_code.session_format import session_saved_payload
from anvil_code.session_format import task_child_session_started_extra
from anvil_code.session_format import session_started_payload
from anvil_code.session_format import task_started_payload
import os
from anvil_code.session_index import task_job_metadata as package_task_job_metadata
from datetime import timezone
from datetime import datetime
from uuid import uuid4
from anvil_code.frontmatter import agent_tool_names
from anvil_code.tools.permissions import format_permission_overlay_handoff
from anvil_code.frontmatter import agent_max_rounds
from anvil_code.frontmatter import agent_request_options
from anvil_code.cli_ui import format_cli_missing_named_item

from anvil_code.app import (
    provider_calls,
    session_store,
    permission_gate,
    extension_store,
    chat_loop,
    prompt_build,
    tool_table,
    config_store,
    runtime_env,
)


# how much of a background sub-task's answer goes into the notice to its parent
NOTICE_RESULT_CHARS = 6000

def _child_session_id(parent_id: str | None, name: str) -> str:
    return f"{parent_id or 'session'}-task-{name}-{uuid4().hex[:8]}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_job_metadata(child_id: str, parent_id: str | None, agent_name: str, task_text: str, started_at: str) -> dict[str, object]:
    return package_task_job_metadata(
        child_id, parent_id, agent_name, task_text, started_at, os.getpid(), runtime_env.PROCESS_STARTED_AT
    )


def prepare_task_invocation(inp: dict) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize Task input and build child-session execution context."""
    agent_name = str(inp.get("agent", "")).strip()
    task = str(inp.get("task", "")).strip()
    background = bool(inp.get("background", False))
    session_id = inp.get("__session_id")
    child_session_override = str(inp.get("__child_session_id") or "").strip()
    model_override = str(inp.get("__model") or "").strip()
    request_options_override = inp.get("__request_options")
    max_rounds_override = inp.get("__max_rounds")

    if not agent_name:
        return None, tool_error("agent 이름이 필요합니다.")
    if not task:
        return None, tool_error("task 내용이 필요합니다.")

    agents = extension_store.load_anvil_codes()
    agent = agents.get(agent_name)
    if not agent:
        return None, tool_error(format_cli_missing_named_item("에이전트를", agent_name, agents))

    model = model_override or extension_store._agent_model(agent)
    max_tokens = config_store.configured_int(["task", "maxTokens"], 2_000)
    request_options = agent_request_options(agent)
    if isinstance(request_options_override, dict):
        request_options.update(request_options_override)
    max_rounds = agent_max_rounds(agent)
    if isinstance(max_rounds_override, int) and max_rounds_override > 0:
        max_rounds = max_rounds_override

    child_tools, tool_warnings = tool_table._openai_tools_for_agent(agent)
    enabled_tool_names = [
        tool["function"]["name"]
        for tool in child_tools
        if isinstance(tool.get("function"), dict)
    ]
    permission_overlay, derived_permission_kinds = extension_store._derive_task_permission_overlay(agent, enabled_tool_names)
    permission_handoff = permission_gate.permission_overlay_summary(permission_overlay, derived_permission_kinds)
    permission_handoff_text = format_permission_overlay_handoff(permission_handoff)
    child_id = child_session_override or _child_session_id(session_id, str(agent.name))
    task_job_id = child_id if background else None
    task_job_started_at = _now_iso() if background else None
    metadata: dict[str, object] = {}
    if background:
        metadata = _task_job_metadata(
            child_id,
            session_id,
            str(agent.name),
            task,
            str(task_job_started_at),
        )
    child_system_prompt = prompt_build._build_agent_system_prompt(agent, model)
    child_messages = [
        {"role": "system", "content": child_system_prompt},
        {"role": "user", "content": task},
    ]

    return {
        "agent_name": agent_name,
        "task": task,
        "background": background,
        "session_id": session_id,
        "agent": agent,
        "model": model,
        "max_tokens": max_tokens,
        "request_options": request_options,
        "max_rounds": max_rounds,
        "child_tools": child_tools,
        "tool_warnings": tool_warnings,
        "enabled_tool_names": enabled_tool_names,
        "permission_overlay": permission_overlay,
        "derived_permission_kinds": derived_permission_kinds,
        "permission_handoff": permission_handoff,
        "permission_handoff_text": permission_handoff_text,
        "child_id": child_id,
        "task_job_id": task_job_id,
        "task_job_started_at": task_job_started_at,
        "task_job_metadata": metadata,
        "child_system_prompt": child_system_prompt,
        "child_messages": child_messages,
    }, None


class ChildTask:
    """One run of the Task tool: a child agent with its own session, in the foreground or background.

    Its steps are methods and the values they share are attributes.
    """

    def __init__(
        self,
        inp: dict,
    ) -> None:
        self.inp = inp

    def run(self) -> str:
        prepared, error = prepare_task_invocation(self.inp)
        if error:
            return error
        assert prepared is not None
        task = prepared["task"]
        self.background = prepared["background"]
        self.session_id = prepared["session_id"]
        self.agent = prepared["agent"]
        self.model = prepared["model"]
        self.max_tokens = prepared["max_tokens"]
        self.request_options = prepared["request_options"]
        self.max_rounds = prepared["max_rounds"]
        self.child_tools = prepared["child_tools"]
        tool_warnings = prepared["tool_warnings"]
        enabled_tool_names = prepared["enabled_tool_names"]
        self.permission_overlay = prepared["permission_overlay"]
        derived_permission_kinds = prepared["derived_permission_kinds"]
        self.permission_handoff = prepared["permission_handoff"]
        permission_handoff_text = prepared["permission_handoff_text"]
        self.child_id = prepared["child_id"]
        self.task_job_id = prepared["task_job_id"]
        self.task_job_metadata = prepared["task_job_metadata"]
        self.child_system_prompt = prepared["child_system_prompt"]
        self.child_messages = prepared["child_messages"]

        if self.session_id:
            session_store.log_event(self.session_id, "task.started", task_started_payload(
                self.child_id,
                self.agent.name,
                self.model,
                self.agent.config.get("mode"),
                self.agent.config.get("steps"),
                self.permission_overlay,
                self.permission_handoff,
                derived_permission_kinds,
                self.task_job_id,
                agent_tool_names(self.agent),
                enabled_tool_names,
                tool_warnings,
                task,
                self.background,
            ))
            session_store.update_session_metadata(self.session_id, role="parent")
        session_store.update_session_metadata(
            self.child_id,
            role="child",
            parent_session_id=self.session_id,
            agent=self.agent.name,
            model=self.model,
            tools=enabled_tool_names,
            permission_handoff=self.permission_handoff,
            load_command=f"/resume {self.child_id}",
            busy=self.background,
            busy_status="background" if self.background else None,
            **self.task_job_metadata,
        )
        session_store.log_event(self.child_id, "session.started", session_started_payload(
            self.model,
            os.getcwd(),
            extra=task_child_session_started_extra(
                self.session_id,
                self.agent.name,
                self.permission_overlay,
                self.permission_handoff,
                derived_permission_kinds,
                self.task_job_id,
                agent_tool_names(self.agent),
                enabled_tool_names,
                tool_warnings,
                self.background,
            ),
        ))
        if self.background:
            session_store.save_session(self.child_id, self.child_messages)
            session_store.log_event(self.child_id, "session.saved", session_saved_payload(len(self.child_messages), initial=True))


        if self.background:
            thread = threading.Thread(
                target=self.run_child_task,
                name=f"{runtime_env.APP_DIR_NAME}-task-{self.child_id}",
                daemon=True,
            )
            thread.start()
            return format_task_background_started_result(
                self.agent.name,
                self.child_id,
                self.task_job_id,
                permission_handoff_text,
            )

        ok, content, error = self.run_child_task()
        if ok:
            return format_task_completed_result(
                self.agent.name,
                self.child_id,
                permission_handoff_text,
                content,
            )
        return format_task_failed_result(error)

    def run_child_task(self) -> tuple[bool, str, str]:
        try:
            if self.background:
                session_store.set_session_busy(
                    self.child_id,
                    "background",
                    parent_session_id=self.session_id,
                    agent=self.agent.name,
                    **self.task_job_metadata,
                )
                if self.session_id:
                    session_store.log_event(self.session_id, "task.background_started", task_background_started_payload(
                        self.child_id,
                        self.task_job_id,
                        self.agent.name,
                        self.permission_handoff,
                    ))
                    session_store.update_session_metadata(self.session_id, role="parent")
                    session_store.update_session_metadata(
                        self.child_id,
                        role="child",
                        busy=True,
                        busy_status="background",
                        **self.task_job_metadata,
                    )
            content = ""
            prompt_tokens = 0
            completion_tokens = 0
            if self.child_tools:
                tool_request_options = dict(self.request_options)
                tool_request_options.setdefault("max_tokens", self.max_tokens)
                chat_loop._chat(
                    self.child_messages,
                    self.child_system_prompt,
                    self.model,
                    self.child_id,
                    request_options=tool_request_options,
                    max_rounds=self.max_rounds,
                    permission_overlay=self.permission_overlay,
                    openai_tools=self.child_tools,
                    quiet=True,
                )
                for message in reversed(self.child_messages):
                    if message.get("role") == "assistant" and message.get("content"):
                        content = str(message.get("content") or "")
                        break
                last = self.child_messages[-1] if self.child_messages else {}
                if last.get("role") == "tool" and waits_for_user(last.get("content")):
                    # The person said no inside the sub-task: the calling turn must stop as well.
                    content = f"하위 작업 중 사용자가 요청을 거부해 작업을 멈췄습니다.\n{REFUSED_INSTRUCTION}"
            else:
                response = provider_calls.chat_completion_create(
                    session_id=self.child_id,
                    model=self.model,
                    messages=self.child_messages,
                    max_tokens=self.max_tokens,
                    stream=False,
                    **self.request_options,
                )
                content = response.choices[0].message.content or ""
                self.child_messages.append({"role": "assistant", "content": content})
                usage = getattr(response, "usage", None)
                prompt_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
                completion_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
            session_store.save_session(self.child_id, self.child_messages)
            session_store.log_event(self.child_id, "assistant.completed", assistant_task_completed_payload(
                content,
                prompt_tokens,
                completion_tokens,
                bool(self.child_tools),
                self.background,
            ))
            session_store.log_event(self.child_id, "session.saved", session_saved_payload(len(self.child_messages)))
            if self.background:
                session_store.clear_session_busy(
                    self.child_id,
                    "idle",
                    message_count=len(self.child_messages),
                    task_job_status="completed",
                    task_job_finished_at=datetime.now(timezone.utc).isoformat(),
                )
            if self.session_id:
                session_store.log_event(self.session_id, "task.completed", task_completed_payload(
                    self.child_id,
                    self.task_job_id,
                    self.agent.name,
                    content,
                    bool(self.child_tools),
                    self.permission_handoff,
                    self.background,
                ))
            self.notify_parent("completed", content)
            return True, content, ""
        except Exception as e:
            error = str(e)
            session_store.log_event(self.child_id, "assistant.error", assistant_error_payload(error, self.background))
            if self.background:
                session_store.clear_session_busy(
                    self.child_id,
                    "error",
                    error=error,
                    task_job_status="failed",
                    task_job_finished_at=datetime.now(timezone.utc).isoformat(),
                )
            if self.session_id:
                session_store.log_event(self.session_id, "task.failed", task_failed_payload(
                    self.child_id,
                    self.task_job_id,
                    self.agent.name,
                    error,
                    self.permission_handoff,
                    self.background,
                ))
            self.notify_parent("failed", error)
            return False, "", error

    def notify_parent(self, status: str, text: str) -> None:
        """A background sub-task ended: leave a notice for the session that started it."""
        if not self.background:
            return
        shown = text.strip() or "(응답 없음)"
        if len(shown) > NOTICE_RESULT_CHARS:
            shown = shown[:NOTICE_RESULT_CHARS] + "\n… (잘림: 전체는 하위 세션 기록에 있습니다)"
        runtime_env.TASK_NOTIFICATION_QUEUE.enqueue(
            "<task_notification>\n"
            f"<task_id>{self.task_job_id}</task_id>\n"
            f"<child_session>{self.child_id}</child_session>\n"
            f"<status>{status}</status>\n"
            f"<summary>Background sub-task \"{self.agent.name}\" {status}</summary>\n"
            "</task_notification>\n"
            f"{'Result' if status == 'completed' else 'Error'}:\n{shown}",
            self.session_id,
        )


def tool_task(inp: dict) -> str:
    return ChildTask(inp).run()


tool_table.TASK_TOOL_RUNNER[:] = [tool_task]
