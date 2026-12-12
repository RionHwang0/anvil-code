"""Result texts of the Task tool."""
from __future__ import annotations


from anvil_code.tools.common import tool_error, tool_success


def format_task_background_started_result(
    agent_name: str,
    child_session_id: str,
    task_job_id: str | None,
    permission_handoff_text: str,
) -> str:
    return tool_success(
        f"[Task started]\n"
        f"Agent: {agent_name}\n"
        f"Child session: {child_session_id}\n"
        f"Job: {task_job_id or ''}\n"
        f"Permission handoff: {permission_handoff_text}\n"
        f"Background: true\n"
        f"You will be notified with the result when it finishes; no need to wait or poll.\n\n"
        f"List related sessions: /sessions"
    )


def format_task_completed_result(
    agent_name: str,
    child_session_id: str,
    permission_handoff_text: str,
    content: str,
) -> str:
    return tool_success(
        f"[Task completed]\n"
        f"Agent: {agent_name}\n"
        f"Child session: {child_session_id}\n\n"
        f"Permission handoff: {permission_handoff_text}\n"
        f"List related sessions: /sessions\n\n"
        f"{content.strip() or '(응답 없음)'}"
    )


def format_task_failed_result(error: str) -> str:
    return tool_error(f"Task 실행 실패: {error}")
