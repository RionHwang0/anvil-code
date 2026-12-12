"""Session event and part display helpers for Anvil Code."""
from __future__ import annotations


def assistant_completed_payload(finish_reason: str | None, text: str | None, prompt_tokens: int) -> dict[str, object]:
    return {
        "finish_reason": finish_reason,
        "content_chars": len(text or ""),
        "prompt_tokens": prompt_tokens,
    }


def assistant_auto_continue_payload(
    finish_reason: str | None,
    text: str | None,
    prompt_tokens: int,
    auto_continue_index: int,
    max_auto_continues: int,
) -> dict[str, object]:
    payload = assistant_completed_payload(finish_reason, text, prompt_tokens)
    payload.update({
        "auto_continue_index": auto_continue_index,
        "max_auto_continues": max_auto_continues,
    })
    return payload


def assistant_tool_calls_payload(tool_calls: list[dict], prompt_tokens: int) -> dict[str, object]:
    return {
        "count": len(tool_calls),
        "tools": [tool_call.get("name") for tool_call in tool_calls],
        "prompt_tokens": prompt_tokens,
    }


def assistant_task_completed_payload(
    content: str,
    prompt_tokens: int,
    completion_tokens: int,
    tools_enabled: bool,
    background: bool,
) -> dict[str, object]:
    return {
        "content_chars": len(content),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tools_enabled": tools_enabled,
        "background": background,
    }


def assistant_error_payload(error: str, background: bool | None = None) -> dict[str, object]:
    payload: dict[str, object] = {"error": error}
    if background is not None:
        payload["background"] = background
    return payload


def session_saved_payload(
    message_count: int,
    prompt_tokens: int | None = None,
    reason: str | None = None,
    initial: bool | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {"message_count": message_count}
    if prompt_tokens is not None:
        payload["prompt_tokens"] = prompt_tokens
    if reason is not None:
        payload["reason"] = reason
    if initial is not None:
        payload["initial"] = initial
    return payload


def task_started_payload(
    child_session_id: str,
    agent_name: str,
    model: str,
    mode: object,
    steps: object,
    permission_overlay: dict | None,
    permission_handoff: dict,
    derived_permission_kinds: list[str],
    task_job_id: str | None,
    tools: list[str],
    enabled_tools: list[str],
    tool_warnings: list[str],
    task: str,
    background: bool,
) -> dict[str, object]:
    return {
        "child_session_id": child_session_id,
        "agent": agent_name,
        "model": model,
        "mode": mode,
        "steps": steps,
        "permission_overlay": bool(permission_overlay),
        "permission_handoff": permission_handoff,
        "derived_permission_kinds": derived_permission_kinds,
        "task_job_id": task_job_id,
        "tools": tools,
        "enabled_tools": enabled_tools,
        "tool_warnings": tool_warnings,
        "task_chars": len(task),
        "background": background,
    }


def task_background_started_payload(
    child_session_id: str,
    task_job_id: str | None,
    agent_name: str,
    permission_handoff: dict,
) -> dict[str, object]:
    return {
        "child_session_id": child_session_id,
        "task_job_id": task_job_id,
        "agent": agent_name,
        "permission_handoff": permission_handoff,
    }


def task_completed_payload(
    child_session_id: str,
    task_job_id: str | None,
    agent_name: str,
    content: str,
    tools_enabled: bool,
    permission_handoff: dict,
    background: bool,
) -> dict[str, object]:
    return {
        "child_session_id": child_session_id,
        "task_job_id": task_job_id,
        "agent": agent_name,
        "result_chars": len(content),
        "tools_enabled": tools_enabled,
        "permission_handoff": permission_handoff,
        "background": background,
    }


def task_failed_payload(
    child_session_id: str,
    task_job_id: str | None,
    agent_name: str,
    error: str,
    permission_handoff: dict,
    background: bool,
) -> dict[str, object]:
    return {
        "child_session_id": child_session_id,
        "task_job_id": task_job_id,
        "agent": agent_name,
        "error": error,
        "permission_handoff": permission_handoff,
        "background": background,
    }


def task_child_session_started_extra(
    parent_session_id: str | None,
    agent_name: str,
    permission_overlay: dict | None,
    permission_handoff: dict,
    derived_permission_kinds: list[str],
    task_job_id: str | None,
    tools: list[str],
    enabled_tools: list[str],
    tool_warnings: list[str],
    background: bool,
) -> dict[str, object]:
    return {
        "parent_session_id": parent_session_id,
        "agent": agent_name,
        "permission_overlay": bool(permission_overlay),
        "permission_handoff": permission_handoff,
        "derived_permission_kinds": derived_permission_kinds,
        "task_job_id": task_job_id,
        "tools": tools,
        "enabled_tools": enabled_tools,
        "tool_warnings": tool_warnings,
        "background": background,
    }


def turn_started_payload(turn_id: str, tool_calls: list[dict], permission_overlay: dict | None) -> dict[str, object]:
    return {
        "turn_id": turn_id,
        "count": len(tool_calls),
        "tools": [tool_call.get("name") for tool_call in tool_calls],
        "permission_overlay": bool(permission_overlay),
    }


def turn_completed_payload(turn_id: str, tool_calls: list[dict], changed_files: list[str]) -> dict[str, object]:
    return {
        "turn_id": turn_id,
        "tools": [tool_call.get("name") for tool_call in tool_calls],
        "changed_files": changed_files,
        "changed_file_count": len(changed_files),
    }


def session_started_payload(
    model: str,
    cwd: str,
    extension_dir: str | None = None,
    reason: str | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "model": model,
        "cwd": cwd,
    }
    if extra:
        payload.update(extra)
    if extension_dir is not None:
        payload["extension_dir"] = extension_dir
    if reason is not None:
        payload["reason"] = reason
    return payload


