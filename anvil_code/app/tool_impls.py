"""The built-in tools: Bash, file tools, tasks, todo, questions."""
from __future__ import annotations

import json

from anvil_code.repl_modes import (
    permission_mode as repl_permission_mode,
)
from anvil_code.tools.common import REFUSED_INSTRUCTION, tool_error, tool_success
from anvil_code.app import (
    runtime_env,
    session_store,
    permission_gate,
)
from anvil_code.runtime_events import emit_runtime_event


# ── Bash 보안 검사 ─────────────────────────────────────────────────────────────


def format_managed_tasks() -> str:
    return runtime_env.TASK_REGISTRY.format_tasks()


def format_managed_task(task_id: str) -> str:
    task_id = task_id.strip()
    if not task_id:
        return "사용법: /task <task_id>"
    snapshot = runtime_env.TASK_REGISTRY.snapshot(task_id)
    if snapshot.get("status") == "missing":
        return f"task not found: {task_id}"
    tail = runtime_env.TASK_REGISTRY.read_tail(task_id, 4000)
    lines = [
        f"Task {snapshot.get('task_id')}",
        f"  status: {snapshot.get('status')}",
        f"  pid: {snapshot.get('pid')}",
        f"  elapsed: {snapshot.get('elapsed_seconds')}s",
        f"  output: {snapshot.get('output_file')}",
        "",
        "Recent output:",
        tail.rstrip() or "(no output yet)",
    ]
    return "\n".join(lines)


def kill_managed_task(task_id: str) -> str:
    ok, message = runtime_env.TASK_REGISTRY.kill(task_id.strip())
    return message if ok else f"kill failed: {message}"


# ── 도구 구현 ─────────────────────────────────────────────────────────────────


def tool_task_output(inp: dict) -> str:
    task_id = str(inp.get("task_id") or "").strip()
    if not task_id:
        return tool_success(format_managed_tasks() or "백그라운드 명령이 없습니다.")
    snapshot = runtime_env.TASK_REGISTRY.snapshot(task_id)
    if snapshot.get("status") == "missing":
        known = ", ".join(str(item.get("task_id")) for item in runtime_env.TASK_REGISTRY.list()) or "(없음)"
        return tool_error(f"그런 백그라운드 명령이 없습니다: {task_id}. 현재 목록: {known}")
    try:
        max_chars = max(200, min(30_000, int(inp.get("max_chars") or 4_000)))
    except (TypeError, ValueError):
        max_chars = 4_000
    tail = runtime_env.TASK_REGISTRY.read_tail(task_id, max_chars).rstrip()
    lines = [
        f"task_id: {snapshot.get('task_id')}",
        f"status: {snapshot.get('status')}",
        f"elapsed: {snapshot.get('elapsed_seconds')}s",
        f"command: {snapshot.get('command')}",
    ]
    if snapshot.get("exit_code") is not None:
        lines.append(f"exit code: {snapshot.get('exit_code')}")
    lines.append(f"output_file: {snapshot.get('output_file')}")
    lines += ["", "최근 출력:", tail or "(아직 출력이 없습니다)"]
    return tool_success("\n".join(lines))


def tool_task_stop(inp: dict) -> str:
    task_id = str(inp.get("task_id") or "").strip()
    ok, text = runtime_env.TASK_REGISTRY.kill(task_id, "stopped by the assistant")
    return tool_success(text) if ok else tool_error(text)


_SESSION_TODOS: dict[str, list[dict[str, str]]] = {}
_TODO_STATUSES = ("pending", "in_progress", "completed")
UI_REQUEST_QUESTION = "ui.question"
UI_REQUEST_PLAN = "ui.plan"


def session_todos(session_id: str | None) -> list[dict[str, str]]:
    return list(_SESSION_TODOS.get(str(session_id or ""), []))


def tool_todo_write(inp: dict) -> str:
    raw = inp.get("todos")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if not isinstance(raw, list):
        return tool_error("todos는 {content, status} 항목의 배열이어야 합니다.")
    todos: list[dict[str, str]] = []
    for item in raw[:50]:
        if not isinstance(item, dict):
            continue
        content = " ".join(str(item.get("content") or "").split())
        status = str(item.get("status") or "pending").strip().lower()
        if not content:
            continue
        if status not in _TODO_STATUSES:
            return tool_error(f"status는 {', '.join(_TODO_STATUSES)} 중 하나여야 합니다: {status}")
        todos.append({"content": content[:300], "status": status})
    session_id = str(inp.get("__session_id") or "")
    _SESSION_TODOS[session_id] = todos
    event_sink = inp.get("__event_sink")
    if callable(event_sink):
        emit_runtime_event(event_sink, "todo.updated", todos=[dict(item) for item in todos])
    if session_id:
        session_store.log_event(session_id, "todo.updated", {"todos": todos})
    counts = {status: sum(1 for item in todos if item["status"] == status) for status in _TODO_STATUSES}
    active = [item["content"] for item in todos if item["status"] == "in_progress"]
    note = ""
    if len(active) > 1:
        note = "\n주의: in_progress는 한 번에 하나만 두세요."
    return tool_success(
        f"할 일 목록을 갱신했습니다: 완료 {counts['completed']} · 진행 중 {counts['in_progress']} · 남음 {counts['pending']}."
        + (f"\n진행 중: {active[0]}" if active else "")
        + note
    )


TODO_REMINDER_AFTER_ROUNDS = 8


def todo_reminder(session_id: str | None, rounds_since_update: int) -> str:
    """A short nudge when the todo list has open items and has not been touched for a while."""
    if rounds_since_update < TODO_REMINDER_AFTER_ROUNDS:
        return ""
    todos = session_todos(session_id)
    open_items = [item for item in todos if item.get("status") != "completed"]
    if not open_items:
        return ""
    listing = "\n".join(f"- [{item['status']}] {item['content']}" for item in todos[:20])
    return (
        "<system-reminder>\n할 일 목록을 한동안 갱신하지 않았습니다. 끝낸 항목은 TodoWrite로 completed 처리하고, "
        "계획이 바뀌었으면 목록을 고치세요. 현재 목록:\n"
        f"{listing}\n이 알림은 사용자에게 보이지 않습니다. 답변에서 언급하지 마세요.\n</system-reminder>"
    )


def tool_ask_user_question(inp: dict) -> str:
    question = " ".join(str(inp.get("question") or "").split())
    raw_options = inp.get("options")
    if isinstance(raw_options, str):
        try:
            raw_options = json.loads(raw_options)
        except ValueError:
            raw_options = None
    if not question or not isinstance(raw_options, list):
        return tool_error("question과 options(2~4개)가 필요합니다.")
    options: list[dict[str, str]] = []
    for item in raw_options[:6]:
        if isinstance(item, dict):
            label = " ".join(str(item.get("label") or "").split())
            description = " ".join(str(item.get("description") or "").split())
        else:
            label, description = " ".join(str(item).split()), ""
        if label:
            options.append({"label": label[:120], "description": description[:300]})
    if len(options) < 2:
        return tool_error("선택지는 2개 이상이어야 합니다.")
    requester = permission_gate.PERMISSION_REQUESTER.get()
    if not requester:
        return tool_success(
            "지금은 사용자에게 물어볼 수 없습니다(비대화형 실행). 가장 합리적인 선택지로 진행하고, "
            "무엇을 가정했는지 최종 답변에 분명히 적으세요."
        )
    session_id = str(inp.get("__session_id") or "")
    if session_id:
        session_store.log_event(session_id, "question.asked", {"question": question, "options": options})
    answered, answer = requester(
        UI_REQUEST_QUESTION,
        json.dumps({"question": question, "options": options}, ensure_ascii=False),
        "",
        None,
    )
    if session_id:
        session_store.log_event(session_id, "question.answered", {"answered": bool(answered), "answer": str(answer)[:500]})
    if not answered:
        return tool_success(
            "사용자가 질문에 답하지 않고 닫았습니다. 다시 묻지 말고, 사용자의 다음 지시를 기다리거나 "
            "가장 안전한 선택으로 진행하세요."
        )
    return tool_success(f"사용자의 답: {answer}")


def tool_exit_plan_mode(inp: dict) -> str:
    plan = str(inp.get("plan") or "").strip()
    if not plan:
        return tool_error("plan이 비어 있습니다. 승인받을 계획을 적어 주세요.")
    if repl_permission_mode.get() != "plan":
        return tool_success("지금은 계획 모드가 아닙니다. 승인 절차 없이 바로 진행하면 됩니다.")
    requester = permission_gate.PERMISSION_REQUESTER.get()
    if not requester:
        return tool_success("사용자 승인을 받을 수 없는 실행입니다. 계획을 최종 답변으로 제시하고 멈추세요.")
    session_id = str(inp.get("__session_id") or "")
    approved, detail = requester(UI_REQUEST_PLAN, plan, "", None)
    if session_id:
        session_store.log_event(session_id, "plan.reviewed", {"approved": bool(approved), "detail": str(detail)[:500], "plan_chars": len(plan)})
    if approved:
        return tool_success(
            "사용자가 계획을 승인했습니다. 이번 차례에는 도구를 더 호출하지 말고 한 문장으로만 답하세요. "
            "구현은 바로 다음 차례에 시작됩니다."
        )
    feedback = str(detail or "").strip()
    if feedback == "unattended":
        return tool_success("사용자 승인을 받을 수 없는 실행입니다. 계획을 최종 답변으로 제시하고 멈추세요.")
    if feedback and feedback not in {"denied", "rejected", "dismissed"}:
        return tool_success(f"사용자가 계획을 승인하지 않았습니다. 사용자 의견: {feedback}\n의견을 반영해 계획을 고친 뒤 다시 ExitPlanMode를 호출하세요.")
    return tool_success(f"사용자가 계획을 승인하지 않았습니다.\n{REFUSED_INSTRUCTION}")


