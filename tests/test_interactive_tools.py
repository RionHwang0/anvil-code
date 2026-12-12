"""Tools that talk to the user: the todo list, questions, and plan approval."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch
from anvil_code import app
from anvil_code.tools.common import waits_for_user


def test_todo_write_stores_the_list_and_reports_it(runtime):
    events = []
    result = app.tool_impls.tool_todo_write({
        "todos": [
            {"content": "읽기", "status": "completed"},
            {"content": "고치기", "status": "in_progress"},
            {"content": "테스트", "status": "pending"},
        ],
        "__session_id": "todo-session",
        "__event_sink": events.append,
    })
    assert "완료 1 · 진행 중 1 · 남음 1" in result
    assert [item["status"] for item in app.tool_impls.session_todos("todo-session")] == ["completed", "in_progress", "pending"]
    assert events and events[0]["type"] == "todo.updated" and len(events[0]["todos"]) == 3
    assert app.tool_impls.tool_todo_write({"todos": [{"content": "x", "status": "done"}]}).startswith("<tool_error>")


def test_question_goes_to_the_user_and_returns_the_answer(runtime):
    seen = {}

    def requester(kind, subject, pattern, preview=None):
        seen["kind"] = kind
        seen["payload"] = json.loads(subject)
        return True, "PostgreSQL"

    call = {"question": "어떤 DB를 쓸까요?", "options": [{"label": "SQLite (권장)"}, {"label": "PostgreSQL"}]}
    with app.permission_gate.permission_requester_context(requester):
        result = app.tool_impls.tool_ask_user_question(dict(call))
    assert seen["kind"] == app.tool_impls.UI_REQUEST_QUESTION
    assert [option["label"] for option in seen["payload"]["options"]] == ["SQLite (권장)", "PostgreSQL"]
    assert "PostgreSQL" in result
    # Nobody to ask: the tool says to proceed on a stated assumption, not an error.
    unattended = app.tool_impls.tool_ask_user_question(dict(call))
    assert not unattended.startswith("<tool_error>") and "가정" in unattended


def test_plan_approval_and_feedback(runtime):
    token = app.tool_impls.repl_permission_mode.set("plan")
    try:
        with app.permission_gate.permission_requester_context(lambda *args: (True, "acceptEdits")):
            assert "승인했습니다" in app.tool_impls.tool_exit_plan_mode({"plan": "1. a\n2. b"})
        with app.permission_gate.permission_requester_context(lambda *args: (False, "테스트부터 쓰세요")):
            rejected = app.tool_impls.tool_exit_plan_mode({"plan": "1. a\n2. b"})
        assert "테스트부터 쓰세요" in rejected and not waits_for_user(rejected)
        with app.permission_gate.permission_requester_context(lambda *args: (False, "rejected")):
            # No without a comment: the turn ends there and waits for the person.
            assert waits_for_user(app.tool_impls.tool_exit_plan_mode({"plan": "1. a\n2. b"}))
        with app.permission_gate.permission_requester_context(lambda *args: (False, "unattended")):
            assert not waits_for_user(app.tool_impls.tool_exit_plan_mode({"plan": "1. a\n2. b"}))
    finally:
        app.tool_impls.repl_permission_mode.reset(token)
    assert "계획 모드가 아닙니다" in app.tool_impls.tool_exit_plan_mode({"plan": "x"})


def test_interactive_tools_are_scoped(runtime):
    names = [app.tool_table.tool_schema_name(tool) for tool in app.tool_table.OPENAI_TOOLS]
    assert {"TodoWrite", "AskUserQuestion", "ExitPlanMode"} <= set(names)
    for agent in app.extension_store.load_anvil_codes().values():
        child_tools, _warnings = app.tool_table._openai_tools_for_agent(agent)
        child_names = {app.tool_table.tool_schema_name(tool) for tool in child_tools}
        assert not child_names & {"TodoWrite", "AskUserQuestion", "ExitPlanMode"}


def chunks(text, finish="stop"):
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None)
    return [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])]


def test_exit_plan_mode_is_offered_only_in_plan_mode(runtime):
    offered = []

    def create(**kwargs):
        offered.append({tool["function"]["name"] for tool in kwargs["tools"]})
        return chunks("ok")

    with patch.object(app.provider_calls, "chat_completion_create", side_effect=create):
        app.chat_loop._chat([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], "s", quiet=True)
        token = app.tool_impls.repl_permission_mode.set("plan")
        try:
            app.chat_loop._chat([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], "s", quiet=True)
        finally:
            app.tool_impls.repl_permission_mode.reset(token)
    assert "ExitPlanMode" not in offered[0] and "Bash" in offered[0]
    assert "ExitPlanMode" in offered[1] and "Bash" not in offered[1] and "Edit" not in offered[1]


def test_todo_reminder_appears_only_for_a_neglected_open_list(workspace):
    app.tool_impls.tool_todo_write({"todos": [
        {"content": "읽기", "status": "completed"}, {"content": "고치기", "status": "in_progress"},
    ], "__session_id": "todo-r"})
    assert app.tool_impls.todo_reminder("todo-r", 3) == ""
    reminder = app.tool_impls.todo_reminder("todo-r", app.tool_impls.TODO_REMINDER_AFTER_ROUNDS)
    assert "<system-reminder>" in reminder and "[in_progress] 고치기" in reminder
    app.tool_impls.tool_todo_write({"todos": [{"content": "읽기", "status": "completed"}], "__session_id": "todo-r"})
    assert app.tool_impls.todo_reminder("todo-r", 50) == ""
    assert app.tool_impls.todo_reminder("no-such-session", 50) == ""
