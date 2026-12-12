"""Keyboard behavior of the Textual prompt: modes, history, menus."""
from contextlib import contextmanager
import json
import os

from anvil_code.tui import AnvilCodeTuiConfig, run_anvil_code_tui
from anvil_code.tui_format import result_summary


HELP_TEXT = """Anvil Code commands

Session:
  /help  /status  /model  /resume  /exit
Tools:
  /tools  /tool-status
"""
DESCRIBED_TEXT = """Anvil Code quick commands

  /status      show session, model, cwd, tokens, permissions
"""


def make_config(messages, chat, command_text=None, permission_requester_context=None):
    return AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="You are Anvil Code.",
        messages=messages,
        session_id="interaction-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=chat,
        save_session=lambda _session_id, _saved: None,
        estimate_tokens=lambda current: len(current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=command_text or (lambda raw: {"text": f"command: {raw}"}),
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: f"error: {exc}",
        permission_requester_context=permission_requester_context,
    )


def answering_chat(answer="ok", before=None):
    def fake_chat(chat_messages, _prompt, model, _session_id, event_sink=None, turn_control=None, interactive_turn_id=None):
        if before:
            before()
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            event_sink({"type": "assistant.delta", "delta": answer, "content_chars": len(answer)})
            event_sink({"type": "assistant.completed", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
        chat_messages.append({"role": "assistant", "content": answer})
        return 1

    return fake_chat


def user_texts(messages):
    return [message["content"] for message in messages if message["role"] == "user"]




def test_result_summary_names_the_size_not_the_content():
    assert result_summary("a\nb\nc", tool="Read") == "Read 3 lines (ctrl+o to expand)"
    assert result_summary("3 passed", tool="Bash") == "3 passed"
    assert result_summary("first\nsecond", tool="Bash").startswith("first … +1 lines")
    assert result_summary("", tool="Bash") == ""


def test_shift_tab_cycles_modes_and_accept_edits_skips_workspace_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    messages = [{"role": "system", "content": "sys"}]
    requester = {}
    decisions = []

    @contextmanager
    def permission_requester_context(fn):
        requester["fn"] = fn
        yield

    def ask():
        inside = str(tmp_path / "sample.py")
        decisions.append(requester["fn"]("edit", inside, "*", "-old\n+new"))

    config = make_config(messages, answering_chat(before=ask), permission_requester_context=permission_requester_context)
    report = {}
    result = run_anvil_code_tui(
        config,
        test_inputs=["edit it"],
        test_report=report,
        test_input_key_sequences=[["shift+tab", *"edit it"]],
        # No approval keys are supplied: a prompt here would time the turn out.
    )
    assert result == 0
    assert decisions == [(True, "once")]
    assert report["permission_mode"] == "acceptEdits"
    assert "Permission request" not in report["transcript_text"]


def test_accept_edits_still_asks_outside_the_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "work"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    messages = [{"role": "system", "content": "sys"}]
    requester = {}
    decisions = []

    @contextmanager
    def permission_requester_context(fn):
        requester["fn"] = fn
        yield

    def ask():
        outside = str(tmp_path / "elsewhere.py")
        decisions.append(requester["fn"]("edit", outside, "*", "-old\n+new"))

    config = make_config(messages, answering_chat(before=ask), permission_requester_context=permission_requester_context)
    report = {}
    run_anvil_code_tui(
        config,
        test_inputs=["edit it"],
        test_report=report,
        test_input_key_sequences=[["shift+tab", *"edit it"]],
        test_permission_keys=["3"],
    )
    assert decisions == [(False, "denied")]
    assert "Permission request: Edit file" in report["transcript_text"]


def test_number_key_answers_the_approval_prompt():
    messages = [{"role": "system", "content": "sys"}]
    requester = {}
    decisions = []

    @contextmanager
    def permission_requester_context(fn):
        requester["fn"] = fn
        yield

    def ask():
        decisions.append(requester["fn"]("bash", "rm -rf build", "rm *", None))

    config = make_config(messages, answering_chat(before=ask), permission_requester_context=permission_requester_context)
    report = {}
    run_anvil_code_tui(config, test_inputs=["clean"], test_report=report, test_permission_keys=["2"])
    assert decisions == [(True, "always")]
    assert "Do you want to run this command?" in report["transcript_text"]


def test_up_arrow_recalls_the_previous_prompt():
    messages = [{"role": "system", "content": "sys"}]
    config = make_config(messages, answering_chat())
    run_anvil_code_tui(
        config,
        test_inputs=["first question", "first question again"],
        test_input_key_sequences=[None, ["up", *" again"]],
    )
    assert user_texts(messages) == ["first question", "first question again"]




def test_question_mark_opens_shortcuts_without_typing_it():
    messages = [{"role": "system", "content": "sys"}]
    config = make_config(messages, answering_chat())
    run_anvil_code_tui(
        config,
        test_inputs=["hello"],
        test_input_key_sequences=[["?", "escape", *"hello"]],
    )
    assert user_texts(messages) == ["hello"]


def test_history_file_is_not_touched_by_headless_runs(tmp_path, monkeypatch):
    target = tmp_path / "history.jsonl"
    monkeypatch.setenv("ANVIL_CODE_HISTORY_FILE", str(target))
    messages = [{"role": "system", "content": "sys"}]
    run_anvil_code_tui(make_config(messages, answering_chat()), test_inputs=["hello"])
    assert not os.path.exists(target)


def requester_chat(calls, answer="ok", events=()):
    """A fake model turn that asks the UI something through the requester."""
    requester = {}

    @contextmanager
    def permission_requester_context(fn):
        requester["fn"] = fn
        yield

    results = []

    def fake_chat(chat_messages, _prompt, model, _session_id, event_sink=None, turn_control=None, interactive_turn_id=None):
        for event in events:
            event_sink(dict(event))
        if calls:
            results.append(requester["fn"](*calls.pop(0)))
        event_sink({"type": "assistant.delta", "delta": answer, "content_chars": len(answer)})
        event_sink({"type": "assistant.completed", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
        chat_messages.append({"role": "assistant", "content": answer})
        return 1

    return fake_chat, permission_requester_context, results


QUESTION = json.dumps({
    "question": "어떤 DB를 쓸까요?",
    "options": [{"label": "SQLite (권장)", "description": "파일 하나"}, {"label": "PostgreSQL"}],
}, ensure_ascii=False)


def test_question_is_answered_with_a_number_key():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("ui.question", QUESTION, "", None)])
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["set it up"], test_report=report, test_permission_keys=["2"],
    )
    assert results == [(True, "PostgreSQL")]
    assert "Question: 어떤 DB를 쓸까요?" in report["transcript_text"]
    assert "Answer: PostgreSQL" in report["transcript_text"]


def test_question_accepts_a_typed_answer():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("ui.question", QUESTION, "", None)])
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["set it up"], test_permission_keys=["3", *"mysql", "enter"],
    )
    assert results == [(True, "mysql")]


def test_escape_dismisses_a_question_without_stopping_the_turn():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("ui.question", QUESTION, "", None)], answer="carried on")
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["set it up"], test_permission_keys=["escape"],
    )
    assert results == [(False, "dismissed")]
    assert messages[-1]["content"] == "carried on"


def test_approved_plan_switches_mode_and_starts_the_work():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("ui.plan", "1. 테스트 추가\n2. 구현", "", None)])
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["plan it"], test_report=report,
        test_input_key_sequences=[["shift+tab", "shift+tab", *"plan it"]],
        test_permission_keys=["1"],
    )
    assert results == [(True, "acceptEdits")]
    assert report["permission_mode"] == "acceptEdits"
    texts = user_texts(messages)
    assert texts[0] == "plan it" and "계획이 승인되었습니다" in texts[1]
    assert "Plan approved" in report["transcript_text"]


def test_rejected_plan_returns_the_feedback_and_stays_in_plan_mode():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("ui.plan", "1. 구현", "", None)])
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["plan it"], test_report=report,
        test_input_key_sequences=[["shift+tab", "shift+tab", *"plan it"]],
        test_permission_keys=["3", *"tests first", "enter"],
    )
    assert results == [(False, "tests first")]
    assert report["permission_mode"] == "plan"
    assert user_texts(messages) == ["plan it"]


def test_shell_command_approval_shows_the_command():
    messages = [{"role": "system", "content": "sys"}]
    chat, context, results = requester_chat([("bash", "rm -rf build && make", "*", None)])
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["clean"], test_report=report, test_permission_keys=["1"],
    )
    assert results == [(True, "once")]
    assert "rm -rf build && make" in report["transcript_text"]
    assert "don't ask again for this exact command" in report["transcript_text"]


def test_todo_list_and_reasoning_events_are_displayed_without_errors():
    messages = [{"role": "system", "content": "sys"}]
    todos = [{"content": "읽기", "status": "completed"}, {"content": "고치기", "status": "in_progress"}]
    events = [
        {"type": "assistant.reasoning", "delta": "먼저 파일을 봐야 한다."},
        {"type": "assistant.reasoning", "delta": " 그다음 고친다."},
        {"type": "todo.updated", "todos": todos},
        {"type": "tool.started", "name": "TodoWrite", "tool_call_id": "t1", "preview": ""},
        {"type": "tool.completed", "name": "TodoWrite", "tool_call_id": "t1", "preview": "", "result": "ok"},
    ]
    chat, context, _results = requester_chat([], events=events)
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["go"], test_report=report,
    )
    assert report["status"] == "READY"
    assert report["todos"] == todos
    assert "TodoWrite" not in report["transcript_text"]


def test_tool_output_with_color_codes_and_brackets_does_not_break_the_screen():
    from anvil_code.tui_format import escape_markup, strip_ansi
    from textual.content import Content

    nasty = "\x1b[1m===== test session starts =====\x1b[0m\n[1m=== x [100%] [#####   ] C:\\dir\\"
    assert "\x1b" not in strip_ansi(nasty)
    assert Content.from_markup(f"[dim]{escape_markup(nasty)}[/] end").plain.replace("\u200b", "").endswith("C:\\dir\\ end")

    messages = [{"role": "system", "content": "sys"}]
    events = [
        {"type": "tool.started", "name": "Bash", "tool_call_id": "b1", "preview": "pytest [x]"},
        {"type": "tool.output", "tool_call_id": "b1", "tail": nasty},
        {"type": "tool.completed", "name": "Bash", "tool_call_id": "b1", "preview": "pytest [x]", "result": nasty},
        {"type": "tool.started", "name": "Bash", "tool_call_id": "b2", "preview": "make"},
        {"type": "tool.failed", "name": "Bash", "tool_call_id": "b2", "preview": "make", "result": "[1m=== error [/] [bold"},
    ]
    chat, context, _results = requester_chat([("bash", "echo '[1m===' [/]", "*", "[1m=== [/dim]")], events=events)
    report = {}
    run_anvil_code_tui(
        make_config(messages, chat, permission_requester_context=context),
        test_inputs=["go [1m=== [/]"], test_report=report, test_permission_keys=["1"],
    )
    assert report["status"] == "READY"
    assert "test session starts" in report["transcript_text"] or "Bash(pytest" in report["transcript_text"]


def _screen_text(app):
    import re

    return re.sub(r"<[^>]+>", "", app.export_screenshot()).replace("&#160;", " ")


def test_long_approval_keeps_the_answers_on_screen_and_scrolls_the_details():
    """A diff, plan or command longer than the screen must not push the answers out of view."""
    seen = {}

    async def driver(app, pilot):
        diff = "\n".join(f"+line {index} " + "x" * 60 for index in range(120))
        app.show_permission_request({"kind": "edit", "subject": "/tmp/a.py", "pattern": "*", "preview": diff})
        await pilot.pause(0.2)
        await pilot.press("d")  # show the whole diff
        await pilot.pause(0.2)
        body = app.query_one("#permission-body")
        seen["edit_answers"] = all(label in _screen_text(app) for label in ("1. Yes", "3. No"))
        seen["edit_scrollable"] = body.max_scroll_y > 0 and body.scroll_y == 0
        await pilot.press("pagedown")
        await pilot.pause(0.2)
        seen["edit_scrolled"] = body.scroll_y > 0
        seen["edit_answers_after_scroll"] = "1. Yes" in _screen_text(app)
        app.dismiss_permission_panel()
        await pilot.pause(0.1)
        plan = "\n".join(f"{index}. step " + "y" * 50 for index in range(80))
        app.show_permission_request({"mode": "plan", "plan": plan})
        await pilot.pause(0.2)
        seen["plan_answers"] = "1. Yes, and auto-accept edits" in _screen_text(app)
        app.dismiss_permission_panel()
        await pilot.pause(0.1)
        command = "\n".join(f"echo {index} && " + "z" * 40 for index in range(60))
        app.show_permission_request({"kind": "bash", "subject": command, "pattern": "*"})
        await pilot.pause(0.2)
        seen["bash_answers"] = "1. Yes" in _screen_text(app)
        app.dismiss_permission_panel()

    config = make_config([{"role": "system", "content": "sys"}], answering_chat())
    run_anvil_code_tui(config, test_driver=driver, test_size=(100, 24))
    assert seen == {key: True for key in seen} and len(seen) == 6


def test_approvals_off_mode_asks_nothing_but_a_persons_sign_off(tmp_path, monkeypatch):
    from anvil_code.app.permission_gate import PERSON_ONLY_PATTERN
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANVIL_CODE_INITIAL_PERMISSION_MODE", "autoApprove")
    messages = [{"role": "system", "content": "sys"}]
    requester = {}
    decisions = []

    @contextmanager
    def permission_requester_context(fn):
        requester["fn"] = fn
        yield

    def ask():
        decisions.append(requester["fn"]("bash", "rm -rf build", "*", None))
        decisions.append(requester["fn"]("write", "/outside/the/workspace.txt", "externalPaths", "+new"))
        decisions.append(requester["fn"]("bash", "anvil qa-eval dataset approve q --all", PERSON_ONLY_PATTERN, None))

    config = make_config(messages, answering_chat(before=ask), permission_requester_context=permission_requester_context)
    report = {}
    result = run_anvil_code_tui(config, test_inputs=["do it"], test_report=report, test_permission_keys=["n"])
    assert result == 0
    assert decisions[:2] == [(True, "once"), (True, "once")]
    assert decisions[2][0] is False            # only the person's sign-off was shown, and refused here
    assert report["permission_mode"] == "autoApprove"
    assert report["transcript_text"].count("Permission request") <= 1
