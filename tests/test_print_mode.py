"""Running without the screen: options, print mode, stream-json, resuming the latest session."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
from anvil_code import app
from anvil_code.cli_args import pop_run_options


def test_run_options_are_parsed_and_removed():
    rest, options, error = pop_run_options(["--model", "m", "-p", "fix it", "--permission-mode", "acceptEdits", "--json"])
    assert error is None and rest == ["--model", "m", "--json"]
    assert options["print_prompt"] == "fix it" and options["permission_mode"] == "acceptEdits"
    assert pop_run_options(["--resume"])[2]
    assert pop_run_options(["--permission-mode", "yolo"])[2]
    assert pop_run_options(["--auto-approve"])[2]
    assert pop_run_options(["-c"])[1]["continue"] is True


def chunks(text, finish="stop"):
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None)
    return [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])]


def run_print(runtime, prompt, create, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    messages = [{"role": "system", "content": "s"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=create), redirect_stdout(out), redirect_stderr(err):
        code = app.print_mode.run_print_mode(prompt, messages, "s", "qwen-3.6-35b", "print-session", **kwargs)
    return code, out.getvalue(), err.getvalue(), messages


def test_print_mode_prints_the_answer_and_saves_the_session(runtime):
    code, out, _err, messages = run_print(runtime, "say hi", lambda **kw: chunks("안녕하세요"))
    assert code == 0 and out.strip() == "안녕하세요"
    assert app.session_store.load_session("print-session")[-1]["content"] == "안녕하세요"
    code, out, _err, _ = run_print(runtime, "say hi", lambda **kw: chunks("ok"), json_output=True)
    payload = json.loads(out)
    stats = payload.pop("stats")
    assert payload == {"result": "ok", "subtype": "success", "session_id": "print-session", "is_error": False}
    assert stats["model_requests"] == 1 and stats["tool_calls"] == 0 and "duration_seconds" in stats


def tool_call_chunks(name, arguments, call_id="c1"):
    call = SimpleNamespace(index=0, id=call_id, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    delta = SimpleNamespace(content=None, reasoning=None, reasoning_content=None, tool_calls=[call])
    return [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls")])]


def test_print_mode_declines_changes_unless_allowed(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    target = runtime / "note.txt"

    def scripted():
        replies = iter([tool_call_chunks("Write", {"file_path": str(target), "content": "written"}), chunks("done")])
        return lambda **kw: next(replies)

    code, _out, _err, messages = run_print(runtime, "write it", scripted())
    assert code == 0 and not target.exists()
    assert any(m.get("role") == "tool" and "<tool_error>" in str(m.get("content")) for m in messages)

    run_print(runtime, "write it", scripted(), permission_mode="acceptEdits")
    assert target.read_text(encoding="utf-8") == "written"


def test_print_mode_shell_changes_need_auto_approve(runtime, monkeypatch):
    monkeypatch.chdir(runtime)

    def scripted():
        replies = iter([tool_call_chunks("Bash", {"command": "touch made-by-shell"}), chunks("done")])
        return lambda **kw: next(replies)

    run_print(runtime, "make it", scripted(), permission_mode="acceptEdits")
    assert not (runtime / "made-by-shell").exists()
    run_print(runtime, "make it", scripted(), auto_approve=True)
    assert (runtime / "made-by-shell").exists()
    (runtime / "made-by-shell").unlink()
    run_print(runtime, "make it", scripted(), permission_mode="autoApprove")   # approvals off: the same
    assert (runtime / "made-by-shell").exists()


def test_latest_session_for_this_folder(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    assert app.cli_main.latest_session_for_cwd() is None
    app.session_store.save_session("session-1", [{"role": "system", "content": "s"}, {"role": "user", "content": "one"}])
    app.session_store.update_session_metadata("session-1", role="root", cwd=str(runtime))
    app.session_store.save_session("session-elsewhere", [{"role": "system", "content": "s"}])
    app.session_store.update_session_metadata("session-elsewhere", role="root", cwd="/somewhere/else")
    assert app.cli_main.latest_session_for_cwd() == "session-1"


def test_print_options_are_parsed():
    rest, options, error = pop_run_options(["-p", "go", "--output-format", "stream-json", "--max-turns", "3"])
    assert error is None and rest == []
    assert options["output_format"] == "stream-json" and options["max_turns"] == 3
    assert pop_run_options(["-p", "go", "--output-format", "xml"])[2]
    assert pop_run_options(["-p", "go", "--max-turns", "0"])[2]
    assert pop_run_options(["--max-turns", "3"])[2]


def chunk(text=None, finish=None):
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None)
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


def run_print_replies(prompt, replies, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    messages = [{"role": "system", "content": "s"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=lambda **kw: next(replies)), \
            redirect_stdout(out), redirect_stderr(err):
        code = app.print_mode.run_print_mode(prompt, messages, "s", "qwen-3.6-35b", "print-2", **kwargs)
    return code, out.getvalue(), messages


def test_stream_json_emits_one_event_per_step(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    (runtime / "a.txt").write_text("hello\n", encoding="utf-8")
    replies = iter([
        tool_call_chunks("Read", {"file_path": str(runtime / "a.txt")}),
        [chunk("내용은 "), chunk("hello 입니다", "stop")],
    ])
    code, out, _messages = run_print_replies("read it", replies, output_format="stream-json")
    events = [json.loads(line) for line in out.splitlines()]
    kinds = [event["type"] for event in events]
    assert code == 0
    assert kinds == ["system", "tool_started", "tool_completed", "assistant", "result"]
    assert events[1]["tool"] == "Read" and "hello" in events[2]["output"]
    assert events[3]["text"] == "내용은 hello 입니다"
    assert events[4]["result"] == "내용은 hello 입니다" and events[4]["is_error"] is False


def test_max_turns_stops_a_run_that_keeps_calling_tools(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    (runtime / "a.txt").write_text("hello\n", encoding="utf-8")
    count = {"n": 0}

    def endless():
        while True:
            count["n"] += 1
            yield tool_call_chunks("Read", {"file_path": str(runtime / "a.txt")}, call_id=f"c{count['n']}")

    code, _out, _messages = run_print_replies("loop", endless(), max_turns=3)
    assert code == 1  # running out of turns is an error result, as in Claude Code's print mode
    assert count["n"] == 3


def test_approvals_off_can_be_the_mode_sessions_start_in():
    from anvil_code.config import validate_permissions_config
    warnings = []
    kept = validate_permissions_config({"defaultMode": "autoApprove", "bash": {"rm *": "deny"}}, {}, warnings)
    assert kept["defaultMode"] == "autoApprove" and kept["bash"] == {"rm *": "deny"} and not warnings
    assert "defaultMode" not in validate_permissions_config({"defaultMode": "never"}, {}, warnings) and warnings
    rest, options, error = pop_run_options(["--permission-mode", "autoApprove"])
    assert error is None and options["permission_mode"] == "autoApprove"
