"""The agent loop: tool-call checking, repeated calls, limits, steering and interrupts."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from anvil_code import app
import os
import threading
from contextlib import redirect_stdout
from io import StringIO
from anvil_code.tool_execution import extract_text_tool_calls, parse_tool_args_strict, validate_tool_arguments
from anvil_code.turn_control import TurnController

os.environ.setdefault("OPENAI_API_KEY", "test-key")


@pytest.fixture
def workspace_with_file(workspace):
    (workspace / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return workspace


def chunk(text=None, finish=None, call=None):
    calls = None
    if call:
        calls = [SimpleNamespace(index=0, id=call[0], type="function", function=SimpleNamespace(name=call[1], arguments=json.dumps(call[2])))]
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=calls)
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


def test_agent_loop_attaches_the_reminder_to_a_tool_result(workspace):
    (workspace / "a.txt").write_text("hello\n", encoding="utf-8")
    todos = [{"content": "조사", "status": "in_progress"}, {"content": "정리", "status": "pending"}]
    replies = [[chunk(call=("t0", "TodoWrite", {"todos": todos}), finish="tool_calls")]]
    for index in range(app.tool_impls.TODO_REMINDER_AFTER_ROUNDS + 1):
        # A different file each round: the same call repeated would trip the repeated-call stop.
        (workspace / f"a{index}.txt").write_text("hello\n", encoding="utf-8")
        replies.append([chunk(call=(f"r{index}", "Read", {"file_path": str(workspace / f"a{index}.txt")}), finish="tool_calls")])
    replies.append([chunk("끝"), chunk(finish="stop")])
    stream = iter(replies)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "go"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=lambda **kw: next(stream)):
        app.chat_loop._chat(messages, "s", quiet=True, session_id="todo-loop")
    tool_results = [m["content"] for m in messages if m["role"] == "tool"]
    reminded = [index for index, content in enumerate(tool_results) if "<system-reminder>" in content]
    assert reminded == [app.tool_impls.TODO_REMINDER_AFTER_ROUNDS]
    assert "hello" in tool_results[reminded[0]]


def run_turn(workspace, replies, **kwargs):
    stream = iter(replies)
    events = []
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "버그를 고쳐 주세요"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=lambda **kw: next(stream)):
        app.chat_loop._chat(messages, "s", quiet=True, event_sink=events.append, **kwargs)
    return messages, events


def test_refusing_a_request_ends_the_turn_and_waits_for_the_user(workspace):
    asked = []

    def refuse(kind, subject, pattern, preview=None):
        asked.append(subject)
        return False, "denied"

    # One reply only: asking the model again after the refusal would run out of replies and fail.
    replies = [[chunk(call=("c1", "Bash", {"command": "rm -rf build"}), finish="tool_calls")]]
    with app.permission_gate.permission_requester_context(refuse):
        messages, events = run_turn(workspace, replies, permission_overlay={"bash": {"*": "ask"}})
    assert asked == ["rm -rf build"]
    assert messages[-1]["role"] == "tool" and "거부" in messages[-1]["content"]
    finished = [event for event in events if event.get("type") == "assistant.completed"]
    assert [event["finish_reason"] for event in finished] == ["user_refused"]


def test_a_rule_that_forbids_an_action_lets_the_model_carry_on(workspace):
    replies = [
        [chunk(call=("c1", "Bash", {"command": "rm -rf build"}), finish="tool_calls")],
        [chunk("그 명령은 쓸 수 없어 멈춥니다."), chunk(finish="stop")],
    ]
    messages, events = run_turn(workspace, replies, permission_overlay={"bash": {"*": "deny"}})
    assert messages[-1] == {"role": "assistant", "content": "그 명령은 쓸 수 없어 멈춥니다."}


def test_claiming_an_edit_that_never_happened_is_questioned_once(workspace):
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")
    messages, events = run_turn(workspace, [
        [chunk("a.py를 수정했습니다.\n```python\nx = 2\n```"), chunk(finish="stop")],
        [chunk(call=("r1", "Read", {"file_path": str(workspace / "a.py")}), finish="tool_calls")],
        [chunk(call=("e1", "Edit", {"file_path": str(workspace / "a.py"), "old_string": "x = 1", "new_string": "x = 2"}), finish="tool_calls")],
        [chunk("a.py를 수정했습니다."), chunk(finish="stop")],
    ], session_id="claim-1")
    assert (workspace / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    reminders = [m for m in messages if m["role"] == "user" and "system-reminder" in str(m["content"])]
    assert len(reminders) == 1
    assert sum(1 for event in events if event["type"] == "assistant.unperformed_change_checked") == 1


def test_explanations_and_real_edits_are_not_questioned(workspace):
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")
    explained, _ = run_turn(workspace, [[chunk("x를 2로 바꾸려면 a.py의 첫 줄을 수정하면 됩니다."), chunk(finish="stop")]])
    assert not any("system-reminder" in str(m["content"]) for m in explained)
    edited, _ = run_turn(workspace, [
        [chunk(call=("r1", "Read", {"file_path": str(workspace / "a.py")}), finish="tool_calls")],
        [chunk(call=("e1", "Edit", {"file_path": str(workspace / "a.py"), "old_string": "x = 1", "new_string": "x = 3"}), finish="tool_calls")],
        [chunk("수정했습니다."), chunk(finish="stop")],
    ], session_id="claim-2")
    assert not any("system-reminder" in str(m["content"]) for m in edited)


def test_work_done_by_a_shell_command_is_not_questioned_but_shown_code_is(workspace):
    done_by_shell, _ = run_turn(workspace, [
        [chunk(call=("b1", "Bash", {"command": "echo hi"}), finish="tool_calls")],
        [chunk("명령을 실행했고 커밋했습니다."), chunk(finish="stop")],
    ])
    assert not any("system-reminder" in str(m["content"]) for m in done_by_shell)
    described, _ = run_turn(workspace, [
        [chunk(call=("b1", "Bash", {"command": "echo hi"}), finish="tool_calls")],
        [chunk("report.py를 고쳤습니다.\n```python\nprint(1)\n```"), chunk(finish="stop")],
        [chunk("실제로는 아무것도 바꾸지 않았습니다."), chunk(finish="stop")],
    ])
    assert sum("system-reminder" in str(m["content"]) for m in described) == 1
    assert described[-1]["content"] == "실제로는 아무것도 바꾸지 않았습니다."


class Chunk:
    usage = None

    def __init__(self, content: str = "", finish_reason: str | None = None, tool_calls=None):
        self.choices = [SimpleNamespace(
            delta=SimpleNamespace(
                content=content or None,
                reasoning=None,
                reasoning_content=None,
                tool_calls=tool_calls,
            ),
            finish_reason=finish_reason,
        )]


def test_quiet_chat_emits_no_human_console_output():
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "hello"}]
    output = StringIO()
    with patch.object(app.provider_calls, "chat_completion_create", return_value=[Chunk("done", "stop")]), \
         patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
         redirect_stdout(output):
        app.chat_loop._chat(messages, "system", openai_tools=[], quiet=True)
    assert output.getvalue() == ""


def test_tool_exception_always_becomes_protocol_result():
    original = dict(app.tool_table.TOOL_MAP)
    try:
        app.tool_table.TOOL_MAP["Explode"] = {
            "name": "Explode",
            "fn": lambda _inp: (_ for _ in ()).throw(ValueError("boom")),
            "concurrent_safe": False,
        }
        _call, result = app.tool_runner.execute_tool({"id": "x", "name": "Explode", "args": "{}"})
    finally:
        app.tool_table.TOOL_MAP.clear()
        app.tool_table.TOOL_MAP.update(original)
    assert result.startswith("<tool_error>")
    assert "ValueError: boom" in result


def test_tool_round_limit_emits_terminal_result():
    tool_call = SimpleNamespace(
        index=0,
        id="read-1",
        function=SimpleNamespace(name="Read", arguments='{"file_path":"a.py"}'),
    )
    events = []
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "inspect"}]
    with patch.object(app.provider_calls, "chat_completion_create", return_value=[Chunk("", "tool_calls", [tool_call])]), \
         patch.object(
             app.tool_runner,
             "run_tools_with_parallelism",
             return_value=[({"id": "read-1", "name": "Read", "args": '{"file_path":"a.py"}'}, "ok")],
         ), patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
        app.chat_loop._chat(
            messages,
            "system",
            openai_tools=[],
            quiet=True,
            max_rounds=1,
            event_sink=events.append,
        )
    assert "라운드 한도" in messages[-1]["content"]
    assert any(event["type"] == "turn.limit_reached" for event in events)
    assert any(
        event["type"] == "assistant.completed" and event.get("finish_reason") == "tool_round_limit"
        for event in events
    )


def _run_tool_loop(results, max_rounds=None):
    """Drive _chat with a model that calls Read forever; results[i] is what round i returns."""
    tool_call = SimpleNamespace(
        index=0,
        id="read-1",
        function=SimpleNamespace(name="Read", arguments='{"file_path":"a.py"}'),
    )
    events = []
    rounds = {"n": 0}
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "inspect"}]

    def run_tools(*_args, **_kwargs):
        index = rounds["n"]
        rounds["n"] += 1
        return [({"id": "read-1", "name": "Read", "args": '{"file_path":"a.py"}'}, results(index))]

    with patch.object(
        app.provider_calls, "chat_completion_create", side_effect=lambda *a, **k: [Chunk("", "tool_calls", [tool_call])]
    ), patch.object(app.tool_runner, "run_tools_with_parallelism", side_effect=run_tools), \
         patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
        app.chat_loop._chat(
            messages, "system", openai_tools=[], quiet=True, max_rounds=max_rounds, event_sink=events.append,
        )
    return rounds["n"], messages, events


def test_tool_loop_runs_past_forty_rounds_while_results_change():
    count, messages, events = _run_tool_loop(lambda index: f"output {index}", max_rounds=100)
    assert count == 100
    limit = [event for event in events if event["type"] == "turn.limit_reached"]
    assert limit and limit[0]["reason"] == "max_rounds"


def test_repeated_identical_tool_call_is_reminded_but_never_stopped():
    count, messages, events = _run_tool_loop(lambda index: "same", max_rounds=10)
    assert count == 10
    tool_messages = [message["content"] for message in messages if message.get("role") == "tool"]
    reminded = [index for index, content in enumerate(tool_messages) if "Repeating it will not change anything" in content]
    assert reminded == [2, 5, 8]
    limit = [event for event in events if event["type"] == "turn.limit_reached"]
    assert limit and limit[0]["reason"] == "max_rounds"


def call(name, args):
    return app.tool_runner.execute_tool({"id": "c1", "name": name, "args": args})[1]


def test_broken_json_arguments_are_reported_not_run(workspace_with_file):
    result = call("Read", '{"file_path": "a.py"')
    assert result.startswith("<tool_error>") and "올바른 JSON이 아닙니다" in result
    assert "a.py\n" not in result  # no directory listing passed off as a result


def test_misnamed_argument_names_the_right_one(workspace_with_file):
    result = call("Read", json.dumps({"path": "a.py"}))
    assert result.startswith("<tool_error>")
    assert "필수 인자가 없습니다: file_path" in result
    assert "알 수 없는 인자: path" in result
    assert "file_path(필수)" in result


def test_harmless_type_slips_are_converted(workspace_with_file):
    result = call("Read", json.dumps({"file_path": "a.py", "limit": "1", "offset": "2"}))
    assert not result.startswith("<tool_error>")
    assert "return 1" in result and "def f" not in result
    cleaned, error = validate_tool_arguments(
        "Edit",
        app.tool_table.TOOL_MAP["Edit"]["parameters"],
        {"file_path": "a.py", "old_string": "x", "new_string": "y", "replace_all": "true"},
    )
    assert error is None and cleaned["replace_all"] is True


def test_wrong_types_and_enum_values_are_rejected(workspace_with_file):
    result = call("Grep", json.dumps({"pattern": "f", "output": "everything"}))
    assert result.startswith("<tool_error>") and "files_with_matches" in result
    result = call("Read", json.dumps({"file_path": ["a.py"]}))
    assert result.startswith("<tool_error>") and "문자열" in result
    assert parse_tool_args_strict('["a"]')[1]


def test_unknown_tool_lists_what_exists(workspace_with_file):
    result = call("ReadFile", json.dumps({"path": "a.py"}))
    assert "'Read'을(를) 의도하셨나요?" in result
    assert "사용할 수 있는 도구:" in result and "Grep" in result


def test_tool_calls_written_as_text_are_recovered():
    text = (
        "파일을 읽겠습니다.\n<tool_call>\n{\"name\": \"Read\", \"arguments\": {\"file_path\": \"a.py\"}}\n</tool_call>\n"
        "<tool_call>{\"name\": \"Grep\", \"arguments\": \"{\\\"pattern\\\": \\\"f\\\"}\"}</tool_call>"
    )
    cleaned, calls = extract_text_tool_calls(text, {"Read", "Grep"})
    assert cleaned == "파일을 읽겠습니다."
    assert [(c["name"], json.loads(c["args"])) for c in calls] == [
        ("Read", {"file_path": "a.py"}), ("Grep", {"pattern": "f"}),
    ]
    # Text that merely mentions the tag, or names a tool that does not exist, is left alone.
    assert extract_text_tool_calls("use <tool_call> tags like this", {"Read"}) == ("use <tool_call> tags like this", [])
    untouched = '<tool_call>{"name": "Launch", "arguments": {}}</tool_call>'
    assert extract_text_tool_calls(untouched, {"Read"}) == (untouched, [])


def test_agent_loop_runs_a_tool_call_that_arrived_as_text(workspace_with_file):
    replies = iter([
        [chunk('<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>'), chunk(finish="stop")],
        [chunk("함수 f는 1을 돌려줍니다."), chunk(finish="stop")],
    ])
    events = []
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "a.py를 읽어 주세요"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=lambda **kw: next(replies)):
        app.chat_loop._chat(messages, "s", quiet=True, event_sink=events.append)
    roles = [m["role"] for m in messages[2:]]
    assert roles == ["assistant", "tool", "assistant"]
    assert messages[2]["tool_calls"][0]["function"]["name"] == "Read"
    assert "<tool_call>" not in str(messages[2].get("content") or "")
    assert "return 1" in messages[3]["content"]
    assert messages[4]["content"] == "함수 f는 1을 돌려줍니다."
    assert any(event["type"] == "assistant.text_replaced" for event in events)


def test_tool_rounds_are_unlimited_unless_a_limit_is_given():
    with patch.object(app.config_store, "load_config", return_value={}):
        assert app.chat_loop._tool_round_limit() is None
        assert app.chat_loop._tool_round_limit(100) == 100
    with patch.object(app.config_store, "load_config", return_value={"agent": {"maxToolRounds": 80}}):
        assert app.chat_loop._tool_round_limit() == 80
        assert app.chat_loop._tool_round_limit(5) == 5


def test_turn_controller_interrupt_cancels_active_tool_work():
    controller = TurnController()
    turn_id = controller.start_turn()
    started = threading.Event()
    result_holder = []

    def slow_tool(inp):
        token = inp["__cancellation_token"]
        started.set()
        while not token.cancelled:
            time.sleep(0.01)
        token.raise_if_cancelled()

    tool_call = {"id": "slow-1", "name": "SlowTool", "args": "{}"}
    with patch.dict(app.tool_table.TOOL_MAP, {
        "SlowTool": {"fn": slow_tool, "concurrent_safe": False},
    }, clear=False):
        worker = threading.Thread(
            target=lambda: result_holder.extend(app.tool_runner.run_tools_with_parallelism(
                [tool_call],
                turn_control=controller,
                interactive_turn_id=turn_id,
            )),
        )
        worker.start()
        assert started.wait(1.0)
        assert controller.request_interrupt(turn_id) is True
        worker.join(1.0)

    assert not worker.is_alive()
    assert len(result_holder) == 1
    assert "취소" in result_holder[0][1]


class FakeDelta:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = None


class FakeChoice:
    def __init__(self, content: str, finish_reason: str | None):
        self.delta = FakeDelta(content)
        self.finish_reason = finish_reason


class FakeChunk:
    usage = None

    def __init__(self, content: str, finish_reason: str | None = "stop"):
        self.choices = [FakeChoice(content, finish_reason)]


def test_chat_applies_steering_before_the_next_model_request():
    controller = TurnController()
    turn_id = controller.start_turn()
    requests = []
    events = []

    def fake_create(**kwargs):
        requests.append([dict(message) for message in kwargs["messages"]])
        if len(requests) == 1:
            def first_stream():
                yield FakeChunk("first answer")
                controller.queue_steering("focus on the failing test", turn_id)

            return first_stream()
        return [FakeChunk("revised answer")]

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "inspect the project"},
    ]
    with patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
         patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_create):
        app.chat_loop._chat(
            messages,
            "system",
            openai_tools=[],
            quiet=True,
            event_sink=events.append,
            turn_control=controller,
            interactive_turn_id=turn_id,
        )

    assert len(requests) == 2
    assert requests[1][-2:] == [
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "focus on the failing test"},
    ]
    assert messages[-1] == {"role": "assistant", "content": "revised answer"}
    assert [event["type"] for event in events].count("steering.applied") == 1
    assert controller.finish_turn(turn_id) == []


def test_interrupt_discards_unread_stream_chunks_and_applies_steering():
    controller = TurnController()
    turn_id = controller.start_turn()
    requests = []
    events = []

    def fake_create(**kwargs):
        requests.append([dict(message) for message in kwargs["messages"]])
        if len(requests) == 1:
            def interrupted_stream():
                yield FakeChunk("partial ", None)
                controller.queue_steering("stop and summarize", turn_id)
                controller.request_interrupt(turn_id)
                yield FakeChunk("text that must not render")

            return interrupted_stream()
        return [FakeChunk("summary")]

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "long task"},
    ]
    with patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
         patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_create):
        app.chat_loop._chat(
            messages,
            "system",
            openai_tools=[],
            quiet=True,
            event_sink=events.append,
            turn_control=controller,
            interactive_turn_id=turn_id,
        )

    assert len(requests) == 2
    assert "text that must not render" not in str(messages)
    assert requests[1][-2:] == [
        {"role": "assistant", "content": "partial "},
        {"role": "user", "content": "stop and summarize"},
    ]
    assert any(event["type"] == "turn.interrupted" for event in events)


def test_request_options_reach_the_main_request(tmp_path):
    config = tmp_path / "config.jsonc"
    config.write_text('{"provider": {"requestOptions": {"temperature": 0.2, "unknown": 1}}}', encoding="utf-8")
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        delta = SimpleNamespace(content="ok", reasoning=None, reasoning_content=None, tool_calls=None)
        return [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason="stop")])]

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    with patch.object(app.config_store, "config_candidates", return_value=[config]), \
            patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
            patch.object(app.provider_calls, "chat_completion_create", side_effect=create):
        app.chat_loop._chat(messages, "sys", openai_tools=[], quiet=True)
    assert captured["temperature"] == 0.2
    assert "unknown" not in captured
