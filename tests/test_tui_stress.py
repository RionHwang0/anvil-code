from contextlib import contextmanager
import time

from anvil_code.tui import AnvilCodeTuiConfig, run_anvil_code_tui


def test_textual_tui_preserves_multiline_prompt_submission():
    messages = [{"role": "system", "content": "You are Anvil Code."}]

    def fake_chat(
        chat_messages,
        _system_prompt,
        model,
        _session_id,
        event_sink=None,
        turn_control=None,
        interactive_turn_id=None,
    ):
        answer = "received"
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            event_sink({"type": "assistant.delta", "delta": answer, "content_chars": len(answer)})
            event_sink({
                "type": "assistant.completed",
                "prompt_tokens": 10,
                "completion_tokens": 1,
                "total_tokens": 11,
            })
        chat_messages.append({"role": "assistant", "content": answer})
        return 10

    config = AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="You are Anvil Code.",
        messages=messages,
        session_id="multiline-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=fake_chat,
        save_session=lambda _session_id, _saved: None,
        estimate_tokens=lambda current: len(current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=lambda raw: {"text": f"command: {raw}"},
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: f"error: {exc}",
    )
    pasted_prompt = "첫 번째 줄\n두 번째 줄\n```python\nprint('hello')\n```"
    shortcut_prompt = "first line\nsecond line"
    continuation_prompt = "alpha\nbeta"
    ime_prompt = "한"
    prompts = [pasted_prompt, shortcut_prompt, continuation_prompt, ime_prompt]
    report = {}

    result = run_anvil_code_tui(
        config,
        test_inputs=prompts,
        test_report=report,
        test_paste_inputs=[pasted_prompt, None, None],
        test_input_key_sequences=[
            None,
            [*"first line", "ctrl+j", *"second line"],
            [*"alpha\\", "enter", *"beta"],
            [ime_prompt],
        ],
    )

    assert result == 0
    assert [message["content"] for message in messages if message["role"] == "user"] == prompts
    assert report["prompt_visual_lines"] == [5, 2, 2, 1]
    assert report["prompt_heights"] == [5, 2, 2, 1]
    assert report["prompt_guides_while_typing"] == ["", "", "", ""]
    for prompt in prompts:
        assert f"> {prompt}" in report["transcript_text"]


def test_textual_tui_survives_100_consecutive_turns_with_bounded_history(monkeypatch):
    monkeypatch.setenv("ANVIL_CODE_TUI_TRANSCRIPT_LIMIT", "80")
    monkeypatch.setenv("ANVIL_CODE_TUI_WIDGET_LIMIT", "100")
    messages = [{"role": "system", "content": "You are Anvil Code."}]
    calls = []
    saved_sessions = []

    def fake_chat(
        chat_messages,
        _prompt,
        model,
        _session_id,
        event_sink=None,
        turn_control=None,
        interactive_turn_id=None,
    ):
        turn = len(calls) + 1
        calls.append(turn)
        before_tool = f"answer {turn}: reading context before tool.\n"
        after_tool = f"answer {turn}: finished after tool with {'streaming text ' * 8}{turn}"
        content = before_tool + after_tool
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            event_sink({"type": "assistant.first_token"})
            for index in range(0, len(before_tool), 17):
                event_sink({
                    "type": "assistant.delta",
                    "delta": before_tool[index:index + 17],
                    "content_chars": min(index + 17, len(before_tool)),
                })
            event_sink({"type": "assistant.tool_calls", "tools": ["Read"], "count": 1})
            tool_call_id = f"read-{turn}"
            event_sink({
                "type": "tool.started",
                "name": "Read",
                "preview": f"file-{turn}.py",
                "tool_call_id": tool_call_id,
            })
            event_sink({
                "type": "tool.completed",
                "name": "Read",
                "preview": f"file-{turn}.py",
                "tool_call_id": tool_call_id,
                "duration_ms": 3,
            })
            for index in range(0, len(after_tool), 17):
                event_sink({
                    "type": "assistant.delta",
                    "delta": after_tool[index:index + 17],
                    "content_chars": len(before_tool) + min(index + 17, len(after_tool)),
                })
            event_sink({
                "type": "assistant.completed",
                "prompt_tokens": len(chat_messages) * 10,
                "completion_tokens": len(content),
                "total_tokens": len(chat_messages) * 10 + len(content),
            })
        chat_messages.append({"role": "assistant", "content": content})
        return len(chat_messages) * 10

    config = AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="You are Anvil Code.",
        messages=messages,
        session_id="stress-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=fake_chat,
        save_session=lambda session_id, saved: saved_sessions.append((session_id, len(saved))),
        estimate_tokens=lambda current: sum(len(str(item.get("content") or "")) for item in current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=lambda raw: {"text": f"command: {raw}"},
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: f"error: {exc}",
    )
    report = {}
    prompts = [f"turn {index}: please answer briefly" for index in range(1, 101)]

    started = time.monotonic()
    result = run_anvil_code_tui(config, test_inputs=prompts, test_report=report)
    elapsed = time.monotonic() - started

    assert result == 0
    assert len(calls) == 100
    assert len(messages) == 201
    assert len(saved_sessions) == 100
    assert report["turns"] == 100
    assert report["status"] == "READY"
    assert report["last_response_chars"] > 0
    assert report["transcript_plain"] <= 80
    assert report["message_widgets"] <= 100
    assert "answer 100: reading context before tool.\nanswer 100: finished after tool" not in report["transcript_text"]
    assert report["max_turn_seconds"] < 2.0
    # Each turn is bounded above; the total only guards against a hang (a loaded Windows machine needs about 30s).
    assert elapsed < 60.0


def test_textual_tui_handles_one_large_stream_delta_without_freezing(monkeypatch):
    monkeypatch.setenv("ANVIL_CODE_TUI_RESPONSE_DISPLAY_LIMIT", "2048")
    monkeypatch.setenv("ANVIL_CODE_TUI_TRANSCRIPT_ENTRY_LIMIT", "4096")
    messages = [{"role": "system", "content": "system"}]
    large_answer = "large response line\n" * 15_000

    def fake_chat(
        chat_messages,
        _prompt,
        model,
        _session_id,
        event_sink=None,
        turn_control=None,
        interactive_turn_id=None,
    ):
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            emitted = 0
            for delta in large_answer.splitlines(keepends=True):
                emitted += len(delta)
                event_sink({
                    "type": "assistant.delta",
                    "delta": delta,
                    "content_chars": emitted,
                })
            event_sink({
                "type": "assistant.completed",
                "prompt_tokens": 10,
                "completion_tokens": 50_000,
                "total_tokens": 50_010,
            })
        chat_messages.append({"role": "assistant", "content": large_answer})
        return 10

    config = AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="system",
        messages=messages,
        session_id="large-delta-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=fake_chat,
        save_session=lambda *_args: None,
        estimate_tokens=lambda current: len(current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=lambda raw: {"text": raw},
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: str(exc),
    )
    report = {}
    started = time.monotonic()
    result = run_anvil_code_tui(config, test_inputs=["large answer"], test_report=report)
    elapsed = time.monotonic() - started

    assert result == 0
    assert report["status"] == "READY"
    assert report["last_response_chars"] == len(large_answer)
    assert len(report["transcript_text"]) < 12_000
    assert elapsed < 5.0


def test_textual_tui_renders_permission_card_with_colored_diff():
    messages = [{"role": "system", "content": "You are Anvil Code."}]
    active_requester = {}
    permission_results = []

    @contextmanager
    def permission_requester_context(requester):
        active_requester["requester"] = requester
        try:
            yield
        finally:
            active_requester.clear()

    def fake_chat(
        chat_messages,
        _prompt,
        model,
        _session_id,
        event_sink=None,
        turn_control=None,
        interactive_turn_id=None,
    ):
        diff = "\n".join([
            "--- sample.py",
            "+++ sample.py",
            "@@ -1,2 +1,2 @@",
            "-print('old')",
            "+print('new')",
            " unchanged",
        ])
        requester = active_requester["requester"]
        permission_results.append(requester("edit", "/tmp/sample.py", "/tmp/sample.py", diff))
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            event_sink({"type": "assistant.first_token"})
            event_sink({"type": "assistant.delta", "delta": "done", "content_chars": 4})
            event_sink({
                "type": "assistant.completed",
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
            })
        chat_messages.append({"role": "assistant", "content": "done"})
        return 14

    config = AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="You are Anvil Code.",
        messages=messages,
        session_id="permission-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=fake_chat,
        save_session=lambda _session_id, _saved: None,
        estimate_tokens=lambda current: sum(len(str(item.get("content") or "")) for item in current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=lambda raw: {"text": f"command: {raw}"},
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: f"error: {exc}",
        permission_requester_context=permission_requester_context,
    )
    report = {}

    result = run_anvil_code_tui(
        config,
        test_inputs=["please edit sample.py"],
        test_report=report,
        test_permission_keys=["down", "enter"],
    )

    assert result == 0
    assert permission_results == [(True, "always")]
    assert "Permission request: Edit file" in report["transcript_text"]
    assert "Do you want to proceed?" in report["transcript_text"]
    rendered = report["rendered_messages"]
    assert "Proposed change" in rendered
    assert "╶" in rendered
    assert "[#d8ffe5 on #12452a]+print('new')" in rendered
    assert "[#ffe0e0 on #5a1f1f]-print('old')" in rendered
    assert "[#60a5fa]❯ 2. Yes, and don't ask again for this matching action[/]" in rendered
    assert "  1. Yes\n" in rendered
    assert "y, a, or n" not in rendered
    assert "Keyboard shortcuts" not in rendered
    assert "Permission approved always." in report["transcript_text"]


def test_textual_tui_queued_message_joins_current_turn_without_interrupting():
    messages = [{"role": "system", "content": "You are Anvil Code."}]
    calls = []

    def fake_chat(
        chat_messages,
        _prompt,
        model,
        _session_id,
        event_sink=None,
        turn_control=None,
        interactive_turn_id=None,
    ):
        calls.append(interactive_turn_id)
        deadline = time.monotonic() + 0.5
        queued = []
        interrupted = False
        while time.monotonic() < deadline:
            interrupted = interrupted or turn_control.interrupt_requested(interactive_turn_id)
            # The runtime picks queued messages up at its next step boundary.
            if turn_control.pending(interactive_turn_id):
                queued = turn_control.drain_steering(interactive_turn_id)
                break
            time.sleep(0.01)
        assert not interrupted
        for item in queued:
            chat_messages.append({"role": "user", "content": item.text})
            if event_sink:
                event_sink({"type": "steering.applied", "steering_id": item.id, "text": item.text})
        answer = "steering applied"
        if event_sink:
            event_sink({"type": "provider.request.started", "model": model})
            event_sink({"type": "assistant.delta", "delta": answer, "content_chars": len(answer)})
            event_sink({
                "type": "assistant.completed",
                "prompt_tokens": 20,
                "completion_tokens": 2,
                "total_tokens": 22,
            })
        chat_messages.append({"role": "assistant", "content": answer})
        return 20

    config = AnvilCodeTuiConfig(
        app_name="Anvil Code",
        runtime_model="fake-model",
        additional_dirs=[],
        tool_warnings=[],
        system_prompt="You are Anvil Code.",
        messages=messages,
        session_id="steering-session",
        context_window=200000,
        threshold=160000,
        stall_seconds=30,
        chat=fake_chat,
        save_session=lambda _session_id, _saved: None,
        estimate_tokens=lambda current: len(current),
        status_text=lambda: "status ok",
        doctor_text=lambda: "doctor ok",
        command_text=lambda raw: {"text": f"command: {raw}"},
        prepare_user_message=lambda user_text: (user_text, ""),
        format_error=lambda exc: f"error: {exc}",
    )
    report = {}

    result = run_anvil_code_tui(
        config,
        test_inputs=["start a long task"],
        test_steering_inputs=["focus only on tests"],
        test_report=report,
    )

    assert result == 0
    assert len(calls) == 1
    assert [message["content"] for message in messages if message["role"] == "user"] == [
        "start a long task",
        "focus only on tests",
    ]
    assert report["steering_pending"] == 0
    assert report["turn_active"] is False
    assert "> focus only on tests" in report["transcript_text"]
