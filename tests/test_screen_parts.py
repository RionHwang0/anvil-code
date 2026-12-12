"""Pieces behind the screen: terminal modes, event buffer, theme, transcript bounds, clipboard, turn controller."""
from __future__ import annotations

import threading
import time
from unittest.mock import patch
from anvil_code import app
import os
from io import StringIO
from anvil_code.runtime_events import RuntimeEventBuffer
from anvil_code.terminal_io import TERMINAL_MODE_RESET, restore_terminal_modes
from anvil_code.transcript import BoundedTranscript, StreamingTextBuffer
from anvil_code.tui_theme import ANVIL_CODE_TUI_CSS
from anvil_code.terminal_io import (
    copy_with_system_clipboard,
)
from anvil_code.turn_control import TurnController

os.environ.setdefault("OPENAI_API_KEY", "test-key")


def test_context_usage_breaks_the_window_down(runtime):
    messages = [
        {"role": "system", "content": "s" * 4000},
        {"role": "user", "content": "[이전 대화 요약]\n" + "요약 " * 200},
        {"role": "user", "content": "u" * 2000},
        {"role": "assistant", "content": "a" * 8000},
        {"role": "tool", "content": "t" * 40000},
    ]
    text = app.screen_session.format_context_usage(messages, "context-test-model", 240_000, 200_000)
    assert "of 240,000 tokens" in text and "Compaction starts at about 200,000" in text
    for label in ("System instructions", "Tool definitions", "Summary of earlier conversation", "Your messages", "Assistant messages", "Tool results", "Free"):
        assert label in text
    tool_line = next(line for line in text.splitlines() if line.strip().startswith("Tool results"))
    assert "10,001" in tool_line  # 40,000 characters plus the role


def test_restore_terminal_modes_disables_mouse_and_paste_reporting():
    stream = StringIO()

    assert restore_terminal_modes(stream) is True
    assert stream.getvalue() == TERMINAL_MODE_RESET
    assert "\x1b[?1003l" in stream.getvalue()
    assert "\x1b[?1006l" in stream.getvalue()
    assert "\x1b[?2004l" in stream.getvalue()


def test_runtime_event_buffer_coalesces_only_adjacent_deltas():
    buffer = RuntimeEventBuffer()
    received = []
    buffer.put({"type": "assistant.delta", "delta": "hel", "content_chars": 3})
    buffer.put({"type": "assistant.delta", "delta": "lo", "content_chars": 5})
    buffer.put({"type": "tool.started", "name": "Read"})
    buffer.put({"type": "assistant.delta", "delta": "done", "content_chars": 9})

    assert buffer.drain(received.append, max_events=None) == 4
    assert received == [
        {"type": "assistant.delta", "delta": "hello", "content_chars": 5},
        {"type": "tool.started", "name": "Read"},
        {"type": "assistant.delta", "delta": "done", "content_chars": 9},
    ]


def test_tui_theme_keeps_prompt_visually_bounded():
    input_rule = ANVIL_CODE_TUI_CSS.split("#input {", 1)[1].split("}", 1)[0]
    assert "border: none" in input_rule
    assert "min-height: 1" in input_rule
    assert "max-height: 10" in input_rule
    # The prompt sits between two rules and is pinned under the transcript.
    assert "border-top: solid" in ANVIL_CODE_TUI_CSS.split("#prompt-wrap {", 1)[1].split("}", 1)[0]


def test_tui_theme_gives_the_transcript_the_remaining_space():
    assert "height: 1fr" in ANVIL_CODE_TUI_CSS.split("\n#transcript-scroll {", 1)[1].split("}", 1)[0]
    assert ".user-message" in ANVIL_CODE_TUI_CSS
    assert "#permission-panel" in ANVIL_CODE_TUI_CSS
    assert "#welcome.compact" not in ANVIL_CODE_TUI_CSS


def test_transcript_and_stream_tail_are_bounded():
    transcript = BoundedTranscript(limit=50)
    for index in range(100):
        transcript.append(str(index), str(index))
    assert len(transcript.plain) == 50
    assert transcript.dropped == 50

    stream = StreamingTextBuffer(segment_limit=1024)
    stream.queue("x" * 3000)
    stream.flush()
    sealed = stream.split_segment()
    assert sealed is not None
    assert len(stream.segment) <= 2000
    assert len(stream.full_text()) == 3000

    large_stream = StreamingTextBuffer(segment_limit=1024)
    large_stream.queue("a" * 250_000)
    large_stream.flush()
    assert large_stream.trim_display_segment(8192) is True
    assert len(large_stream.segment) <= 8192
    assert len(large_stream.full_text()) == 250_000


def test_turn_controller_preserves_late_steering_on_finish():
    controller = TurnController()
    turn_id = controller.start_turn()

    first = controller.queue_steering("focus on tests", turn_id)
    second = controller.queue_steering("do not change the API", turn_id)

    assert [item.id for item in controller.pending(turn_id)] == [first.id, second.id]
    assert controller.pop_latest(turn_id) == second
    assert controller.finish_turn(turn_id) == [first]
    assert not controller.is_active()


def test_turn_controller_interrupt_closes_active_provider_stream():
    controller = TurnController()
    turn_id = controller.start_turn()
    closed = []
    closed_event = threading.Event()

    def close_stream():
        closed.append(True)
        closed_event.set()

    controller.set_stream_closer(turn_id, close_stream)

    assert controller.request_interrupt(turn_id) is True

    assert closed_event.wait(1.0)
    assert closed == [True]
    assert controller.interrupt_requested(turn_id) is True


def test_interrupt_cleanup_never_blocks_the_ui_caller():
    controller = TurnController()
    turn_id = controller.start_turn()
    cleanup_done = threading.Event()

    def slow_close():
        time.sleep(0.3)
        cleanup_done.set()

    controller.set_stream_closer(turn_id, slow_close)
    started = time.monotonic()
    assert controller.request_interrupt(turn_id) is True
    elapsed = time.monotonic() - started

    assert elapsed < 0.1
    assert cleanup_done.wait(1.0)


def test_linux_clipboard_uses_available_x11_command():
    completed = []

    def fake_run(command, **kwargs):
        completed.append((command, kwargs))

    with patch("anvil_code.terminal_io.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name == "xclip" else None), \
         patch("anvil_code.terminal_io.subprocess.run", side_effect=fake_run):
        result = copy_with_system_clipboard(
            "copied text",
            environ={"DISPLAY": ":0", "PATH": "/usr/bin"},
            platform_name="linux",
        )

    assert result.copied is True
    assert result.method == "xclip"
    assert completed[0][0] == ["xclip", "-selection", "clipboard"]
    assert completed[0][1]["input"] == "copied text"


def test_headless_linux_clipboard_reports_no_local_transport():
    with patch("anvil_code.terminal_io.shutil.which", return_value=None):
        result = copy_with_system_clipboard(
            "copied text",
            environ={"PATH": "/usr/bin"},
            platform_name="linux",
        )

    assert result.copied is False
    assert result.method is None
