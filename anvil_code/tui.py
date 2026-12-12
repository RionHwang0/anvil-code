"""Textual interface for Anvil Code."""
from __future__ import annotations

from dataclasses import dataclass
import asyncio
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, ContextManager

from anvil_code.runtime_logging import logger
from anvil_code.terminal_io import (
    FALSE_VALUES,
    restore_terminal_modes,
)


@dataclass
class AnvilCodeTuiConfig:
    app_name: str
    runtime_model: str
    additional_dirs: list[str]
    tool_warnings: list[str]
    system_prompt: str
    messages: list
    session_id: str
    context_window: int
    threshold: int
    stall_seconds: int
    chat: Callable[..., int]
    save_session: Callable[[str, list], None]
    estimate_tokens: Callable[[list], int]
    status_text: Callable[[], str]
    doctor_text: Callable[[], str]
    command_text: Callable[[str], dict[str, object]]
    prepare_user_message: Callable[..., tuple[str, str]]
    format_error: Callable[[object], str]
    permission_requester_context: Callable[
        [Callable[[str, str, str, str | None], tuple[bool, str]]],
        ContextManager[Any],
    ] | None = None
    interrupt_tools: Callable[[str], int] | None = None
    ui_action: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None
    side_question: Callable[[list, str, Any], str] | None = None
    # finished background work the model has not been told about yet: how many, and take them as one text
    pending_task_notices: Callable[[], int] | None = None
    take_task_notices: Callable[[], str] | None = None


# autoApprove: nothing is asked (rules that deny, and sign-offs only a person may give, still hold)
PERMISSION_MODES = ("default", "acceptEdits", "plan", "autoApprove")
UI_REQUEST_QUESTION = "ui.question"
UI_REQUEST_PLAN = "ui.plan"
PLAN_APPROVED_MESSAGE = "계획이 승인되었습니다. 승인된 계획대로 구현을 시작하세요. (The plan was approved. Implement it now.)"
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
DOUBLE_PRESS_SECONDS = 2.0
HISTORY_LIMIT = 500


def prompt_history_path() -> Path:
    configured = os.environ.get("ANVIL_CODE_HISTORY_FILE")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".anvil-code" / "prompt_history.jsonl"


def load_prompt_history(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    entries: list[str] = []
    for line in lines[-HISTORY_LIMIT:]:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, str) and value.strip():
            entries.append(value)
    return entries


def append_prompt_history(path: Path, entry: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        logger.debug("Failed to save prompt history", exc_info=True)


def run_anvil_code_tui(
    config: AnvilCodeTuiConfig,
    test_inputs: list[str] | None = None,
    test_report: dict[str, object] | None = None,
    test_permission_keys: list[str] | None = None,
    test_steering_inputs: list[str] | None = None,
    test_paste_inputs: list[str | None] | None = None,
    test_input_key_sequences: list[list[str] | None] | None = None,
    test_driver=None,
    test_size: tuple[int, int] = (100, 40),
) -> int:
    # The coding environment may export NO_COLOR globally. Anvil Code's TUI
    # uses color as interaction feedback, so interactive rendering opts back in.
    os.environ.pop("NO_COLOR", None)
    os.environ.setdefault("FORCE_COLOR", "1")
    try:
        from textual import events
        from textual.containers import VerticalScroll
        from anvil_code import tui_app
        from anvil_code.tui_widgets import PromptTextArea
    except Exception as exc:
        raise RuntimeError("Textual is not installed. Run: pip install -r requirements.txt") from exc

    headless = test_inputs is not None or test_driver is not None
    history_path = None if headless else prompt_history_path()


    app = tui_app.AnvilCodeTextualApp(config, history_path)
    if test_driver is not None:
        # Tests that need the app itself: `await test_driver(app, pilot)`.
        async def run_test_driver() -> None:
            async with app.run_test(headless=True, size=test_size) as pilot:
                await test_driver(app, pilot)
        asyncio.run(run_test_driver())
        return 0
    if test_inputs is not None:
        async def run_test_inputs() -> None:
            started_at = time.monotonic()
            turn_durations: list[float] = []
            permission_keys = list(test_permission_keys or [])
            steering_inputs = list(test_steering_inputs or [])
            paste_inputs = list(test_paste_inputs or [])
            key_sequences = list(test_input_key_sequences or [])
            prompt_heights: list[int] = []
            prompt_visual_lines: list[int] = []
            prompt_guides_while_typing: list[str] = []
            async with app.run_test(headless=True, size=(100, 40)) as pilot:
                input_widget = app.query_one("#input", PromptTextArea)
                for turn_index, text in enumerate(test_inputs):
                    turn_started = time.monotonic()
                    paste_text = paste_inputs[turn_index] if turn_index < len(paste_inputs) else None
                    key_sequence = key_sequences[turn_index] if turn_index < len(key_sequences) else None
                    if paste_text is not None:
                        app.post_message(events.Paste(paste_text))
                        await pilot.pause(0.02)
                    elif key_sequence is not None:
                        await pilot.press(*key_sequence)
                    else:
                        input_widget.load_text(text)
                    await pilot.pause(0.07)
                    prompt_heights.append(int(input_widget.size.height))
                    prompt_visual_lines.append(int(input_widget.wrapped_document.height))
                    # The guide is the editor's placeholder: visible only while empty.
                    prompt_guides_while_typing.append(
                        "" if input_widget.text else str(input_widget.placeholder or "")
                    )
                    await pilot.press("enter")
                    if turn_index == 0 and steering_inputs:
                        await pilot.pause(0.02)
                        for steering_text in steering_inputs:
                            input_widget.load_text(steering_text)
                            await pilot.press("enter")
                            await pilot.pause(0.01)
                    for _ in range(500):
                        await pilot.pause(0.01)
                        if getattr(app, "awaiting_permission", None) and permission_keys:
                            await pilot.press(permission_keys.pop(0))
                        if getattr(app, "status_state", "READY") == "READY":
                            break
                    else:
                        raise TimeoutError(
                            f"TUI test turn timed out: {text}; "
                            f"status={getattr(app, 'status_state', '')}; "
                            f"active={app.turn_controller.is_active()}; "
                            f"pending_chars={getattr(app.stream_buffer, 'pending_size', -1)}; "
                            f"segment_chars={len(getattr(app.stream_buffer, 'segment', ''))}; "
                            "tail="
                            f"{[str(item)[-500:] for item in list(getattr(app, 'transcript_plain', []))[-2:]]}"
                        )
                    turn_durations.append(time.monotonic() - turn_started)
                await pilot.pause(0.05)
                if test_report is not None:
                    transcript = app.query_one("#transcript-scroll", VerticalScroll)
                    test_report.update({
                        "turns": len(test_inputs),
                        "elapsed_seconds": time.monotonic() - started_at,
                        "max_turn_seconds": max(turn_durations) if turn_durations else 0.0,
                        "transcript_plain": len(getattr(app, "transcript_plain", [])),
                        "transcript_text": "\n\n".join(getattr(app, "transcript_plain", [])),
                        "rendered_messages": "\n\n".join(getattr(app, "transcript_markup", [])),
                        "message_widgets": len(getattr(transcript, "children", [])),
                        "status": getattr(app, "status_state", ""),
                        "last_response_chars": len(getattr(app, "last_response_plain", "")),
                        "steering_pending": len(app.turn_controller.pending()),
                        "turn_active": app.turn_controller.is_active(),
                        "prompt_heights": prompt_heights,
                        "prompt_visual_lines": prompt_visual_lines,
                        "prompt_guides_while_typing": prompt_guides_while_typing,
                        "permission_mode": getattr(app, "permission_mode", ""),
                        "todos": list(getattr(app, "todos", [])),
                    })
        asyncio.run(run_test_inputs())
        return 0

    # Full screen: the transcript scrolls inside the app and the prompt stays
    # pinned to the bottom. Mouse reporting gives wheel scrolling and
    # drag-to-copy; ANVIL_CODE_TUI_MOUSE=0 leaves selection to the terminal.
    mouse_setting = os.environ.get("ANVIL_CODE_TUI_MOUSE", "").strip().lower()
    try:
        app.run(mouse=mouse_setting not in FALSE_VALUES)
    finally:
        restore_terminal_modes()
    return 0
