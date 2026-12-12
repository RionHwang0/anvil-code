"""The Textual screen: the application class and the pieces it draws with."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from anvil_code.runtime_events import RuntimeEventBuffer
from anvil_code.runtime_logging import logger
from anvil_code.terminal_io import (
    FALSE_VALUES,
)
from anvil_code.transcript import BoundedTranscript, StreamingTextBuffer
from anvil_code.tui_theme import ANVIL_CODE_TUI_CSS
from anvil_code.tui_format import (
    escape_markup,
    format_count,
    format_elapsed,
    prompt_guide,
    shortcuts_text,
    welcome_text,
)
from anvil_code.turn_control import TurnController
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, VerticalScroll
from textual.widgets import Static
from anvil_code.tui_widgets import PermissionCard, PromptTextArea, ToolStatusRow
from anvil_code.tui import (
    AnvilCodeTuiConfig,
    DOUBLE_PRESS_SECONDS,
    PERMISSION_MODES,
    SPINNER_FRAMES,
    load_prompt_history,
)
from anvil_code.tui_render import (
    tool_activity,
)
from anvil_code.tui_pickers import PickerScreens
from anvil_code.tui_transcript import TranscriptView
from anvil_code.tui_prompt import PromptInput
from anvil_code.tui_permission import PermissionPanel
from anvil_code.tui_turns import TurnRunner


class AnvilCodeTextualApp(PickerScreens, TranscriptView, PromptInput, PermissionPanel, TurnRunner, App):
    TITLE = ""
    SUB_TITLE = ""
    CSS = ANVIL_CODE_TUI_CSS
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+c", "ctrl_c", "Interrupt or exit", priority=True),
        Binding("ctrl+l", "clear_log", "Clear screen"),
        Binding("ctrl+y", "copy_last_response", "Copy last response"),
        Binding("ctrl+shift+y", "copy_transcript", "Copy transcript"),
        Binding("ctrl+o", "toggle_details", "Expand tool output"),
        Binding("escape", "escape", "Interrupt"),
        Binding("shift+tab", "cycle_mode", "Cycle permission mode"),
        Binding("alt+up", "edit_latest_steering", "Edit latest queued message"),
        Binding("pageup", "scroll_transcript_up", "Scroll up", priority=True),
        Binding("pagedown", "scroll_transcript_down", "Scroll down", priority=True),
    ]

    awaiting_permission: dict[str, Any] | None = None
    permission_selected_index = 0
    last_response_plain = ""
    last_image_paste_key = ""
    last_image_paste_time = 0.0
    status_state = "READY"

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def __init__(self, config: AnvilCodeTuiConfig, history_path: Path | None = None) -> None:
        # Set before the base class starts: it may call into methods that read them.
        self.config = config
        self.history_path = history_path
        super().__init__()
        self.title = config.app_name

    def compose(self) -> ComposeResult:
        with Container(id="root"):
            with VerticalScroll(id="transcript-scroll", can_focus=False):
                yield Static(
                    welcome_text(
                        self.config.app_name,
                        len(self.config.tool_warnings),
                        len(self.config.additional_dirs),
                        self.config.runtime_model,
                        os.getcwd(),
                    ),
                    id="welcome",
                )
            yield Static("", id="todos")
            yield Static("", id="spinner")
            yield Static("", id="steering-queue")
            yield PermissionCard(id="permission-panel")
            with Horizontal(id="prompt-wrap"):
                yield Static(">", id="prompt-glyph")
                yield PromptTextArea(
                    placeholder=prompt_guide(self.config.app_name, ""),
                    soft_wrap=True,
                    show_line_numbers=False,
                    highlight_cursor_line=False,
                    compact=True,
                    id="input",
                )
            yield Static("", id="menu")
            with Horizontal(id="footer"):
                yield Static("", id="footer-left")
                yield Static("", id="footer-right")

    def on_mount(self) -> None:
        transcript_limit = int(os.environ.get("ANVIL_CODE_TUI_TRANSCRIPT_LIMIT") or 800)
        self.transcript_store = BoundedTranscript(transcript_limit)
        self.transcript_plain = self.transcript_store.plain
        self.transcript_markup = self.transcript_store.markup
        self.transcript_widgets = deque()
        self.transcript_widget_limit = max(
            100,
            int(os.environ.get("ANVIL_CODE_TUI_WIDGET_LIMIT") or transcript_limit),
        )
        self.response_display_limit = max(
            2_048,
            int(os.environ.get("ANVIL_CODE_TUI_RESPONSE_DISPLAY_LIMIT") or 4_096),
        )
        self.transcript_entry_limit = max(
            4_096,
            int(os.environ.get("ANVIL_CODE_TUI_TRANSCRIPT_ENTRY_LIMIT") or 8_192),
        )
        self.new_output_pending = False
        self.auto_follow = True
        self.runtime_rows: dict[str, Any] = {}
        self.runtime_live: dict[str, str] = {}
        self.runtime_usage: dict[str, int] = {}
        self.runtime_tools: dict[str, dict[str, Any]] = {}
        self.runtime_last_event_at = time.monotonic()
        self.turn_started_at = time.monotonic()
        self.turn_token_estimate: int | None = None
        self.runtime_assistant_chars = 0
        self.spinner_index = 0
        self.stream_buffer = StreamingTextBuffer(
            max(1024, int(os.environ.get("ANVIL_CODE_TUI_STREAM_SEGMENT_CHARS") or 4096))
        )
        self.reset_live_assistant()
        self.runtime_events = RuntimeEventBuffer()
        self.awaiting_permission = None
        self.permission_selected_index = 0
        self.turn_controller = TurnController()
        self.active_model_turn_id: str | None = None
        initial_mode = os.environ.get("ANVIL_CODE_INITIAL_PERMISSION_MODE", "default")
        self.permission_mode = initial_mode if initial_mode in PERMISSION_MODES else "default"
        self.turn_permission_mode = self.permission_mode
        self.details_expanded = False
        self.shortcuts_visible = False
        self.menu_kind = ""
        self.menu_items: list[tuple[str, str]] = []
        self.menu_index = 0
        self.menu_request = 0
        self.command_catalog: list[tuple[str, str]] | None = None
        self.history: list[str] = load_prompt_history(self.history_path) if self.history_path else []
        self.history_index: int | None = None
        self.history_draft = ""
        self.menu_suppressed_text: str | None = None
        self.notice_text = ""
        self.notice_until = 0.0
        self.last_ctrl_c_at = 0.0
        self.last_ctrl_d_at = 0.0
        self.last_escape_at = 0.0
        self.shell_busy = False
        self.background_task_ids: set[str] = set()
        self.permission_text_entry = False
        self.permission_request_lock = threading.Lock()
        self.turn_marks: list[dict[str, Any]] = []
        self.history_search = False
        self.history_matches: list[str] = []
        self.pasted_blocks: dict[str, str] = {}
        self.last_rewind_escape_at = 0.0
        self.plan_followup_mode = ""
        self.todos: list[dict[str, str]] = []
        self.reasoning_text = ""
        self.reasoning_widget: Static | None = None
        self.reasoning_started_at = 0.0
        self.reasoning_last_render = 0.0
        self.track_transcript_widget(self.query_one("#welcome", Static))
        for warning in self.config.tool_warnings:
            self.append_note(f"[yellow]tool warning:[/] {escape_markup(str(warning))}", f"tool warning: {warning}")
        self.show_conversation_tail("Resumed session")
        self.set_status("READY")
        self.refresh_footer()
        self.set_interval(0.1, self.animate_status)
        self.set_interval(0.025, self.drain_runtime_events)
        self.set_interval(0.025, self.drain_live_assistant_buffer)
        self.set_interval(0.5, self.follow_up_background_work)
        self.query_one("#input", PromptTextArea).focus()

    def attention(self) -> None:
        """Ring the terminal bell: something needs the person, or long work is done."""
        if os.environ.get("ANVIL_CODE_TUI_BELL", "1").strip().lower() in FALSE_VALUES:
            return
        try:
            self.bell()
        except Exception:
            logger.debug("Terminal bell failed", exc_info=True)


    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    def input_widget(self) -> PromptTextArea:
        return self.query_one("#input", PromptTextArea)

    def transcript(self) -> VerticalScroll:
        return self.query_one("#transcript-scroll", VerticalScroll)

    def content_width(self) -> int:
        try:
            width = int(self.transcript().size.width)
        except Exception:
            width = 0
        if width <= 0:
            width = shutil.get_terminal_size((100, 30)).columns
        # Horizontal padding (2), scrollbar (1) and the bullet column (2).
        return max(24, width - 5)

    def context_percent(self) -> int | None:
        if not self.config.context_window:
            return None
        try:
            used = int(self.config.estimate_tokens(self.config.messages))
        except Exception:
            return None
        return max(0, min(100, round(used * 100 / self.config.context_window)))

    def compact_welcome(self) -> None:
        """Kept for callers of the previous layout; the header now scrolls away."""

    # ------------------------------------------------------------------
    # Footer, notices and the working line
    # ------------------------------------------------------------------
    def mode_hint(self) -> str:
        if self.input_widget().text.startswith("!"):
            return "[#f472b6]! for shell command[/]"
        if self.permission_mode == "acceptEdits":
            return "[#a78bfa]⏵⏵ accept edits on[/] [dim](shift+tab to cycle)[/]"
        if self.permission_mode == "autoApprove":
            return "[#fbbf24]⏵⏵ approvals off[/] [dim](shift+tab to cycle)[/]"
        if self.permission_mode == "plan":
            return "[#2dd4bf]⏸ plan mode on[/] [dim](shift+tab to cycle)[/]"
        return "[dim]? for shortcuts[/]"

    def refresh_footer(self) -> None:
        now = time.monotonic()
        if self.awaiting_permission and not self.permission_text_entry:
            count = len(self.request_choices(self.awaiting_permission))
            keys = f"↑/↓ or 1-{count}" if count <= 9 else "↑/↓"
            left = f"[dim]{keys} to choose · enter to confirm · esc to cancel[/]"
        elif self.awaiting_permission:
            left = "[dim]enter to send your answer · esc to go back[/]"
        elif self.history_search:
            left = "[#60a5fa]history search[/] [dim]type to filter · ↑/↓ · enter to use · esc to cancel[/]"
        elif self.notice_text and now < self.notice_until:
            left = self.notice_text
        else:
            self.notice_text = ""
            left = self.mode_hint()
        self.query_one("#footer-left", Static).update(left)
        percent = self.context_percent()
        right = escape_markup(self.config.runtime_model)
        if percent is not None:
            color = "yellow" if percent >= 80 else "dim"
            right += f" [dim]·[/] [{color}]{percent}% context used[/]"
        self.query_one("#footer-right", Static).update(f"[dim]{right}[/]")
        wrap = self.query_one("#prompt-wrap", Horizontal)
        bash = self.input_widget().text.startswith("!")
        wrap.set_class(bash, "mode-bash")
        wrap.set_class(not bash and self.permission_mode == "acceptEdits", "mode-acceptEdits")
        wrap.set_class(not bash and self.permission_mode == "autoApprove", "mode-autoApprove")
        wrap.set_class(not bash and self.permission_mode == "plan", "mode-plan")
        self.query_one("#prompt-glyph", Static).update("[#f472b6]>[/]" if bash else ">")

    def show_notice(self, text: str, seconds: float = 4.0) -> None:
        self.notice_text = text
        self.notice_until = time.monotonic() + seconds
        self.refresh_footer()

    def set_status(self, text: str) -> None:
        self.status_state = text
        spinner = self.query_one("#spinner", Static)
        if text == "THINKING":
            spinner.display = True
            self.animate_status()
            return
        spinner.display = False
        spinner.update("")
        if text == "ERROR":
            self.show_notice("[red]Error[/] [dim]use /status or /doctor for details[/]", 8.0)
        self.refresh_footer()

    def working_verb(self) -> str:
        if self.awaiting_permission:
            mode = self.awaiting_permission.get("mode")
            if mode == "question":
                return "Waiting for your answer"
            if mode == "plan":
                return "Waiting for plan review"
            return "Waiting for approval"
        running = [item for item in self.runtime_tools.values() if item.get("status") == "running"]
        if running:
            names = [str(item.get("name") or "tool") for item in running]
            verb = tool_activity(names[0])
            if len(names) > 1:
                verb += f" +{len(names) - 1}"
            return verb
        for key in ("ocr", "steering", "provider", "assistant"):
            value = self.runtime_live.get(key)
            if value:
                return value
        return "Thinking"

    def animate_status(self) -> None:
        now = time.monotonic()
        if self.notice_text and now >= self.notice_until:
            self.refresh_footer()
        if self.status_state != "THINKING":
            return
        self.spinner_index += 1
        frame = SPINNER_FRAMES[self.spinner_index % len(SPINNER_FRAMES)]
        details = [format_elapsed(now - self.turn_started_at)]
        if self.turn_token_estimate:
            details.append(f"↑ {format_count(self.turn_token_estimate)} tokens")
        if self.runtime_assistant_chars:
            details.append(f"↓ {format_count(max(1, self.runtime_assistant_chars // 4))} tokens")
        stall_seconds = int(os.environ.get("ANVIL_CODE_TUI_STALL_SECONDS") or self.config.stall_seconds or 30)
        idle = now - self.runtime_last_event_at
        if idle >= stall_seconds and not self.awaiting_permission:
            details.append(f"no update for {int(idle)}s")
        details.append("esc to interrupt")
        self.query_one("#spinner", Static).update(
            f"[#60a5fa]{frame} {escape_markup(self.working_verb())}…[/] [dim]({' · '.join(details)})[/]"
        )
        # Running tools blink so a long command is visibly alive.
        bright = (self.spinner_index // 5) % 2 == 0
        for key, item in self.runtime_tools.items():
            if item.get("status") != "running":
                continue
            row = self.runtime_rows.get(key)
            if isinstance(row, ToolStatusRow):
                row.update_state(self.tool_summary(item, "white" if bright else "#4b5563"))

    def action_escape(self) -> bool:
        if self.history_search:
            self.end_history_search()
            return True
        if self.shortcuts_visible or self.menu_items:
            self.close_menu()
            return True
        if self.awaiting_permission:
            if self.permission_text_entry:
                self.end_permission_text_entry()
                return True
            if self.awaiting_permission.get("mode"):
                # Closing a question or a plan review answers "no"; the
                # turn itself keeps running.
                self.resolve_permission_request("deny")
                return True
            if not self.interrupt_turn():
                self.resolve_permission_request("deny")
            return True
        if self.interrupt_turn():
            return True
        editor = self.input_widget()
        if editor.text:
            now = time.monotonic()
            if now - self.last_escape_at <= DOUBLE_PRESS_SECONDS:
                self.last_escape_at = 0.0
                self.remember_prompt(editor.text, persist=False)
                self.set_input_text("")
                self.show_notice("[dim]Input cleared · ↑ to restore[/]", 2.5)
            else:
                self.last_escape_at = now
                self.show_notice("[dim]Esc again to clear[/]", DOUBLE_PRESS_SECONDS)
        elif self.turn_marks:
            now = time.monotonic()
            if now - self.last_rewind_escape_at <= DOUBLE_PRESS_SECONDS:
                self.last_rewind_escape_at = 0.0
                self.open_rewind_picker()
            else:
                self.last_rewind_escape_at = now
                self.show_notice("[dim]Esc again to rewind to an earlier message[/]", DOUBLE_PRESS_SECONDS)
        return True

    def action_ctrl_c(self) -> bool:
        editor = self.input_widget()
        if editor.text and not self.awaiting_permission:
            self.remember_prompt(editor.text, persist=False)
            self.set_input_text("")
            self.last_ctrl_c_at = 0.0
            return True
        if self.interrupt_turn():
            self.last_ctrl_c_at = 0.0
            return True
        now = time.monotonic()
        if now - self.last_ctrl_c_at <= DOUBLE_PRESS_SECONDS:
            self.exit()
            return True
        self.last_ctrl_c_at = now
        self.show_notice("[dim]Press Ctrl+C again to exit[/]", DOUBLE_PRESS_SECONDS)
        return True

    def action_ctrl_d(self) -> bool:
        now = time.monotonic()
        if now - self.last_ctrl_d_at <= DOUBLE_PRESS_SECONDS:
            self.exit()
            return True
        self.last_ctrl_d_at = now
        self.show_notice("[dim]Press Ctrl+D again to exit[/]", DOUBLE_PRESS_SECONDS)
        return True

    def action_cycle_mode(self) -> bool:
        if self.awaiting_permission:
            return True
        index = PERMISSION_MODES.index(self.permission_mode)
        self.permission_mode = PERMISSION_MODES[(index + 1) % len(PERMISSION_MODES)]
        self.notice_text = ""
        self.refresh_footer()
        if self.turn_controller.is_active() and self.permission_mode != self.turn_permission_mode:
            self.show_notice("[dim]Mode applies from the next message[/]", 2.5)
        return True

    def action_toggle_shortcuts(self) -> bool:
        if self.shortcuts_visible:
            self.close_menu()
            return True
        self.close_menu()
        self.shortcuts_visible = True
        menu = self.query_one("#menu", Static)
        menu.update(f"[dim]{escape_markup(shortcuts_text())}[/]")
        menu.display = True
        return True

    def on_unmount(self) -> None:
        request = self.awaiting_permission
        if request:
            request["result"] = (False, "application closed")
            done = request.get("done")
            if isinstance(done, threading.Event):
                done.set()
        turn_id = self.active_model_turn_id
        if turn_id:
            self.turn_controller.request_interrupt(turn_id)

    def on_resize(self, _event: events.Resize) -> None:
        self.call_after_refresh(self.resize_prompt_editor, self.input_widget())
        if self.awaiting_permission:
            self.render_permission_card(self.awaiting_permission)


