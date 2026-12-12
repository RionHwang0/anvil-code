"""Reusable Textual widgets for the Anvil Code terminal UI."""
from __future__ import annotations

import asyncio

from anvil_code.tui_format import escape_markup
from textual import events
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Static, TextArea


NEWLINE_KEYS = {"shift+enter", "alt+enter", "ctrl+j"}
SUBMIT_KEYS = {"enter", "return", "ctrl+m"}


class PromptTextArea(TextArea):
    """Multi-line prompt editor with explicit submit semantics.

    Editing keys stay with the text area. Keys that drive the conversation
    (submit, history, menus, modes, interrupt, exit) are handed to the app.
    """

    class Submitted(Message):
        def __init__(self, text_area: "PromptTextArea", value: str) -> None:
            super().__init__()
            self.text_area = text_area
            self.value = value

    def _app_handles(self, name: str, *args) -> bool:
        handler = getattr(self.app, name, None)
        if handler is None:
            return False
        return bool(handler(*args))

    async def _on_key(self, event: events.Key) -> None:
        key = event.key.lower()
        character = event.character or ""

        def consume() -> None:
            event.stop()
            event.prevent_default()

        if getattr(self.app, "awaiting_permission", None) and not getattr(self.app, "permission_text_entry", False):
            consume()
            self._app_handles("prompt_permission_key", key)
            return
        if key in NEWLINE_KEYS:
            consume()
            self.insert("\n")
            return
        if key in SUBMIT_KEYS or (character in {"\r", "\n"} and key not in NEWLINE_KEYS):
            consume()
            if self._app_handles("prompt_menu_accept", True):
                return
            await asyncio.sleep(0)
            row, column = self.cursor_location
            lines = self.text.split("\n")
            if 0 <= row < len(lines) and column > 0 and lines[row][column - 1] == "\\":
                self.replace("\n", (row, column - 1), (row, column), maintain_selection_offset=False)
                return
            self.post_message(self.Submitted(self, self.text))
            return
        if key == "tab":
            consume()
            self._app_handles("prompt_menu_accept", False)
            return
        if key == "shift+tab":
            consume()
            self._app_handles("action_cycle_mode")
            return
        if key == "escape":
            consume()
            self._app_handles("action_escape")
            return
        if key == "ctrl+c":
            consume()
            self._app_handles("action_ctrl_c")
            return
        if key == "ctrl+d" and not self.text:
            consume()
            self._app_handles("action_ctrl_d")
            return
        if key == "ctrl+o":
            consume()
            self._app_handles("action_toggle_details")
            return
        if key == "ctrl+y":
            consume()
            self._app_handles("action_copy_last_response")
            return
        if key == "ctrl+r":
            consume()
            self._app_handles("action_history_search")
            return
        if key in {"up", "down"}:
            delta = -1 if key == "up" else 1
            if self._app_handles("prompt_menu_move", delta):
                consume()
                return
            row, _column = self.cursor_location
            last_row = self.document.line_count - 1
            at_edge = row == 0 if key == "up" else row >= last_row
            if at_edge and self._app_handles("prompt_history_move", delta):
                consume()
                return
        if character == "?" and not self.text:
            consume()
            self._app_handles("action_toggle_shortcuts")
            return
        await super()._on_key(event)


    async def _on_paste(self, event: events.Paste) -> None:
        """Let the app fold a large paste into a short placeholder."""
        handler = getattr(self.app, "prompt_paste", None)
        replacement = handler(event.text) if handler else None
        if replacement is None:
            return  # the text area's own handler runs next and inserts the text
        event.stop()
        event.prevent_default()
        if replacement:
            self.insert(replacement)


class PermissionCard(Vertical, can_focus=True):
    """Approval prompt shown in place of the input while a tool waits.

    The details (diff, plan, command) scroll; the question and the answers
    stay below them, so they are on screen however long the details are.
    """

    def compose(self):
        with VerticalScroll(id="permission-body", can_focus=False):
            yield Static("", id="permission-body-text", markup=True)
        yield Static("", id="permission-choices", markup=True)

    def body(self) -> VerticalScroll:
        return self.query_one("#permission-body", VerticalScroll)

    def set_content(self, body: str, choices: str, body_max_height: int) -> None:
        scroll = self.body()
        scroll.display = bool(body)
        scroll.styles.max_height = max(1, body_max_height)
        self.query_one("#permission-body-text", Static).update(body)
        self.query_one("#permission-choices", Static).update(choices)

    def on_key(self, event) -> None:
        app = self.app
        if not getattr(app, "awaiting_permission", None):
            return
        if app.prompt_permission_key(event.key.lower()):
            event.stop()
            event.prevent_default()


class ToolStatusRow(Static):
    """One tool call: a status line, a one-line result, details on demand."""

    def __init__(self, summary: str, detail: str = "", result: str = "", **kwargs) -> None:
        self.summary = summary
        self.detail = detail.strip()
        self.result = result
        self.body = ""
        self.expanded = False
        super().__init__(self.render_content(), markup=True, **kwargs)

    def render_content(self) -> str:
        if self.expanded and self.detail:
            lines = self.detail.splitlines() or [""]
            body = "\n".join(
                ("  [dim]⎿[/]  " if index == 0 else "     ") + f"[dim]{escape_markup(line)}[/]"
                for index, line in enumerate(lines)
            )
            return f"{self.summary}\n{body}"
        if self.result:
            text = f"{self.summary}\n  [dim]⎿[/]  {self.result}"
            return f"{text}\n{self.body}" if self.body else text
        return self.summary

    def update_state(
        self,
        summary: str,
        detail: str = "",
        result: str | None = None,
        body: str | None = None,
    ) -> None:
        self.summary = summary
        if detail.strip():
            self.detail = detail.strip()
        if result is not None:
            self.result = result
        if body is not None:
            self.body = body
        self.update(self.render_content())

    def set_expanded(self, expanded: bool) -> None:
        if self.expanded != expanded:
            self.expanded = expanded
            self.update(self.render_content())

    def toggle(self) -> None:
        if self.detail:
            self.set_expanded(not self.expanded)

    def on_click(self, event) -> None:
        self.toggle()
        event.stop()
