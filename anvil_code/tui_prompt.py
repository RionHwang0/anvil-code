"""The input box: history, pasted text and images, the command and file menu."""
from __future__ import annotations

import os
import shlex
import threading
import time
from anvil_code.image_input import pasted_image_paths
from anvil_code.runtime_logging import logger
from anvil_code.tui_format import (
    escape_markup,
    display_width,
    match_commands,
    parse_command_catalog,
)
from textual import events
from textual.widgets import Static, TextArea
from anvil_code.tui_widgets import PromptTextArea
from anvil_code.tui import (
    HISTORY_LIMIT,
    append_prompt_history,
)
from anvil_code.tui_render import (
    is_probable_image_path_text,
    is_pure_image_paste_text,
)


class PromptInput:
    """The input box: history, pasted text and images, the command and file menu. Part of the screen class in tui_app."""

    # ------------------------------------------------------------------
    # Large pastes and history search
    # ------------------------------------------------------------------
    def prompt_paste(self, text: str) -> str | None:
        """Decide what a paste puts in the prompt. None means: insert as is."""
        if is_pure_image_paste_text(text) and self.attach_pasted_images(text):
            return ""
        lines = text.count("\n") + 1
        if len(text) < 1_000 and lines <= 12:
            return None
        token = f"[Pasted text #{len(self.pasted_blocks) + 1} +{lines} lines]"
        self.pasted_blocks[token] = text
        return token

    def expand_pasted(self, text: str) -> str:
        for token, content in self.pasted_blocks.items():
            if token in text:
                text = text.replace(token, content)
        return text

    def action_history_search(self) -> bool:
        if self.awaiting_permission or not self.history:
            return True
        self.history_search = True
        self.notice_text = ""
        self.query_one("#footer-left", Static).update(
            "[#60a5fa]history search[/] [dim]type to filter · ↑/↓ · enter to use · esc to cancel[/]"
        )
        self.update_menu_for_input()
        return True

    def end_history_search(self) -> None:
        self.history_search = False
        self.history_matches = []
        self.close_menu()
        self.refresh_footer()

    # ------------------------------------------------------------------
    # Prompt history
    # ------------------------------------------------------------------
    def set_input_text(self, text: str) -> None:
        editor = self.input_widget()
        editor.load_text(text)
        lines = text.split("\n")
        editor.cursor_location = (len(lines) - 1, len(lines[-1]))
        self.resize_prompt_editor(editor)
        editor.focus()

    def remember_prompt(self, text: str, persist: bool = True) -> None:
        cleaned = text.strip()
        self.history_index = None
        self.history_draft = ""
        if not cleaned or (self.history and self.history[-1] == cleaned):
            return
        self.history.append(cleaned)
        del self.history[:-HISTORY_LIMIT]
        if persist and self.history_path is not None:
            append_prompt_history(self.history_path, cleaned)

    def prompt_history_move(self, delta: int) -> bool:
        if not self.history:
            return False
        editor = self.input_widget()
        if self.history_index is None:
            if delta > 0:
                return False
            self.history_draft = editor.text
            index = len(self.history) - 1
        else:
            index = self.history_index + delta
        if index < 0:
            return True
        if index >= len(self.history):
            self.history_index = None
            self.set_input_text(self.history_draft)
            return True
        self.history_index = index
        self.menu_suppressed_text = self.history[index]
        self.set_input_text(self.history[index])
        return True

    # ------------------------------------------------------------------
    # Command and file menus
    # ------------------------------------------------------------------
    def commands(self) -> list[tuple[str, str]]:
        if self.command_catalog is None:
            catalog: list[tuple[str, str]] = []
            try:
                help_text = str(self.config.command_text("/help").get("text") or "")
                described = str(self.config.command_text("/shortcuts").get("text") or "")
                catalog = parse_command_catalog(help_text, described)
            except Exception:
                logger.debug("Failed to build the command menu", exc_info=True)
            if catalog:
                for name, description in (
                    ("/resume", "pick a saved session to continue"),
                    ("/rewind", "go back to before an earlier message"),
                    ("/clear", "clear the conversation"),
                    ("/copy", "copy the last response"),
                    ("/copy-all", "copy the whole transcript"),
                    ("/exit", "exit"),
                ):
                    if all(existing != name for existing, _ in catalog):
                        catalog.append((name, description))
                    else:
                        catalog = [
                            (existing, text or (description if existing == name else text))
                            for existing, text in catalog
                        ]
            self.command_catalog = catalog
        return self.command_catalog

    def close_menu(self) -> None:
        self.menu_kind = ""
        self.menu_items = []
        self.menu_index = 0
        self.menu_request += 1
        self.shortcuts_visible = False
        menu = self.query_one("#menu", Static)
        menu.update("")
        menu.display = False

    def show_menu(self, kind: str, items: list[tuple[str, str]]) -> None:
        if not items:
            self.close_menu()
            return
        self.shortcuts_visible = False
        self.menu_kind = kind
        self.menu_items = items
        self.menu_index = min(self.menu_index, len(items) - 1)
        self.render_menu()

    def render_menu(self) -> None:
        width = max(display_width(name) for name, _ in self.menu_items) + 2
        rows = []
        for index, (name, description) in enumerate(self.menu_items):
            padded = escape_markup(name) + " " * max(1, width - display_width(name))
            description_text = escape_markup(description[:80])
            if index == self.menu_index:
                rows.append(f"[#60a5fa]{padded}{description_text}[/]")
            else:
                rows.append(f"[dim]{padded}{description_text}[/]")
        menu = self.query_one("#menu", Static)
        menu.update("\n".join(rows))
        menu.display = True

    def prompt_menu_move(self, delta: int) -> bool:
        if not self.menu_items:
            return False
        self.menu_index = (self.menu_index + delta) % len(self.menu_items)
        self.render_menu()
        return True

    def file_token(self) -> tuple[int, int, str] | None:
        """Return (row, start column, query) for an ``@path`` under the cursor."""
        editor = self.input_widget()
        row, column = editor.cursor_location
        lines = editor.text.split("\n")
        if not 0 <= row < len(lines):
            return None
        before = lines[row][:column]
        start = before.rfind("@")
        if start < 0 or (start > 0 and not before[start - 1].isspace()):
            return None
        query = before[start + 1:]
        if any(char.isspace() for char in query):
            return None
        return row, start, query

    def prompt_menu_accept(self, submit: bool) -> bool:
        """Apply the highlighted menu entry. Returns True when the key was used."""
        if self.history_search:
            chosen = self.history_matches[self.menu_index] if self.history_matches else ""
            self.end_history_search()
            if chosen:
                self.menu_suppressed_text = chosen
                self.set_input_text(chosen)
            return True
        if not self.menu_items:
            return False
        name, _description = self.menu_items[self.menu_index]
        editor = self.input_widget()
        if self.menu_kind == "command":
            typed = editor.text.strip()
            self.close_menu()
            if submit:
                if typed == name or all(item[0] != typed for item in self.commands()):
                    editor.load_text(name)
                editor.post_message(PromptTextArea.Submitted(editor, editor.text))
            else:
                self.set_input_text(name + " ")
                self.close_menu()
            return True
        if self.menu_kind == "file":
            token = self.file_token()
            self.close_menu()
            if token is None:
                return False
            row, start, query = token
            editor.replace(
                f"@{name} ",
                (row, start),
                (row, start + 1 + len(query)),
                maintain_selection_offset=False,
            )
            self.close_menu()
            return True
        return False

    def request_file_menu(self, query: str) -> None:
        if self.config.ui_action is None:
            return
        self.menu_request += 1
        request_id = self.menu_request

        def search() -> None:
            try:
                found = list(self.config.ui_action("files", {"query": query}).get("files") or [])
            except Exception:
                logger.debug("File search for the @ menu failed", exc_info=True)
                return
            found.sort(key=lambda item: (len(item), item))
            items = [(str(item), "") for item in found[:8]]
            try:
                self.call_from_thread(self.apply_file_menu, request_id, items)
            except Exception:
                logger.debug("File menu update dropped", exc_info=True)

        threading.Thread(target=search, name="anvil-code-file-menu", daemon=True).start()

    def apply_file_menu(self, request_id: int, items: list[tuple[str, str]]) -> None:
        if request_id != self.menu_request or self.file_token() is None:
            return
        self.menu_index = 0
        self.show_menu("file", items)

    def update_menu_for_input(self) -> None:
        editor = self.input_widget()
        text = editor.text
        if self.awaiting_permission:
            self.close_menu()
            return
        if self.history_search:
            needle = text.strip().lower()
            matches: list[str] = []
            for entry in reversed(self.history):
                if needle in entry.lower() and entry not in matches:
                    matches.append(entry)
                if len(matches) >= 8:
                    break
            self.history_matches = matches
            self.menu_index = 0
            if matches:
                self.show_menu("history", [(" ".join(entry.split())[:100], "") for entry in matches])
            else:
                self.menu_kind = ""
                self.menu_items = []
                menu = self.query_one("#menu", Static)
                menu.update("[dim]no matching history[/]")
                menu.display = True
            return
        if self.menu_suppressed_text is not None:
            # Recalled history is shown as it was; menus return on the next edit.
            if text == self.menu_suppressed_text:
                self.close_menu()
                return
            self.menu_suppressed_text = None
        if text.startswith("/") and "\n" not in text and not any(char.isspace() for char in text):
            self.menu_index = 0
            self.show_menu("command", match_commands(self.commands(), text))
            return
        token = self.file_token()
        if token is not None and not text.startswith("!"):
            self.request_file_menu(token[2])
            return
        if self.menu_items or self.shortcuts_visible:
            self.close_menu()

    def attach_pasted_images(self, text: str) -> bool:
        paths = pasted_image_paths(text, os.getcwd())
        if not paths:
            return False
        paste_key = "\n".join(paths)
        now = time.monotonic()
        if paste_key == self.last_image_paste_key and now - self.last_image_paste_time < 1.0:
            return True
        self.last_image_paste_key = paste_key
        self.last_image_paste_time = now
        attached = 0
        for path in paths:
            result = self.config.command_text(f"/attach {shlex.quote(path)}")
            message = str(result.get("text") or "").strip()
            if message:
                self.append_note(escape_markup(message), message)
            attached += 1
        noun = "image" if attached == 1 else "images"
        self.show_notice(f"[#60a5fa]Attached {attached} {noun}[/] [dim]add instructions and press Enter[/]")
        return True

    def on_paste(self, event: events.Paste) -> None:
        if is_pure_image_paste_text(event.text) and self.attach_pasted_images(event.text):
            event.prevent_default()
            event.stop()
            self.input_widget().load_text("")

    # ------------------------------------------------------------------
    # Prompt editor
    # ------------------------------------------------------------------
    def resize_prompt_editor(self, editor: PromptTextArea) -> None:
        visual_lines = max(1, int(getattr(editor.wrapped_document, "height", 1)))
        editor.styles.height = min(10, visual_lines)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "input":
            return
        editor = event.text_area
        self.resize_prompt_editor(editor)
        # An IME commit may reach ``text`` one tick after Changed; size and
        # menus are reconciled again once the document has settled.
        self.set_timer(0.05, lambda: self.resize_prompt_editor(editor))
        value = editor.text.strip()
        if value and ("\n" in value or is_probable_image_path_text(value)) and is_pure_image_paste_text(value):
            if self.attach_pasted_images(value):
                editor.load_text("")
                return
        self.update_menu_for_input()
        self.refresh_footer()
