"""Choosing a session, a model, or a point to rewind to."""
from __future__ import annotations

import threading
from typing import Any
from anvil_code.runtime_logging import logger
from anvil_code.tui_format import (
    escape_markup,
)


class PickerScreens:
    """Choosing a session, a model, or a point to rewind to. Part of the screen class in tui_app."""

    # ------------------------------------------------------------------
    # Pickers: sessions, models, rewind
    # ------------------------------------------------------------------
    def open_select(self, title: str, options: list[dict[str, Any]], on_choice) -> bool:
        """Show a list in the prompt's place and call ``on_choice(value)``."""
        if self.awaiting_permission or not options:
            return False
        request = {"mode": "select", "title": title, "options": options, "on_choice": on_choice}
        self.show_permission_request(request)
        return True

    def open_session_picker(self) -> None:
        if self.turn_controller.is_active() or self.config.ui_action is None:
            self.show_notice("[yellow]Finish or interrupt the current work first[/]")
            return
        try:
            sessions = list(self.config.ui_action("sessions", {}).get("sessions") or [])
        except Exception as exc:
            self.append_note(f"[red]{escape_markup(self.config.format_error(exc))}[/]")
            return
        options = [
            {"label": str(item.get("id")), "detail": " ".join(str(item.get("preview") or "").split())[:100], "value": str(item.get("id"))}
            for item in reversed(sessions)
        ][:40]
        if not self.open_select("Resume a session", options, self.resume_session):
            self.show_notice("[dim]No other saved sessions[/]")

    def resume_session(self, session_id: str) -> None:
        try:
            result = self.config.ui_action("resume", {"id": session_id})
        except Exception as exc:
            self.append_note(f"[red]{escape_markup(self.config.format_error(exc))}[/]")
            return
        self.config.session_id = str(result.get("session_id") or session_id)
        self.turn_marks.clear()
        self.action_clear_log()
        self.show_conversation_tail("Resumed session")
        self.refresh_footer()

    def open_model_picker(self) -> None:
        if self.config.ui_action is None:
            return
        self.show_notice("[dim]Loading models…[/]", 10)

        def fetch() -> None:
            try:
                payload = self.config.ui_action("models", {})
            except Exception:
                payload = {"models": [self.config.runtime_model]}
            self.call_from_thread(self.show_model_picker, payload)

        threading.Thread(target=fetch, name="anvil-code-models", daemon=True).start()

    def show_model_picker(self, payload: dict[str, Any]) -> None:
        self.notice_text = ""
        self.refresh_footer()
        servers = payload.get("servers") or {}
        options = [
            {
                "label": name,
                "detail": " · ".join(
                    part for part in ("current" if name == self.config.runtime_model else "", str(servers.get(name) or "")) if part
                ),
                "value": name,
            }
            for name in payload.get("models") or []
        ]
        self.open_select("Choose a model", options, self.set_model)

    def set_model(self, name: str) -> None:
        try:
            result = self.config.ui_action("set_model", {"model": name})
        except Exception as exc:
            self.append_note(f"[red]{escape_markup(self.config.format_error(exc))}[/]")
            return
        self.config.runtime_model = str(result.get("model") or name)
        self.config.system_prompt = str(result.get("system_prompt") or self.config.system_prompt)
        self.config.context_window = int(result.get("context_window") or self.config.context_window)
        self.config.threshold = int(result.get("threshold") or self.config.threshold)
        note = ""
        if result.get("overridden_by"):
            note = f" · next start still uses {result['overridden_by']} from the environment"
        elif result.get("saved"):
            note = " · saved for next time"
        self.append_note(
            f"Model set to [bold]{escape_markup(self.config.runtime_model)}[/][dim]{escape_markup(note)}[/]",
            f"Model set to {self.config.runtime_model}{note}",
        )
        self.refresh_footer()

    def open_rewind_picker(self) -> None:
        if self.turn_controller.is_active():
            self.show_notice("[yellow]Interrupt the current work before rewinding[/]")
            return
        options = [
            {
                "label": " ".join(str(mark["text"]).split())[:90],
                "detail": f"{len(self.turn_marks) - index - 1} message(s) after this",
                "value": index,
            }
            for index, mark in reversed(list(enumerate(self.turn_marks)))
        ]
        if not self.open_select("Rewind to before which message?", options, self.choose_rewind_scope):
            self.show_notice("[dim]Nothing to rewind to yet[/]")

    def choose_rewind_scope(self, index: int) -> None:
        options = [
            {"label": "Restore the conversation and the files", "value": (index, True, True)},
            {"label": "Restore the conversation only", "detail": "files stay as they are now", "value": (index, True, False)},
            {"label": "Restore the files only", "detail": "the conversation stays", "value": (index, False, True)},
        ]
        # Opened from a picker's callback: wait until that picker has closed.
        self.call_after_refresh(self.open_select, "What should be restored?", options, self.apply_rewind)

    def apply_rewind(self, choice: tuple[int, bool, bool]) -> None:
        index, restore_conversation, restore_files = choice
        if not 0 <= index < len(self.turn_marks):
            return
        mark = self.turn_marks[index]
        summary = []
        if restore_files and self.config.ui_action is not None:
            try:
                result = self.config.ui_action("rewind_files", {"since": mark["ts"]})
                summary.append(f"{int(result.get('restored') or 0)} file change(s) undone")
                for failure in list(result.get("failed") or [])[:3]:
                    self.append_note(f"[red]{escape_markup(str(failure))}[/]")
            except Exception as exc:
                self.append_note(f"[red]{escape_markup(self.config.format_error(exc))}[/]")
        if restore_conversation:
            del self.config.messages[int(mark["message_index"]):]
            del self.turn_marks[index:]
            try:
                self.config.save_session(self.config.session_id, self.config.messages)
            except Exception:
                logger.debug("Failed to save the session after a rewind", exc_info=True)
            self.action_clear_log()
            self.show_conversation_tail("Rewound")
            self.set_input_text(str(mark["text"]))
            summary.append("conversation restored; the message is back in the prompt")
        self.append_note(escape_markup("Rewind: " + (" · ".join(summary) or "nothing changed")))
        self.refresh_footer()
