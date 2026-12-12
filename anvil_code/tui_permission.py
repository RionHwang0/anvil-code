"""Asking the user: approvals, questions and plan confirmation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from anvil_code.runtime_logging import logger
from anvil_code.repl_modes import accepts_workspace_edit
from anvil_code.tools.bash_analysis import bash_prefix_rule
from anvil_code.tui_format import (
    escape_markup,
    permission_title,
    display_path,
    truncate_middle_path,
)
from rich.console import Console
from rich.text import Text
from textual.containers import Horizontal
from textual.widgets import Static
from anvil_code.app.permission_gate import PERSON_ONLY_PATTERN
from anvil_code.tui_widgets import PermissionCard
from anvil_code.tui import (
    UI_REQUEST_PLAN,
    UI_REQUEST_QUESTION,
)
from anvil_code.tui_render import (
    render_markdown,
    render_permission_preview,
    dashed_rule,
    permission_question,
)


class PermissionPanel:
    """Asking the user: approvals, questions and plan confirmation. Part of the screen class in tui_app."""

    # ------------------------------------------------------------------
    # Permission prompt
    # ------------------------------------------------------------------
    def preview_for_display(self, preview: str | None, max_chars: int = 4_000) -> str:
        text = str(preview or "")
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...permission preview truncated..."

    def request_choices(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """The numbered answers for a prompt, each with the result it returns."""
        mode = request.get("mode")
        if mode == "select":
            return [
                {"label": option["label"], "detail": option.get("detail", ""), "result": (True, str(index))}
                for index, option in enumerate(request.get("options", []))
            ]
        if mode == "question":
            choices = [
                {"label": option["label"], "detail": option.get("description", ""), "result": (True, option["label"])}
                for option in request.get("options", [])
            ]
            choices.append({"label": "Type something else", "free_text": True})
            return choices
        if mode == "plan":
            return [
                {"label": "Yes, and auto-accept edits", "result": (True, "acceptEdits")},
                {"label": "Yes, and approve each edit", "result": (True, "default")},
                {"label": f"No, keep planning and tell {self.config.app_name} what to change", "free_text": True},
            ]
        always = "Yes, and don't ask again for this matching action"
        always_result = (True, "always")
        if str(request.get("kind") or "") == "bash":
            rule = bash_prefix_rule(str(request.get("subject") or ""))
            if rule:
                # One approval covers the tool, whatever its arguments.
                always = f"Yes, and don't ask again for: {rule}"
                always_result = (True, f"always:{rule}")
            else:
                always = "Yes, and don't ask again for this exact command"
        return [
            {"label": "Yes", "result": (True, "once")},
            {"label": always, "result": always_result},
            {"label": f"No, and tell {self.config.app_name} what to do differently (esc)", "result": (False, "denied")},
        ]

    def request_dismiss_result(self, request: dict[str, Any]) -> tuple[bool, str]:
        mode = request.get("mode")
        if mode in {"question", "select"}:
            return False, "dismissed"
        if mode == "plan":
            return False, "rejected"
        return False, "denied"

    def permission_card_text(self, request: dict[str, Any], selected_index: int) -> tuple[str, str]:
        body, choices, plain = self.permission_card_parts(request, selected_index)
        return "\n".join(part for part in (body, choices) if part), plain

    def permission_card_parts(self, request: dict[str, Any], selected_index: int) -> tuple[str, str, str]:
        """(details that may scroll, question and answers that stay visible, plain text)."""
        mode = request.get("mode")
        lines: list[str] = []
        plain_lines: list[str] = []
        pinned_from: int | None = None
        if mode == "select":
            title = str(request.get("title") or "Choose")
            lines.append(f"[bold #60a5fa]{escape_markup(title)}[/]")
            plain_lines.append(title)
        elif mode == "question":
            question = str(request.get("question") or "")
            lines.append(f"[bold #60a5fa]Question[/]\n[bold]{escape_markup(question)}[/]")
            plain_lines.append(f"Question: {question}")
        elif mode == "plan":
            plan = str(request.get("plan") or "")
            lines.append("[bold #60a5fa]Plan ready for approval[/]")
            lines.append(escape_markup(plan))
            lines.append(dashed_rule())
            pinned_from = len(lines)
            lines.append("[bold]Do you want to proceed with this plan?[/]")
            plain_lines.extend(["Plan ready for approval", plan, "Do you want to proceed with this plan?"])
        else:
            kind = str(request.get("kind") or "")
            subject = str(request.get("subject") or "")
            pattern = str(request.get("pattern") or "")
            preview = self.preview_for_display(request.get("preview"))
            preview_lines = preview.splitlines()
            preview_expanded = bool(request.get("preview_expanded"))
            hidden_preview_lines = 0
            if len(preview_lines) > 14 and not preview_expanded:
                hidden_preview_lines = len(preview_lines) - 10
                preview = "\n".join([
                    *preview_lines[:7],
                    f"... {hidden_preview_lines} lines hidden ...",
                    *preview_lines[-3:],
                ])
            title = permission_title(kind, subject)
            question = permission_question(kind, subject)
            lines.append(f"[bold #60a5fa]{escape_markup(title)}[/]")
            plain_lines.append(f"Permission request: {title}")
            if kind.strip().lower() in {"bash", "shell", "command"}:
                command = subject if len(subject) <= 1_500 else subject[:1_500] + " …"
                lines.append("\n".join(f"  {escape_markup(line)}" for line in command.splitlines() or [""]))
                plain_lines.append(command)
            else:
                short_subject = truncate_middle_path(display_path(subject), 86)
                lines.append(f"[dim]{escape_markup(short_subject)}[/]")
                plain_lines.append(short_subject)
            if pattern and pattern != "*":
                lines.append(f"[dim]rule: {escape_markup(pattern)}[/]")
                plain_lines.append(f"rule: {pattern}")
            if preview:
                lines.extend([
                    dashed_rule("Proposed change"),
                    render_permission_preview(preview),
                    dashed_rule(),
                ])
                plain_lines.extend(["--- Proposed change ---", preview, "-" * 72])
                if hidden_preview_lines:
                    lines.append(f"[dim]Press d to show {hidden_preview_lines} hidden lines.[/]")
                    plain_lines.append(f"Press d to show {hidden_preview_lines} hidden lines.")
                elif len(preview_lines) > 14:
                    lines.append("[dim]Press d to collapse the diff.[/]")
                    plain_lines.append("Press d to collapse the diff.")
            pinned_from = len(lines)
            lines.append(f"[bold]{escape_markup(question)}[/]")
            plain_lines.append(question)
            if question != "Do you want to proceed?":
                plain_lines.append("Do you want to proceed?")
        if pinned_from is None:
            pinned_from = len(lines)

        def parts() -> tuple[str, str, str]:
            return "\n".join(lines[:pinned_from]), "\n".join(lines[pinned_from:]), "\n".join(plain_lines)

        if request.get("awaiting_text"):
            lines.append("[dim]Type your answer below and press Enter · esc to go back[/]")
            plain_lines.append("Type your answer below and press Enter.")
            return parts()
        choices = self.request_choices(request)
        # Long lists show a window around the highlighted entry.
        window = 10
        first = 0
        if len(choices) > window:
            first = max(0, min(selected_index - window // 2, len(choices) - window))
            if first:
                lines.append(f"[dim]  ↑ {first} more[/]")
        for index, choice in list(enumerate(choices))[first:first + window]:
            numbered = f"{index + 1}. {choice['label']}"
            detail = str(choice.get("detail") or "")
            if index == selected_index:
                lines.append(f"[#60a5fa]❯ {escape_markup(numbered)}[/]")
                plain_lines.append(f"> {numbered}")
            else:
                lines.append(f"  {escape_markup(numbered)}")
                plain_lines.append(f"  {numbered}")
            if detail:
                lines.append(f"     [dim]{escape_markup(detail)}[/]")
                plain_lines.append(f"     {detail}")
        if len(choices) > first + window:
            lines.append(f"[dim]  ↓ {len(choices) - first - window} more[/]")
        return parts()

    def render_permission_card(self, request: dict[str, Any]) -> str:
        """Fill the card; the details get the height the answers leave over."""
        body, choices, _plain = self.permission_card_parts(request, self.permission_selected_index)
        inner_width = max(10, self.size.width - 4)
        choice_rows = len(Text.from_markup(choices).wrap(Console(width=inner_width), inner_width)) if choices else 0
        panel_rows = max(6, int(self.size.height * 0.8)) - 2
        self.query_one("#permission-panel", PermissionCard).set_content(body, choices, panel_rows - choice_rows)
        return "\n".join(part for part in (body, choices) if part)

    def scroll_permission_body(self, pages: int) -> None:
        body = self.query_one("#permission-panel", PermissionCard).body()
        if pages < 0:
            body.scroll_page_up(animate=False)
        else:
            body.scroll_page_down(animate=False)

    def show_permission_request(self, request: dict[str, Any]) -> None:
        self.close_menu()
        current = self.awaiting_permission
        if current and current.get("mode") == "select" and request.get("mode") != "select":
            # A request from the running work takes the place of a local picker.
            self.dismiss_permission_panel()
        self.awaiting_permission = request
        self.permission_text_entry = False
        request["preview_expanded"] = False
        request["awaiting_text"] = False
        self.permission_selected_index = 0
        text, plain = self.permission_card_text(request, self.permission_selected_index)
        if request.get("mode") != "select":
            self.transcript_store.append(text, plain)
            if time.monotonic() - self.turn_started_at >= 15:
                self.attention()
        panel = self.query_one("#permission-panel", PermissionCard)
        self.render_permission_card(request)
        panel.display = True
        panel.body().scroll_home(animate=False)
        self.query_one("#prompt-wrap", Horizontal).display = False
        count = len(self.request_choices(request))
        self.query_one("#footer-left", Static).update(
            f"[dim]↑/↓ or 1-{count} to choose · enter to confirm · pgup/pgdn to scroll · esc to cancel[/]"
        )
        panel.focus()
        self.call_after_refresh(self.transcript().scroll_end, animate=False)

    def refresh_permission_card(self) -> None:
        request = self.awaiting_permission
        if not request:
            return
        text = self.render_permission_card(request)
        if request.get("mode") != "select":
            self.transcript_store.replace_last_markup(text)

    def toggle_permission_preview(self) -> None:
        if not self.awaiting_permission:
            return
        self.awaiting_permission["preview_expanded"] = not bool(
            self.awaiting_permission.get("preview_expanded")
        )
        self.refresh_permission_card()

    def move_permission_selection(self, delta: int) -> None:
        request = self.awaiting_permission
        if not request:
            return
        count = len(self.request_choices(request))
        self.permission_selected_index = (self.permission_selected_index + delta) % count
        self.refresh_permission_card()

    def submit_permission_selection(self) -> None:
        self.choose_permission_option(self.permission_selected_index)

    def choose_permission_option(self, index: int) -> bool:
        request = self.awaiting_permission
        if not request:
            return False
        choices = self.request_choices(request)
        if not 0 <= index < len(choices):
            return False
        choice = choices[index]
        if choice.get("free_text"):
            self.begin_permission_text_entry()
            return True
        self.finish_permission_request(tuple(choice["result"]), str(choice["label"]))
        return True

    def begin_permission_text_entry(self) -> None:
        request = self.awaiting_permission
        if not request:
            return
        request["awaiting_text"] = True
        self.permission_text_entry = True
        self.refresh_permission_card()
        self.query_one("#prompt-wrap", Horizontal).display = True
        self.query_one("#footer-left", Static).update("[dim]enter to send your answer · esc to go back[/]")
        self.input_widget().focus()

    def end_permission_text_entry(self) -> None:
        request = self.awaiting_permission
        if not request:
            return
        request["awaiting_text"] = False
        self.permission_text_entry = False
        self.input_widget().load_text("")
        self.query_one("#prompt-wrap", Horizontal).display = False
        self.refresh_permission_card()
        self.query_one("#permission-panel", PermissionCard).focus()

    def submit_permission_text(self, text: str) -> None:
        request = self.awaiting_permission
        if not request or not text.strip():
            return
        answer = text.strip()
        if request.get("mode") == "plan":
            self.finish_permission_request((False, answer), f"No: {answer}")
        else:
            self.finish_permission_request((True, answer), answer)

    def prompt_permission_key(self, key: str) -> bool:
        """Handle one key while an approval or question prompt is open."""
        request = self.awaiting_permission
        if not request:
            return False
        count = len(self.request_choices(request))
        plain_permission = not request.get("mode")
        if key in {"down", "right", "j", "tab", "ctrl+n"}:
            self.move_permission_selection(1)
        elif key in {"up", "left", "k", "shift+tab", "ctrl+p"}:
            self.move_permission_selection(-1)
        elif key in {"enter", "return", "ctrl+m"}:
            self.submit_permission_selection()
        elif key.isdigit() and count <= 9 and 1 <= int(key) <= count:
            self.choose_permission_option(int(key) - 1)
        elif plain_permission and key == "y":
            self.resolve_permission_request("once")
        elif plain_permission and key == "a":
            self.resolve_permission_request("always")
        elif plain_permission and key == "n":
            self.resolve_permission_request("deny")
        elif key == "escape":
            self.action_escape()
        elif key == "ctrl+c":
            self.action_ctrl_c()
        elif plain_permission and key in {"d", "space", "ctrl+e"}:
            self.toggle_permission_preview()
        else:
            return False
        return True

    def request_permission(self, kind: str, subject: str, pattern: str, preview: str | None = None) -> tuple[bool, str]:
        """Ask the person at the terminal. Runs on the model worker thread."""
        done = threading.Event()
        request: dict[str, Any] = {
            "kind": kind,
            "subject": subject,
            "pattern": pattern,
            "preview": preview,
            "done": done,
            "result": (False, "denied"),
        }
        timeout_seconds = max(
            30,
            int(os.environ.get("ANVIL_CODE_PERMISSION_TIMEOUT_SECONDS") or 300),
        )
        if kind == UI_REQUEST_QUESTION:
            try:
                payload = json.loads(subject)
            except ValueError:
                payload = {}
            request.update({
                "mode": "question",
                "question": str(payload.get("question") or ""),
                "options": [item for item in payload.get("options") or [] if isinstance(item, dict) and item.get("label")],
                "result": (False, "dismissed"),
            })
            timeout_seconds = max(timeout_seconds, 1_800)
        elif kind == UI_REQUEST_PLAN:
            request.update({"mode": "plan", "plan": subject, "result": (False, "rejected")})
            timeout_seconds = max(timeout_seconds, 1_800)
        elif self.turn_permission_mode == "autoApprove" and pattern != PERSON_ONLY_PATTERN:
            return True, "once"  # approvals are off; a sign-off only a person may give is still asked
        elif self.turn_permission_mode == "acceptEdits" and accepts_workspace_edit(
            kind, subject, pattern, Path.cwd()
        ):
            return True, "once"
        # Sub-agents can run side by side; their requests are shown one at a time.
        with self.permission_request_lock:
            return self.await_permission_answer(request, done, timeout_seconds)

    def await_permission_answer(self, request: dict[str, Any], done: threading.Event, timeout_seconds: int) -> tuple[bool, str]:
        self.call_from_thread(self.show_permission_request, request)
        if not done.wait(timeout_seconds):
            request["result"] = (False, "permission timeout")
            try:
                self.call_from_thread(self.dismiss_permission_panel, request)
            except Exception:
                logger.debug("Failed to dismiss a timed out approval prompt", exc_info=True)
            return False, "permission timeout"
        result = request.get("result")
        if isinstance(result, tuple) and len(result) == 2:
            return bool(result[0]), str(result[1])
        return False, "denied"

    def dismiss_permission_panel(self, request: dict[str, Any] | None = None) -> None:
        if request is not None and self.awaiting_permission is not request:
            return
        self.awaiting_permission = None
        self.permission_text_entry = False
        self.permission_selected_index = 0
        panel = self.query_one("#permission-panel", PermissionCard)
        panel.display = False
        panel.set_content("", "", 1)
        self.query_one("#prompt-wrap", Horizontal).display = True
        self.input_widget().focus()
        self.refresh_footer()

    def finish_permission_request(self, result: tuple[bool, str], shown_answer: str) -> None:
        request = self.awaiting_permission
        if not request:
            return
        request["result"] = result
        done = request.get("done")
        mode = request.get("mode")
        self.dismiss_permission_panel()
        self.input_widget().load_text("")
        if mode == "select":
            if result[0]:
                options = request.get("options") or []
                index = int(result[1])
                if 0 <= index < len(options):
                    request["on_choice"](options[index].get("value"))
            return
        if mode == "question":
            question = str(request.get("question") or "")
            answer = shown_answer if result[0] else "(dismissed)"
            self.append_log(
                f"[#60a5fa]⏺[/] [bold]{escape_markup(question)}[/]\n  [dim]⎿[/]  {escape_markup(answer)}",
                plain=f"Question: {question}\nAnswer: {answer}",
            )
        elif mode == "plan":
            plan = str(request.get("plan") or "")
            verdict = "approved" if result[0] else "not approved"
            self.append_log(f"[#60a5fa]⏺[/] [bold]Plan {verdict}[/]", plain=f"Plan {verdict}\n{plan}")
            self.mount_transcript_widget(
                Static(render_markdown(plan, self.content_width(), False), classes="message assistant-message")
            )
            if not result[0] and result[1] != "rejected":
                self.append_note(escape_markup(result[1]), result[1])
            if result[0]:
                self.plan_followup_mode = result[1]
        else:
            if not result[0]:
                message = "Permission denied."
            elif result[1].startswith("always"):
                message = "Permission approved always."
            else:
                message = "Permission approved once."
            # The tool row reports the outcome on screen; keep the decision
            # in the copyable transcript without a second visible line.
            self.transcript_store.append(f"[dim]{message}[/]", message)
        if isinstance(done, threading.Event):
            done.set()

    def resolve_permission_request(self, raw: str) -> bool:
        request = self.awaiting_permission
        if not request:
            return False
        answer = raw.strip().lower()
        if answer == "deny":
            self.finish_permission_request(self.request_dismiss_result(request), "")
            return True
        if request.get("mode"):
            return False
        if answer == "once":
            self.finish_permission_request((True, "once"), "Yes")
            return True
        if answer == "always":
            self.finish_permission_request((True, "always"), "Always")
            return True
        return False
