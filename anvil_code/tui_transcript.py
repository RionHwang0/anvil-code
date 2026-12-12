"""The conversation area: adding entries, the answer being streamed, scrolling."""
from __future__ import annotations

import time
from typing import Any
from anvil_code.runtime_logging import logger
from anvil_code.terminal_io import (
    copy_with_system_clipboard,
)
from anvil_code.tui_format import (
    escape_markup,
    format_elapsed,
)
from rich.text import Text
from textual import events
from textual.containers import Horizontal
from textual.widgets import Static
from anvil_code.tui_widgets import ToolStatusRow
from anvil_code.tui_render import (
    render_markdown,
    open_fence_prefix,
    render_permission_preview,
)


class TranscriptView:
    """The conversation area: adding entries, the answer being streamed, scrolling. Part of the screen class in tui_app."""

    def show_conversation_tail(self, label: str) -> None:
        """After a resume or rewind, show where the conversation stands."""
        earlier = [
            m for m in self.config.messages
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"}
            and isinstance(m.get("content"), str) and m["content"].strip()
        ]
        if not earlier:
            return
        self.append_note(
            f"{escape_markup(label)} {escape_markup(self.config.session_id)} · {len(earlier)} earlier messages",
            f"{label} {self.config.session_id}",
        )
        for message in earlier[-4:]:
            content = message["content"].strip()
            if message.get("role") == "user":
                self.append_user_message(content[:2_000])
            else:
                self.mount_transcript_widget(Static(
                    render_markdown(content[:4_000], self.content_width(), True),
                    classes="message assistant-message",
                ))
                self.last_response_plain = content

    # ------------------------------------------------------------------
    # Transcript
    # ------------------------------------------------------------------
    def at_transcript_end(self) -> bool:
        transcript = self.transcript()
        try:
            return float(transcript.scroll_y) >= float(transcript.max_scroll_y) - 1.0
        except Exception:
            return True

    def is_following_output(self) -> bool:
        # Several entries can be mounted before the first one is laid out,
        # so "at the end" is remembered rather than measured each time. It
        # is switched off only when the user scrolls back.
        return self.auto_follow or self.at_transcript_end()

    def on_mouse_scroll_up(self, _event: events.MouseScrollUp) -> None:
        self.auto_follow = False

    def on_mouse_scroll_down(self, _event: events.MouseScrollDown) -> None:
        self.call_after_refresh(self.note_follow_state)

    def keep_inline_prompt_visible(self) -> None:
        if not self.is_inline:
            return
        prompt = self.query_one("#prompt-wrap", Horizontal)
        self.call_after_refresh(prompt.scroll_visible, False, force=True, immediate=True)

    def mount_transcript_widget(self, widget) -> None:
        transcript = self.transcript()
        follow_output = self.is_following_output()
        transcript.mount(widget)
        self.track_transcript_widget(widget)
        self.keep_inline_prompt_visible()
        if follow_output:
            self.call_after_refresh(transcript.scroll_end, animate=False)
            self.new_output_pending = False
        else:
            self.new_output_pending = True
            if not self.awaiting_permission:
                self.show_notice("[#60a5fa]New output ↓[/] [dim]pgdn to follow[/]")

    def append_log(
        self,
        text: str,
        plain: str | None = None,
        record: bool = True,
        classes: str | None = None,
    ):
        widget = Static(text, markup=True, classes=classes or "message system-message")
        self.mount_transcript_widget(widget)
        if record:
            self.transcript_store.append(text, text if plain is None else plain)
        return widget

    def append_user_message(self, text: str) -> None:
        self.auto_follow = True
        lines = text.split("\n")
        body = "\n".join(
            ("[dim]>[/] " if index == 0 else "  ") + escape_markup(line)
            for index, line in enumerate(lines)
        )
        self.append_log(body, plain=f"> {text}", classes="message user-message")

    def append_note(self, text: str, plain: str | None = None, record: bool = True):
        """A dim follow-up line hanging under the previous entry."""
        return self.append_log(
            f"  [dim]⎿[/]  {text}",
            plain=plain if plain is not None else text,
            record=record,
            classes="message note-message",
        )

    def track_transcript_widget(self, widget) -> None:
        self.transcript_widgets.append(widget)
        checked = 0
        while len(self.transcript_widgets) > self.transcript_widget_limit:
            expired = self.transcript_widgets.popleft()
            if expired is self.live_assistant_widget:
                self.transcript_widgets.append(expired)
                checked += 1
                if checked >= len(self.transcript_widgets):
                    break
                continue
            try:
                expired.remove()
            except Exception:
                logger.debug("Failed to remove expired transcript widget", exc_info=True)

    def action_clear_log(self) -> None:
        self.auto_follow = True
        self.transcript().remove_children()
        self.transcript_store.clear()
        self.transcript_widgets.clear()
        self.runtime_rows = {}
        self.last_response_plain = ""
        self.turn_token_estimate = None
        self.reset_live_assistant()

    def action_scroll_transcript_up(self) -> None:
        if self.awaiting_permission:
            self.scroll_permission_body(-1)
            return
        self.auto_follow = False
        self.transcript().scroll_page_up(animate=False)

    def action_scroll_transcript_down(self) -> None:
        if self.awaiting_permission:
            self.scroll_permission_body(1)
            return
        transcript = self.transcript()
        transcript.scroll_page_down(animate=False)
        self.call_after_refresh(self.note_follow_state)

    def note_follow_state(self) -> None:
        if self.at_transcript_end():
            self.auto_follow = True
            self.new_output_pending = False
            if "New output" in self.notice_text:
                self.notice_text = ""
                self.refresh_footer()

    def action_follow_output(self) -> None:
        if self.is_inline:
            self.keep_inline_prompt_visible()
            return
        self.transcript().scroll_end(animate=False)
        self.auto_follow = True
        self.new_output_pending = False

    def action_toggle_details(self) -> None:
        self.details_expanded = not self.details_expanded
        for widget in list(self.transcript_widgets):
            if isinstance(widget, ToolStatusRow):
                widget.set_expanded(self.details_expanded)
        state = "shown" if self.details_expanded else "hidden"
        self.show_notice(f"[#60a5fa]Tool output {state}[/] [dim]ctrl+o to toggle[/]", 2.5)
        return True

    # ------------------------------------------------------------------
    # Todo list and reasoning
    # ------------------------------------------------------------------
    def render_todos(self) -> None:
        widget = self.query_one("#todos", Static)
        todos = self.todos
        # The list belongs to the work in progress: once the turn is over it
        # would only show a stale state.
        if not todos or not self.turn_controller.is_active():
            widget.update("")
            widget.display = False
            return
        done = sum(1 for item in todos if item.get("status") == "completed")
        rows = [f"[dim]Todos · {done}/{len(todos)} done[/]"]
        shown = todos
        if len(todos) > 9:
            # Keep the active item in view: recent completions, then what is next.
            first_open = next((i for i, item in enumerate(todos) if item.get("status") != "completed"), len(todos))
            start = max(0, min(first_open - 2, len(todos) - 9))
            shown = todos[start:start + 9]
            if start:
                rows.append(f"[dim]  … {start} earlier[/]")
        for item in shown:
            text = escape_markup(str(item.get("content") or ""))
            status = item.get("status")
            if status == "completed":
                rows.append(f"[dim]  ☑ [strike]{text}[/strike][/]")
            elif status == "in_progress":
                rows.append(f"[bold #60a5fa]  ◼ {text}[/]")
            else:
                rows.append(f"  ☐ {text}")
        hidden_after = len(todos) - (todos.index(shown[-1]) + 1) if shown else 0
        if hidden_after > 0:
            rows.append(f"[dim]  … {hidden_after} more[/]")
        widget.update("\n".join(rows))
        widget.display = True

    def append_reasoning(self, delta: str) -> None:
        if not delta:
            return
        if self.reasoning_widget is None:
            self.reasoning_text = ""
            self.reasoning_started_at = time.monotonic()
            self.reasoning_widget = Static("[dim]✻ Thinking…[/]", markup=True, classes="message note-message")
            self.mount_transcript_widget(self.reasoning_widget)
        self.reasoning_text += delta
        now = time.monotonic()
        if now - self.reasoning_last_render < 0.12:
            return
        self.reasoning_last_render = now
        tail = [line for line in self.reasoning_text.strip().splitlines() if line.strip()][-4:]
        body = "\n".join("  " + escape_markup(line[:200]) for line in tail)
        self.reasoning_widget.update(f"[dim]✻ Thinking…\n{body}[/]")

    def finish_reasoning(self) -> None:
        """Collapse the live reasoning into one line that ctrl+o expands."""
        widget = self.reasoning_widget
        if widget is None:
            return
        self.reasoning_widget = None
        text = self.reasoning_text.strip()
        self.reasoning_text = ""
        elapsed = format_elapsed(time.monotonic() - self.reasoning_started_at)
        try:
            widget.remove()
        except Exception:
            logger.debug("Failed to remove the live reasoning block", exc_info=True)
        if not text:
            return
        row = ToolStatusRow(
            f"[dim]✻ Thought for {elapsed}[/]",
            text[:8_000],
            classes="message note-message tool-message",
        )
        row.expanded = self.details_expanded
        row.update(row.render_content())
        self.mount_transcript_widget(row)

    # ------------------------------------------------------------------
    # Tool rows
    # ------------------------------------------------------------------
    def tool_summary(self, item: dict[str, Any], bullet_color: str) -> str:
        name = escape_markup(str(item.get("name") or "tool"))
        argument = escape_markup(str(item.get("argument") or ""))
        call = f"[bold]{name}[/]" + (f"({argument})" if argument else "")
        return f"[{bullet_color}]⏺[/] {call}"

    def diff_body(self, diff_lines: list[str], limit: int = 16) -> str:
        """Colored diff shown under an edit, without needing ctrl+o."""
        shown = diff_lines[:limit]
        body = "\n".join("     " + line for line in render_permission_preview("\n".join(shown)).splitlines())
        if len(diff_lines) > limit:
            body += f"\n     [dim]… +{len(diff_lines) - limit} lines (ctrl+o to expand)[/]"
        return body

    def upsert_tool_row(
        self,
        key: str,
        item: dict[str, Any],
        color: str,
        result: str,
        detail: str,
        body: str | None = None,
    ) -> None:
        summary = self.tool_summary(item, color)
        plain = f"{item.get('name')}({item.get('argument')})" + (f"\n  ⎿  {result}" if result else "")
        widget = self.runtime_rows.get(key)
        result_markup = escape_markup(result) if color != "red" else f"[red]{escape_markup(result)}[/]"
        if isinstance(widget, ToolStatusRow):
            try:
                widget.update_state(summary, detail, result_markup if result else None, body)
                return
            except Exception:
                self.runtime_rows.pop(key, None)
        widget = ToolStatusRow(
            summary,
            detail[:4_000],
            result_markup if result else "",
            classes="message system-message tool-message",
        )
        widget.expanded = self.details_expanded
        widget.body = body or ""
        widget.update(widget.render_content())
        self.mount_transcript_widget(widget)
        self.transcript_store.append(summary, plain)
        self.runtime_rows[key] = widget

    # ------------------------------------------------------------------
    # Streaming assistant text
    # ------------------------------------------------------------------
    def reset_live_assistant(self) -> None:
        self.live_assistant_active = False
        self.live_assistant_text = ""
        self.live_assistant_widget: Static | None = None
        self.live_assistant_started = False
        self.live_assistant_last_render = 0.0
        self.live_assistant_last_pending_at = 0.0
        self.live_assistant_finalized_text = ""
        self.live_assistant_finalized_any = False
        self.live_assistant_segment_index = 0
        self.live_fence_prefix = ""
        self.stream_buffer.reset()

    def start_live_assistant(self) -> None:
        if self.live_assistant_active:
            return
        self.live_assistant_active = True
        self.live_assistant_started = True
        self.live_assistant_text = ""
        self.live_assistant_finalized_text = ""
        self.live_assistant_segment_index = 0
        self.live_fence_prefix = ""
        self.stream_buffer.reset()
        widget = Static("⏺ ", classes="message assistant-message")
        self.live_assistant_widget = widget
        self.mount_transcript_widget(widget)

    def assistant_renderable(self, segment: str) -> Text:
        return render_markdown(
            self.live_fence_prefix + segment,
            self.content_width(),
            bullet=self.live_assistant_segment_index == 0,
        )

    def render_live_assistant(self, force: bool = False) -> None:
        widget = self.live_assistant_widget
        if widget is None:
            return
        now = time.monotonic()
        if not force and now - self.live_assistant_last_render < 0.06:
            return
        self.live_assistant_last_render = now
        follow_output = self.is_following_output()
        widget.update(self.assistant_renderable(self.stream_buffer.segment or ""))
        if follow_output:
            self.call_after_refresh(self.transcript().scroll_end, animate=False)

    def append_live_assistant_delta(self, delta: str) -> None:
        if not delta:
            return
        self.start_live_assistant()
        self.stream_buffer.queue(delta)
        self.live_assistant_last_pending_at = time.monotonic()
        if self.stream_buffer.pending_size >= 24:
            self.drain_live_assistant_buffer()

    def drain_live_assistant_buffer(self) -> None:
        if not self.stream_buffer.has_pending or self.live_assistant_widget is None:
            return
        pending_len = self.stream_buffer.pending_size
        now = time.monotonic()
        if pending_len < 24 and now - self.live_assistant_last_pending_at < 0.08:
            return
        if pending_len >= 200:
            take = 48
        elif pending_len >= 80:
            take = 24
        else:
            take = min(12, pending_len)
        self.stream_buffer.take(take)
        self.seal_full_segment()
        self.render_live_assistant(force=True)

    def seal_full_segment(self) -> None:
        """Freeze a long streamed block and continue in a fresh widget."""
        split = self.stream_buffer.split_segment()
        if split is None or self.live_assistant_widget is None:
            return
        sealed, _tail = split
        self.live_assistant_widget.update(self.assistant_renderable(sealed))
        self.live_fence_prefix = open_fence_prefix(self.live_fence_prefix + sealed)
        self.live_assistant_segment_index += 1
        continuation = Static("", classes="message assistant-message")
        self.live_assistant_widget = continuation
        self.mount_transcript_widget(continuation)

    def flush_live_assistant_buffer(self) -> None:
        if not self.stream_buffer.has_pending:
            return
        self.stream_buffer.flush()
        self.stream_buffer.trim_display_segment(self.response_display_limit)
        self.render_live_assistant(force=True)

    def bounded_transcript_text(self, text: str) -> str:
        if len(text) <= self.transcript_entry_limit:
            return text
        marker = "\n... full response retained in the session; UI transcript shortened ...\n"
        side = max(1, (self.transcript_entry_limit - len(marker)) // 2)
        return text[:side] + marker + text[-side:]

    def finalize_live_assistant(self, final_text: str | None = None) -> bool:
        was_started = self.live_assistant_active
        if not was_started and final_text is not None and not self.live_assistant_finalized_any:
            self.start_live_assistant()
            self.stream_buffer.queue(final_text)
            was_started = True
        self.flush_live_assistant_buffer()
        if not was_started:
            return bool(final_text is not None and self.live_assistant_finalized_any)
        self.live_assistant_text = self.stream_buffer.full_text()
        self.last_response_plain = final_text or self.live_assistant_text
        if self.live_assistant_widget is not None:
            follow_output = self.is_following_output()
            self.live_assistant_widget.update(
                self.assistant_renderable(self.stream_buffer.segment or "(no assistant text)")
            )
            if follow_output:
                self.call_after_refresh(self.transcript().scroll_end, animate=False)
        transcript_text = self.bounded_transcript_text(self.live_assistant_text)
        self.transcript_store.append(
            f"[bold #60a5fa]{self.config.app_name}[/]\n{escape_markup(transcript_text)}",
            f"{self.config.app_name}\n{transcript_text}",
        )
        self.live_assistant_finalized_text = self.live_assistant_text
        self.live_assistant_finalized_any = True
        self.live_assistant_active = False
        self.live_assistant_widget = None
        self.live_fence_prefix = ""
        self.stream_buffer.reset()
        return True

    # ------------------------------------------------------------------
    # Clipboard and pasted images
    # ------------------------------------------------------------------
    def on_text_selected(self, _event: events.TextSelected) -> None:
        selected = self.screen.get_selected_text()
        if not selected:
            return
        result = copy_with_system_clipboard(selected)
        self.copy_to_clipboard(selected)
        detail = f" via {result.method}" if result.copied and result.method else ""
        self.show_notice(f"[#60a5fa]Copied[/] [dim]{len(selected)} chars{detail}[/]")

    def copy_text(self, text: str, label: str) -> None:
        if not text.strip():
            self.show_notice(f"[yellow]Nothing to copy:[/] {label}")
            return
        result = copy_with_system_clipboard(text)
        self.copy_to_clipboard(text)
        if result.copied:
            self.show_notice(f"[green]Copied {label}[/] [dim]via {result.method}[/]")
        else:
            self.show_notice(f"[#60a5fa]Copy request sent for {label}[/]")

    def action_copy_last_response(self) -> bool:
        self.copy_text(self.last_response_plain, "last response")
        return True

    def action_copy_transcript(self) -> None:
        if self.transcript_store.dropped:
            canonical = []
            for message in self.config.messages:
                role = str(message.get("role") or "")
                if role not in {"user", "assistant", "tool"}:
                    continue
                content = message.get("content")
                if isinstance(content, str) and content.strip():
                    canonical.append(f"{role}\n{content}")
            self.copy_text("\n\n".join(canonical), "transcript")
            return
        self.copy_text("\n\n".join(self.transcript_plain), "transcript")
