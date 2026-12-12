"""Running a turn: submitting input, shell shortcuts, events from the agent, steering and interrupting."""
from __future__ import annotations

from datetime import datetime, timezone
import io
import inspect
import os
from anvil_code import repl_modes
import threading
import time
from contextlib import redirect_stdout
from anvil_code.runtime_logging import logger
from anvil_code.terminal_io import FALSE_VALUES
from anvil_code.repl_modes import permission_mode as repl_permission_mode
from anvil_code.tui_format import (
    escape_markup,
    strip_ansi,
    format_count,
    result_summary,
    shorten_workspace_paths,
    split_tool_diff,
    tool_call_text,
)
from anvil_code.turn_control import SteeringMessage
from textual.widgets import Static
from anvil_code.tui_widgets import PromptTextArea, ToolStatusRow
from anvil_code.tui import (
    PLAN_APPROVED_MESSAGE,
)


class TurnRunner:
    """Running a turn: submitting input, shell shortcuts, events from the agent, steering and interrupting. Part of the screen class in tui_app."""

    # ------------------------------------------------------------------
    # Queued messages
    # ------------------------------------------------------------------
    def refresh_steering_queue(self) -> None:
        widget = self.query_one("#steering-queue", Static)
        pending = self.turn_controller.pending(self.active_model_turn_id)
        if not pending:
            widget.update("")
            widget.display = False
            return
        widget.display = True
        preview = pending[-3:]
        lines = []
        if len(pending) > len(preview):
            lines.append(f"[dim]  +{len(pending) - len(preview)} more queued[/]")
        for item in preview:
            text = " ".join(item.text.split())
            if len(text) > 100:
                text = text[:99] + "…"
            lines.append(f"[dim]> {escape_markup(text)}[/]")
        lines.append("[dim]  queued · sent at the next step · alt+up to edit · esc to interrupt[/]")
        widget.update("\n".join(lines))

    def action_edit_latest_steering(self) -> None:
        turn_id = self.active_model_turn_id
        if not turn_id:
            return
        latest = self.turn_controller.pop_latest(turn_id)
        if latest is None:
            return
        self.set_input_text(latest.text)
        self.refresh_steering_queue()
        self.show_notice("[#60a5fa]Editing queued message[/] [dim]press Enter to queue it again[/]")

    # ------------------------------------------------------------------
    # Interrupt, exit and modes
    # ------------------------------------------------------------------
    def interrupt_turn(self) -> bool:
        turn_id = self.active_model_turn_id
        if not turn_id or not self.turn_controller.is_active():
            return False
        if self.awaiting_permission:
            self.resolve_permission_request("deny")
        stopped_tools = 0
        if self.config.interrupt_tools is not None:
            try:
                stopped_tools = self.config.interrupt_tools(self.config.session_id)
            except Exception:
                stopped_tools = 0
        if self.turn_controller.request_interrupt(turn_id):
            tool_detail = f" · stopping {stopped_tools} command(s)" if stopped_tools else ""
            self.show_notice(f"[#60a5fa]Interrupting[/] [dim]please wait{tool_detail}[/]")
        return True

    def action_interrupt_turn(self) -> None:
        self.interrupt_turn()

    # ------------------------------------------------------------------
    # Runtime events
    # ------------------------------------------------------------------
    def handle_runtime_event(self, event: dict) -> None:
        event_type = str(event.get("type") or "")
        self.runtime_last_event_at = time.monotonic()
        if event_type == "steering.applied":
            self.finalize_live_assistant()
            text = str(event.get("text") or "").strip()
            if text:
                self.append_user_message(text)
            self.refresh_steering_queue()
            return
        if event_type == "turn.interrupted":
            self.finalize_live_assistant()
            return
        if event_type == "assistant.reasoning":
            self.runtime_live["provider"] = "Thinking"
            self.append_reasoning(str(event.get("delta") or ""))
            return
        if event_type == "todo.updated":
            self.todos = [item for item in event.get("todos") or [] if isinstance(item, dict)]
            self.render_todos()
            return
        if event_type not in {"provider.request.started", "assistant.first_token", "session.status"}:
            self.finish_reasoning()
        if self.show_provider_event(event, event_type) or self.show_assistant_event(event, event_type):
            return
        if event_type == "ocr.progress":
            completed = int(event.get("completed") or 0)
            total = int(event.get("total") or 0)
            self.runtime_live["ocr"] = f"Reading images {completed}/{total}"
            if total and completed >= total:
                self.runtime_live.pop("ocr", None)
            return
        if event_type == "tool.output":
            key = f"tool:{event.get('tool_call_id')}"
            item = self.runtime_tools.get(key)
            row = self.runtime_rows.get(key)
            if item and item.get("status") == "running" and isinstance(row, ToolStatusRow):
                lines = [line for line in strip_ansi(str(event.get("tail") or "")).splitlines() if line.strip()][-3:]
                width = max(24, self.content_width() - 6)
                shown = "\n     ".join(escape_markup(line[:width]) for line in lines)
                row.update_state(self.tool_summary(item, "white"), result=f"[dim]{shown}[/]" if shown else None)
            return
        if event_type in {"tool.started", "tool.completed", "tool.failed"}:
            self.show_tool_event(event, event_type)
            return
        if event_type in {"task.backgrounded", "task.stalled", "task.completed", "task.failed"}:
            self.show_background_task_event(event, event_type)
            return
        if event_type == "turn.completed":
            for item in self.runtime_tools.values():
                if item.get("status") == "running":
                    item["status"] = "completed"
            return
        if event_type == "turn.limit_reached":
            self.finalize_live_assistant()
            maximum = event.get("max_rounds") or "?"
            self.append_note(
                f"[yellow]Tool round limit reached[/] ({maximum} rounds) · send Continue after reviewing",
                f"Tool round limit reached: {maximum} rounds",
            )
            return

    def show_provider_event(self, event: dict, event_type: str) -> bool:
        """Compaction and model-request progress: status line and notes. Returns whether the event was one of them."""
        if event_type == "compaction.started":
            self.finalize_live_assistant()
            self.runtime_live["provider"] = "Compacting conversation"
            return True
        if event_type == "compaction.completed":
            self.runtime_live.pop("provider", None)
            tokens = event.get("estimated_tokens")
            size = f" · now about {format_count(int(tokens))} tokens" if tokens else ""
            self.append_note(f"Conversation compacted{size}", "Conversation compacted")
            self.refresh_footer()
            return True
        if event_type == "provider.request.started":
            self.runtime_live["provider"] = "Thinking"
            self.runtime_live.pop("assistant", None)
            return True
        if event_type == "provider.stream.retry":
            attempt = int(event.get("attempt") or 1)
            maximum = int(event.get("max_attempts") or 1)
            reason = " ".join(str(event.get("error") or "the request failed").split())[:160]
            self.runtime_live["provider"] = f"Retrying {min(attempt + 1, maximum)}/{maximum}"
            self.append_note(
                f"[yellow]{escape_markup(reason)}[/] · retrying ({min(attempt + 1, maximum)}/{maximum})",
                f"{reason} · retrying ({min(attempt + 1, maximum)}/{maximum})",
            )
            return True
        if event_type == "provider.stream.nonstreaming":
            seconds = int(event.get("timeout_seconds") or 0)
            self.runtime_live["provider"] = "Waiting for the complete answer"
            self.append_note(
                f"Streaming is not getting through · asking for the complete answer instead (up to {seconds}s)",
                "Streaming is not getting through; asking for the complete answer instead",
            )
            return True
        if event_type == "provider.stream.partial_recovery":
            self.finalize_live_assistant()
            self.runtime_live["provider"] = "Continuing"
            self.append_note(
                "Stream interrupted; continuing from the saved partial response.",
                "Stream interrupted; continuing from the saved partial response.",
            )
            return True
        return False

    def show_assistant_event(self, event: dict, event_type: str) -> bool:
        """The answer as it arrives, is replaced, or ends. Returns whether the event was one of them."""
        if event_type == "assistant.first_token":
            self.runtime_live.pop("provider", None)
            self.runtime_live["assistant"] = "Responding"
            return True
        if event_type == "assistant.delta":
            delta = str(event.get("delta") or "")
            self.runtime_assistant_chars = int(event.get("content_chars") or self.runtime_assistant_chars + len(delta))
            self.runtime_live.pop("provider", None)
            self.runtime_live["assistant"] = "Responding"
            self.append_live_assistant_delta(delta)
            return True
        if event_type == "assistant.text_replaced":
            # Tool calls were written into the answer text: show the text without them.
            widget = self.live_assistant_widget
            clean = str(event.get("text") or "")
            self.live_assistant_active = False
            self.live_assistant_widget = None
            self.stream_buffer.reset()
            if widget is not None:
                try:
                    widget.remove()
                except Exception:
                    logger.debug("Failed to remove the replaced answer text", exc_info=True)
            if clean:
                self.append_live_assistant_delta(clean)
                self.finalize_live_assistant()
            return True
        if event_type == "assistant.tool_calls":
            self.finalize_live_assistant()
            return True
        if event_type == "assistant.completed":
            self.runtime_live.pop("assistant", None)
            self.runtime_live.pop("provider", None)
            self.finalize_live_assistant()
            self.runtime_usage = {
                "prompt_tokens": int(event.get("prompt_tokens") or 0),
                "completion_tokens": int(event.get("completion_tokens") or 0),
                "total_tokens": int(event.get("total_tokens") or 0),
            }
            return True
        return False

    def show_tool_event(self, event, event_type) -> None:
        """A tool call started or ended: update its row in the conversation."""
        self.finalize_live_assistant()
        name = str(event.get("name") or "tool")
        preview = str(event.get("preview") or "")
        call_id = str(event.get("tool_call_id") or f"{name}:{preview}")
        key = f"tool:{call_id}"
        tool_name, argument = tool_call_text(name, preview)
        if name in {"TodoWrite", "AskUserQuestion", "ExitPlanMode"} and event_type != "tool.failed":
            # These show themselves: the todo panel, the question and the plan.
            return
        detail = strip_ansi(str(event.get("output") or event.get("result") or event.get("error") or ""))
        item = self.runtime_tools.get(key) or {"name": tool_name, "argument": argument}
        item.update({"name": tool_name, "argument": argument})
        self.runtime_tools[key] = item
        if event_type == "tool.started":
            item.update({"status": "running", "started_at": time.monotonic()})
            self.upsert_tool_row(key, item, "white", "", detail)
            return
        duration = int(event.get("duration_ms") or 0)
        item["duration_ms"] = duration
        message, diff_lines = split_tool_diff(detail)
        width = max(24, min(96, self.content_width() - 6))
        summary = result_summary(shorten_workspace_paths(message), width=width, tool=tool_name)
        body = self.diff_body(diff_lines) if diff_lines else None
        if event_type == "tool.failed":
            item["status"] = "failed"
            if event.get("timeout"):
                summary = f"Timed out · {summary}" if summary else "Timed out"
            self.upsert_tool_row(key, item, "red", summary or "Failed", detail)
            return
        item["status"] = "completed"
        self.upsert_tool_row(key, item, "green", summary or "Done", detail, body)
        return

    def show_background_task_event(self, event, event_type) -> None:
        """A background task started, stalled, or ended."""
        task_id = str(event.get("task_id") or "")
        description = str(event.get("description") or event.get("command") or "task")
        elapsed = event.get("elapsed_seconds")
        output_file = str(event.get("output_file") or "")
        if event_type == "task.backgrounded":
            self.background_task_ids.add(task_id)
            self.append_note(
                f"Running in the background [bold]{escape_markup(task_id)}[/] {escape_markup(description[:96])}",
                f"background {task_id} {description}",
            )
            return
        if event_type == "task.stalled":
            self.append_note(
                f"[yellow]Waiting for input?[/] [bold]{escape_markup(task_id)}[/] "
                f"{escape_markup(description[:96])} {escape_markup(output_file)}",
                f"waiting for input? {task_id} {description}\n{output_file}",
            )
            return
        if task_id not in self.background_task_ids:
            # A command that finished while it was being waited on has
            # already reported its result in its own tool row.
            return
        self.background_task_ids.discard(task_id)
        style = "green" if event_type == "task.completed" else "red"
        label = "completed" if event_type == "task.completed" else "failed"
        self.append_log(
            f"[{style}]⏺[/] Background task {label} [bold]{escape_markup(task_id)}[/] "
            f"[dim]{elapsed}s · {escape_markup(description[:80])}[/]",
            f"task {label} {task_id} {elapsed}s {description}",
        )
        return

    def enqueue_runtime_event(self, event: dict) -> None:
        """Accept provider events without blocking the model worker on a UI render."""
        self.runtime_events.put(event)

    def drain_runtime_events(self, force: bool = False) -> None:
        """Process provider events in bounded batches and coalesce streamed text."""
        self.runtime_events.drain(
            self.handle_runtime_event,
            max_events=None if force else 256,
        )

    # ------------------------------------------------------------------
    # Submitting
    # ------------------------------------------------------------------
    def on_prompt_text_area_submitted(self, event: PromptTextArea.Submitted) -> None:
        raw = event.value.strip()
        event.text_area.load_text("")
        self.resize_prompt_editor(event.text_area)
        self.close_menu()
        if self.awaiting_permission:
            if self.permission_text_entry:
                self.submit_permission_text(raw)
            elif not raw:
                self.submit_permission_selection()
            return
        if not raw:
            return
        if self.history_search:
            self.end_history_search()
        self.remember_prompt(raw)
        if raw in ("/resume", "/sessions-pick"):
            self.open_session_picker()
            return
        if raw == "/rewind":
            self.open_rewind_picker()
            return
        if raw == "/model" and self.config.ui_action is not None:
            self.open_model_picker()
            return
        if raw.startswith("/model ") and self.config.ui_action is not None:
            self.set_model(raw.split(None, 1)[1].strip())
            return
        if raw in ("/exit", "/quit"):
            self.exit()
            return
        if raw == "/copy":
            self.action_copy_last_response()
            return
        if raw == "/copy-all":
            self.action_copy_transcript()
            return
        if raw == "/clear":
            if self.turn_controller.is_active():
                self.show_notice("[yellow]Cannot clear while a turn is running[/]")
                return
            self.config.messages.clear()
            self.config.messages.append({"role": "system", "content": self.config.system_prompt})
            self.action_clear_log()
            self.append_note("Conversation cleared", "Conversation cleared.")
            self.refresh_footer()
            return
        if raw.startswith("!"):
            self.run_shell_shortcut(raw[1:].strip())
            return
        if raw.startswith("/"):
            self.append_user_message(raw)
            try:
                result = self.config.command_text(raw)
            except Exception as exc:
                self.append_note(f"[red]{escape_markup(self.config.format_error(exc))}[/]")
                return
            status = str(result.get("status") or "ok")
            text = str(result.get("text") or "").strip()
            if status == "clear":
                self.action_clear_log()
            if text:
                self.append_log(escape_markup(text), plain=text)
            self.refresh_footer()
            return

        full_text = self.expand_pasted(raw)
        if self.turn_controller.is_active():
            # Queue for the next step boundary; the current work keeps going.
            try:
                self.turn_controller.queue_steering(full_text, self.active_model_turn_id)
            except (RuntimeError, ValueError):
                self.start_model_turn(full_text, raw)
                return
            self.refresh_steering_queue()
            return

        self.start_model_turn(full_text, raw)

    def run_shell_shortcut(self, command: str) -> None:
        if not command:
            return
        if self.config.ui_action is None:
            self.show_notice("[yellow]Shell shortcut is not available here[/]")
            return
        if self.permission_mode == "plan":
            self.show_notice("[yellow]Plan mode does not run shell commands[/] [dim]shift+tab to change[/]")
            return
        if self.turn_controller.is_active() or self.shell_busy:
            self.show_notice("[yellow]Wait for the current work to finish[/]")
            return
        self.shell_busy = True
        row = self.append_log(
            f"[#f472b6]![/] {escape_markup(command)}",
            plain=f"! {command}",
            classes="message user-message",
        )
        del row

        def work() -> None:
            try:
                if self.config.permission_requester_context:
                    with self.config.permission_requester_context(self.request_permission):
                        payload = self.config.ui_action("execute_bash", {"command": command})
                else:
                    payload = self.config.ui_action("execute_bash", {"command": command})
                output = str((payload or {}).get("text") or "").rstrip()
                failed = False
            except Exception as exc:
                output = self.config.format_error(exc)
                failed = True
            self.call_from_thread(self.finish_shell_shortcut, command, output, failed)

        threading.Thread(target=work, name="anvil-code-shell-shortcut", daemon=True).start()

    def finish_shell_shortcut(self, command: str, output: str, failed: bool) -> None:
        self.shell_busy = False
        shown = output or "(no output)"
        lines = shown.splitlines()
        if len(lines) > 30:
            shown = "\n".join(lines[:30]) + f"\n… +{len(lines) - 30} lines"
        body = "\n".join(
            ("  [dim]⎿[/]  " if index == 0 else "     ") + escape_markup(line)
            for index, line in enumerate(shown.splitlines() or [""])
        )
        self.append_log(f"[red]{body}[/]" if failed else body, plain=shown, classes="message note-message")
        if not failed and not self.turn_controller.is_active():
            # Let the model see what the user ran, as part of the next request.
            bounded = output if len(output) <= 8_000 else output[:4_000] + "\n...\n" + output[-4_000:]
            self.config.messages.append({
                "role": "user",
                "content": f"I ran this shell command myself:\n$ {command}\n\nOutput:\n{bounded or '(no output)'}",
            })
            try:
                self.config.save_session(self.config.session_id, self.config.messages)
            except Exception:
                logger.debug("Failed to save the session after a shell shortcut", exc_info=True)
        self.refresh_footer()

    def follow_up_background_work(self) -> None:
        """Background work ended while nobody was typing: start a turn so its result gets reported.

        During a turn the chat loop hands these notices to the model by itself;
        this covers the time after the answer, when no further request would be made.
        """
        if self.config.pending_task_notices is None or self.config.take_task_notices is None:
            return
        if self.turn_controller.is_active() or self.awaiting_permission or self.shell_busy:
            return
        if os.environ.get("ANVIL_CODE_BACKGROUND_FOLLOW_UP", "1").strip().lower() in FALSE_VALUES:
            return
        try:
            if not self.config.pending_task_notices():
                return
            text = self.config.take_task_notices()
        except Exception:
            logger.debug("Failed to read background task notices", exc_info=True)
            return
        if text:
            self.start_model_turn(text, note="Background work finished · checking the result")

    def start_model_turn(self, user_input: str, shown_input: str | None = None, note: str | None = None) -> None:
        try:
            interactive_turn_id = self.turn_controller.start_turn()
        except RuntimeError:
            self.turn_controller.queue_steering(user_input, self.active_model_turn_id)
            self.refresh_steering_queue()
            return
        self.active_model_turn_id = interactive_turn_id
        self.turn_permission_mode = self.permission_mode
        if note is not None:
            # started by the program, not typed by the person
            self.append_note(escape_markup(note), note)
        else:
            self.append_user_message(shown_input if shown_input is not None else user_input)
        self.runtime_rows = {}
        self.runtime_live = {}
        self.runtime_usage = {}
        self.runtime_tools = {}
        self.runtime_last_event_at = time.monotonic()
        self.turn_started_at = time.monotonic()
        self.runtime_assistant_chars = 0
        self.reset_live_assistant()
        self.set_status("THINKING")
        self.refresh_steering_queue()
        threading.Thread(
            target=self.run_model_turn,
            args=(user_input, interactive_turn_id, self.turn_permission_mode),
            daemon=True,
        ).start()

    def complete_model_turn(self, status: str, remaining: list[SteeringMessage]) -> None:
        self.active_model_turn_id = None
        self.notice_text = ""
        self.finish_reasoning()
        self.render_todos()
        self.refresh_steering_queue()
        if self.plan_followup_mode and status != "ERROR":
            # The plan was approved: leave plan mode and start the work.
            self.permission_mode = self.plan_followup_mode
            self.plan_followup_mode = ""
            self.refresh_footer()
            self.start_model_turn(PLAN_APPROVED_MESSAGE)
            return
        self.plan_followup_mode = ""
        if time.monotonic() - self.turn_started_at >= 15:
            self.attention()
        if remaining:
            combined = "\n\n".join(item.text for item in remaining if item.text.strip())
            if combined:
                self.start_model_turn(combined)
                return
        self.set_status(status)

    def finish_turn_display(self, interrupted: bool, limit_reached: bool, refused: bool = False) -> None:
        if refused:
            self.append_note(
                f"Declined · What should {escape_markup(self.config.app_name)} do instead?",
                "Declined",
            )
            return
        if interrupted and not limit_reached:
            self.append_note(
                f"Interrupted · What should {escape_markup(self.config.app_name)} do instead?",
                "Interrupted",
            )

    def run_model_turn(self, user_input: str, interactive_turn_id: str, turn_mode: str = "default") -> None:
        completion_status = "READY"
        repl_permission_mode.set(turn_mode)
        screen_turn = False
        try:
            def image_progress(payload: dict[str, object]) -> None:
                self.enqueue_runtime_event({"type": "ocr.progress", **payload})

            prepare_parameters = inspect.signature(self.config.prepare_user_message).parameters
            if len(prepare_parameters) >= 3 or any(
                parameter.kind == inspect.Parameter.VAR_POSITIONAL
                for parameter in prepare_parameters.values()
            ):
                model_user_input, image_summary = self.config.prepare_user_message(
                    user_input,
                    image_progress,
                    lambda: self.turn_controller.interrupt_requested(interactive_turn_id),
                )
            elif len(prepare_parameters) >= 2:
                model_user_input, image_summary = self.config.prepare_user_message(user_input, image_progress)
            else:
                model_user_input, image_summary = self.config.prepare_user_message(user_input)
            if image_summary:
                self.call_from_thread(
                    self.append_note,
                    f"Read attached image [bold]{escape_markup(str(image_summary))}[/]",
                    f"Read attached image {image_summary}",
                )
            self.turn_marks.append({
                "text": user_input,
                "message_index": len(self.config.messages),
                "ts": datetime.now(timezone.utc).isoformat(),
            })
            self.config.messages.append({"role": "user", "content": model_user_input})
            turn_message_start = len(self.config.messages)
            self.call_from_thread(self.update_turn_token_estimate, self.config.estimate_tokens(self.config.messages))
            repl_modes.screen_turn_started()
            screen_turn = True
            turn_state = {"completed": False, "interrupted": False, "finish_reason": ""}

            def runtime_event_sink(event: dict) -> None:
                if event.get("type") == "assistant.completed":
                    turn_state["completed"] = True
                    turn_state["finish_reason"] = str(event.get("finish_reason") or "")
                elif event.get("type") == "turn.interrupted":
                    turn_state["interrupted"] = True
                self.enqueue_runtime_event(event)

            with redirect_stdout(io.StringIO()):
                chat_arguments = (
                    self.config.messages,
                    self.config.system_prompt,
                    self.config.runtime_model,
                    self.config.session_id,
                    runtime_event_sink,
                    self.turn_controller,
                    interactive_turn_id,
                )
                if self.config.permission_requester_context:
                    with self.config.permission_requester_context(self.request_permission):
                        self.config.chat(*chat_arguments)
                else:
                    self.config.chat(*chat_arguments)
            assistant_text = ""
            for message in reversed(self.config.messages[turn_message_start:]):
                if message.get("role") == "assistant":
                    assistant_text = str(message.get("content") or "")
                    break
            self.config.save_session(self.config.session_id, self.config.messages)
            if assistant_text:
                self.last_response_plain = assistant_text
            self.call_from_thread(self.drain_runtime_events, True)
            self.call_from_thread(
                self.finalize_live_assistant,
                assistant_text if assistant_text else None,
            )
            self.call_from_thread(
                self.finish_turn_display,
                not turn_state["completed"],
                turn_state["finish_reason"] == "tool_round_limit",
                turn_state["finish_reason"] == "user_refused",
            )
        except Exception as exc:
            completion_status = "ERROR"
            self.call_from_thread(self.drain_runtime_events, True)
            self.call_from_thread(self.finalize_live_assistant)
            self.call_from_thread(
                self.append_note,
                f"[red]{escape_markup(str(self.config.format_error(exc)))}[/]",
                str(self.config.format_error(exc)),
            )
        finally:
            if screen_turn:
                repl_modes.screen_turn_finished()
            remaining = self.turn_controller.finish_turn(interactive_turn_id)
            self.call_from_thread(self.complete_model_turn, completion_status, remaining)

    def update_turn_token_estimate(self, tokens: int) -> None:
        self.turn_token_estimate = tokens
