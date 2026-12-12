"""The agent loop: one model turn after another until the model answers."""
from __future__ import annotations

import hashlib
import itertools
from collections import deque
import json
import os
import time
from datetime import datetime, timezone
from uuid import uuid4

from anvil_code.compaction import (
    estimate_messages_tokens,
    estimate_text_tokens,
)
from anvil_code.cli_ui import (
    format_assistant_stream_prefix,
    format_cli_auto_continue_notice,
    format_cli_context_overflow_retry,
    format_cli_completed,
    format_cli_first_token,
    format_cli_thinking,
    format_cli_tool_plan,
    format_tool_error_line,
    format_tool_result_preview,
    format_tool_run_header,
)
from anvil_code.provider import (
    classify_provider_error,
    extract_non_stream_assistant_response,
    is_context_overflow_error,
    object_get,
    provider_context_overflow_payload,
    provider_context_overflow_recovered_payload,
    provider_pruned_payload,
    provider_stream_failed_payload,
)
from anvil_code.provider_stream import (
    StreamConsumptionError,
    consume_provider_stream,
)
from anvil_code.snapshots import (
    turn_label,
)
from anvil_code.session_format import (
    assistant_auto_continue_payload,
    assistant_completed_payload,
    assistant_tool_calls_payload,
    turn_completed_payload,
    turn_started_payload,
)
from anvil_code.tool_registry import (
    tool_schema_name,
)
from anvil_code.repl_modes import (
    PLAN_ONLY_TOOLS,
    READ_ONLY_TOOLS,
    permission_mode as repl_permission_mode,
)
from anvil_code.turn_control import TurnController
from anvil_code.tool_execution import (
    extract_text_tool_calls,
    tool_call_preview,
    tool_result_summary,
    tool_result_status,
    tool_selection_applied_payload,
)
from anvil_code.app import (
    file_tools,
    config_store,
    runtime_env,
    session_store,
    snapshot_store,
    provider_calls,
    compaction_run,
    tool_impls,
    tool_table,
    tool_runner,
)
from anvil_code.runtime_events import emit_runtime_event
from anvil_code.tools.common import waits_for_user


# ── 에이전트 루프 ─────────────────────────────────────────────────────────────

def _tool_round_limit(max_rounds: int | None = None) -> int | None:
    """Explicit limit (--max-turns, agent/command setting), else config agent.maxToolRounds, else None (no limit)."""
    if isinstance(max_rounds, int) and not isinstance(max_rounds, bool) and max_rounds > 0:
        return max_rounds
    configured = config_store.configured_int(["agent", "maxToolRounds"], runtime_env.MAX_TOOL_ROUNDS)
    return configured if configured > 0 else None


def _tool_round_signature(tcs: list, result_messages: list) -> str:
    """Identity of one round: the calls made and what they returned."""
    payload = [
        [str(tc.get("name") or ""), str(tc.get("args") or "")] for tc in tcs
    ] + [message.get("content") for message in result_messages]
    return hashlib.sha1(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def _chat(
    messages: list,
    system_prompt: str,
    model: str = runtime_env.MODEL,
    session_id: str | None = None,
    *args,
    **kwargs,
) -> int:
    """Run the agent loop; an interrupt during a provider wait ends the turn cleanly."""
    try:
        return _chat_loop(messages, system_prompt, model, session_id, *args, **kwargs)
    except provider_calls.ProviderRequestInterrupted:
        event_sink = kwargs.get("event_sink")
        emit_runtime_event(event_sink, "turn.interrupted", phase="request")
        if session_id:
            session_store.clear_session_busy(session_id, "idle", finish_reason="interrupted")
        return 0


_CONTINUE = object()


class _Return:
    """A value a step hands back to end the turn."""

    def __init__(self, value):
        self.value = value


TASK_NOTIFICATION_LEAD = (
    "Background task notification(s) arrived. Inspect the output file if needed and continue:"
)


class ChatTurn:
    """에이전트 루프. prompt_tokens를 반환.

    One turn of work is long enough that its steps are methods and the values they
    share are attributes.
    """

    def __init__(
        self,
        messages: list,
        system_prompt: str,
        model: str = runtime_env.MODEL,
        session_id: str | None = None,
        request_options: dict | None = None,
        max_rounds: int | None = None,
        permission_overlay: dict | None = None,
        openai_tools: list[dict] | None = None,
        quiet: bool = False,
        event_sink=None,
        turn_control: TurnController | None = None,
        interactive_turn_id: str | None = None,
    ) -> None:
        self.messages = messages
        self.system_prompt = system_prompt
        self.model = model
        self.session_id = session_id
        self.request_options = request_options
        self.max_rounds = max_rounds
        self.permission_overlay = permission_overlay
        self.openai_tools = openai_tools
        self.quiet = quiet
        self.event_sink = event_sink
        self.turn_control = turn_control
        self.interactive_turn_id = interactive_turn_id

    def run(self) -> int:
        self.select_tools()
        self.prepare()
        for _ in (range(self.rounds) if self.rounds else itertools.count()):
            flow = self.begin_round()
            if isinstance(flow, _Return):
                return flow.value
            self.open_stream()

            if not self.quiet:
                print("\n" + format_cli_thinking(runtime_env.APP_NAME, self.model, 0.0), flush=True)

            self.read_stream()

            flow = self.absorb_stream_result()
            if flow is _CONTINUE:
                continue
            if isinstance(flow, _Return):
                return flow.value

            self.recover_text_tool_calls()

            self.retry_empty_answer()

            if self.continue_cut_off_answer():
                continue

            flow = self.finish_without_tools()
            if flow is _CONTINUE:
                continue
            if isinstance(flow, _Return):
                return flow.value

            if self.run_tool_round():
                return self.stop_after_refusal()

        # Only reached when a limit was set on purpose; without one the loop ends by returning above.
        return self.stop_at_round_limit()

    def prepare(self) -> None:
        """Counters and limits for this turn."""
        self.prompt_tokens = 0
        self.threshold = compaction_run.get_auto_compact_threshold(self.model)
        # Explicit options (sub-agents) win over the configured defaults.
        self.request_options = {**config_store.configured_request_options(), **(self.request_options or {})}
        self.rounds = _tool_round_limit(self.max_rounds)
        self.auto_continue_enabled = config_store.configured_bool(["compaction", "autoContinue"], True)
        self.max_auto_continues = config_store.configured_int(["compaction", "maxAutoContinues"], 1)
        self.auto_continues = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        self.last_compacted_signature: tuple[int, int] | None = None
        self.last_request_estimate = 0
        self.stream_limits = provider_calls.provider_timeouts()
        # A response that keeps breaking off is resumed a limited number of times,
        # then reported, so a failing server cannot keep the turn going forever.
        self.rounds_since_todo_update = 0
        self.changing_tool_succeeded = False
        self.shell_command_ran = False
        self.unperformed_change_checked = False
        self.can_change_files = any(tool_schema_name(tool) in tool_runner.FILE_CHANGING_TOOLS for tool in self.active_tools)
        self.partial_recoveries = 0
        self.partial_recovery_limit = max(1, config_store.configured_int(["provider", "streamMaxAttempts"], 3))
        self.recent_round_signatures: deque[str] = deque(maxlen=runtime_env.TOOL_REPEAT_WINDOW)
        self.rounds_since_repeat_nudge = runtime_env.TOOL_REPEAT_NUDGE_AT
        self.request_interrupt = self.interrupt_requested if (self.turn_control is not None and self.interactive_turn_id) else None

    def select_tools(self) -> None:
        """The tools offered this turn: per settings, then narrowed by plan mode."""
        if self.openai_tools is None:
            self.active_tools, tool_selection_warnings = tool_table.openai_tools_for_model(self.model)
        else:
            self.active_tools = self.openai_tools
            tool_selection_warnings = []
        self.planning = repl_permission_mode.get() == "plan"
        if self.planning:
            self.active_tools = [tool for tool in self.active_tools if tool_schema_name(tool) in READ_ONLY_TOOLS]
        else:
            self.active_tools = [tool for tool in self.active_tools if tool_schema_name(tool) not in PLAN_ONLY_TOOLS]
        if self.session_id and tool_selection_warnings:
            session_store.log_event(
                self.session_id,
                "tool_selection.applied",
                tool_selection_applied_payload(
                    self.model,
                    [tool_schema_name(tool) for tool in self.active_tools],
                    tool_selection_warnings,
                ),
            )

        # Tool definitions are part of every request and count toward the window.
        try:
            self.fixed_tokens = estimate_text_tokens(json.dumps(self.active_tools, ensure_ascii=False, default=str)) if self.active_tools else 0
        except Exception:
            self.fixed_tokens = 0

    def recover_text_tool_calls(self) -> None:
        """Collect the tool calls of this round, also when the server passed them through as answer text."""
        self.tcs = list(self.tc_map.values())
        if not self.tcs and self.text and "<tool_call>" in self.text:
            # The server passed tool calls through as answer text.
            cleaned_text, recovered = extract_text_tool_calls(
                self.text, {tool_schema_name(tool) for tool in self.active_tools},
            )
            if recovered:
                turn_marker = uuid4().hex[:8]
                for call in recovered:
                    call["id"] = f"{call['id']}-{turn_marker}"
                self.text = cleaned_text
                self.tcs = recovered
                if self.session_id:
                    session_store.log_event(self.session_id, "provider.text_tool_calls_recovered", {
                        "count": len(recovered),
                        "tools": [call["name"] for call in recovered],
                    })
                emit_runtime_event(self.event_sink, "assistant.text_replaced", text=self.text)
        if self.session_id and (self.reasoning_chunks or self.empty_chunks):
            session_store.log_event(self.session_id, "provider.stream_summary", {
                "content_chunks": self.content_chunks,
                "reasoning_chunks": self.reasoning_chunks,
                "tool_call_chunks": self.tool_call_chunks,
                "empty_chunks": self.empty_chunks,
                "finish_reason": self.finish_reason,
                "content_chars": len(self.text),
                "reasoning_chars": len(self.reasoning_text),
            })

    def continue_cut_off_answer(self) -> bool:
        """An answer cut off by the output limit is asked to continue, a limited number of times."""
        if not (self.finish_reason == "length" and not self.tcs and self.auto_continue_enabled and self.auto_continues < self.max_auto_continues):
            return False
        self.auto_continues += 1
        if not self.quiet:
            print("\n" + format_cli_auto_continue_notice(), flush=True)
        self.messages.append({"role": "assistant", "content": self.text or ""})
        self.messages.append({
            "role": "user",
            "content": "Continue exactly where you left off. Do not repeat completed content.",
        })
        if self.session_id:
            session_store.log_event(self.session_id, "assistant.auto_continue", assistant_auto_continue_payload(
                self.finish_reason,
                self.text,
                self.prompt_tokens,
                self.auto_continues,
                self.max_auto_continues,
            ))
        return True

    def stop_at_round_limit(self) -> int:
        """End the turn because the round limit someone set was reached."""
        limit_reason = "max_rounds"
        limit_message = (
            f"지정된 도구 실행 라운드 한도({self.rounds})에 도달해 현재 턴을 중단했습니다. "
            "완료된 변경은 유지되어 있습니다. 계속하려면 이어서 요청해 주세요."
        )
        self.messages.append({"role": "assistant", "content": limit_message})
        emit_runtime_event(
            self.event_sink,
            "turn.limit_reached",
            max_rounds=self.rounds,
            reason=limit_reason,
            message=limit_message,
        )
        emit_runtime_event(
            self.event_sink,
            "assistant.completed",
            finish_reason="tool_round_limit",
            content_chars=len(limit_message),
            prompt_tokens=self.total_prompt_tokens or self.prompt_tokens,
            completion_tokens=self.total_completion_tokens,
            total_tokens=self.total_tokens or ((self.total_prompt_tokens or self.prompt_tokens) + self.total_completion_tokens),
            elapsed_seconds=0.0,
        )
        if self.session_id:
            session_store.log_event(self.session_id, "turn.limit_reached", {
                "max_rounds": self.rounds,
                "reason": limit_reason,
                "message": limit_message,
            })
            session_store.clear_session_busy(self.session_id, "idle", finish_reason="tool_round_limit")
        emit_runtime_event(
            self.event_sink,
            "session.status",
            status="idle",
            finish_reason="tool_round_limit",
        )
        return self.prompt_tokens

    def stop_after_refusal(self) -> int:
        """The person answered no to a request: say nothing more and wait for what they type next."""
        emit_runtime_event(
            self.event_sink,
            "assistant.completed",
            finish_reason="user_refused",
            content_chars=0,
            prompt_tokens=self.total_prompt_tokens or self.prompt_tokens,
            completion_tokens=self.total_completion_tokens,
            total_tokens=self.total_tokens or ((self.total_prompt_tokens or self.prompt_tokens) + self.total_completion_tokens),
            elapsed_seconds=0.0,
        )
        if self.session_id:
            session_store.log_event(self.session_id, "turn.user_refused", {"tool_count": len(self.tcs)})
            session_store.clear_session_busy(self.session_id, "idle", finish_reason="user_refused")
        emit_runtime_event(self.event_sink, "session.status", status="idle", finish_reason="user_refused")
        return self.prompt_tokens

    def interrupt_requested(self) -> bool:
        return bool(
            self.turn_control is not None
            and self.interactive_turn_id
            and self.turn_control.interrupt_requested(self.interactive_turn_id)
        )

    def retry_notice(self, attempt: int, attempts: int, delay: int, error: object) -> None:
        emit_runtime_event(
            self.event_sink,
            "provider.stream.retry",
            attempt=attempt,
            max_attempts=attempts,
            delay_seconds=delay,
            error=str(error),
        )

    def request_messages(self) -> list:
        if not self.planning:
            return self.messages
        instruction = (
            "Plan Mode: inspect with read-only tools and work out a plan. Do not modify files or run shell commands. "
            "When the plan is ready, call ExitPlanMode with the full plan so the user can approve it; "
            "do not just describe the plan in text."
        )
        if self.messages and self.messages[0].get("role") == "system" and isinstance(self.messages[0].get("content"), str):
            return [{**self.messages[0], "content": self.messages[0]["content"] + "\n\n" + instruction}, *self.messages[1:]]
        return [{"role": "system", "content": instruction}, *self.messages]

    def begin_round(self):
        """Before asking the model: honour an interrupt, add finished background work, compact when the context is full."""
        if self.turn_control is not None and self.interactive_turn_id:
            if self.turn_control.interrupt_requested(self.interactive_turn_id):
                self.turn_control.clear_interrupt(self.interactive_turn_id)
                if not tool_runner.apply_pending_steering(
                    self.messages,
                    self.turn_control,
                    self.interactive_turn_id,
                    self.event_sink,
                    self.session_id,
                ):
                    emit_runtime_event(self.event_sink, "turn.interrupted", phase="boundary")
                    if self.session_id:
                        session_store.clear_session_busy(self.session_id, "idle", finish_reason="interrupted")
                    return _Return(self.prompt_tokens)
            else:
                tool_runner.apply_pending_steering(
                    self.messages,
                    self.turn_control,
                    self.interactive_turn_id,
                    self.event_sink,
                    self.session_id,
                )
            self.turn_control.set_phase(self.interactive_turn_id, "model")
        task_notifications = runtime_env.TASK_REGISTRY.drain_notifications(self.session_id)
        if task_notifications:
            notification_text = "\n\n".join(task_notifications)
            self.messages.append({
                "role": "user",
                "content": f"{TASK_NOTIFICATION_LEAD}\n\n{notification_text}",
            })
            emit_runtime_event(self.event_sink, "task.notifications", count=len(task_notifications))
            if self.session_id:
                session_store.log_event(self.session_id, "task.notifications", {
                    "count": len(task_notifications),
                    "preview": notification_text[:1000],
                })
        if self.session_id:
            session_store.set_session_busy(self.session_id, "assistant", model=self.model, message_count=len(self.messages))
        emit_runtime_event(self.event_sink, "session.status", status="assistant", model=self.model, message_count=len(self.messages))
        # Estimate before the first provider request as local/vLLM endpoints may omit usage.
        # The estimate is scaled by the ratio the provider's own counts have shown.
        raw_estimate = estimate_messages_tokens(self.messages) + self.fixed_tokens
        estimated_prompt_tokens = compaction_run.calibrated_tokens(self.model, raw_estimate)
        self.pressure_tokens = max(self.prompt_tokens, estimated_prompt_tokens)
        compaction_signature = (len(self.messages), raw_estimate)
        if self.pressure_tokens >= self.threshold and compaction_signature != self.last_compacted_signature:
            emit_runtime_event(
                self.event_sink,
                "compaction.started",
                prompt_tokens=self.pressure_tokens,
                threshold=self.threshold,
                source="provider_usage" if self.prompt_tokens >= estimated_prompt_tokens else "estimate",
            )
            self.reduction = compaction_run.reduce_context(
                self.messages, self.system_prompt, self.model, self.session_id, self.threshold, self.fixed_tokens, quiet=self.quiet,
            )
            self.prompt_tokens = 0
            raw_estimate = estimate_messages_tokens(self.messages) + self.fixed_tokens
            self.last_compacted_signature = (len(self.messages), raw_estimate)
            emit_runtime_event(
                self.event_sink,
                "compaction.completed",
                message_count=len(self.messages),
                estimated_tokens=self.reduction.get("after_tokens"),
                summarized=self.reduction.get("summarized"),
            )
        self.last_request_estimate = raw_estimate

        self.request_started_at = time.monotonic()
        emit_runtime_event(self.event_sink, "provider.request.started", model=self.model, message_count=len(self.messages), tool_count=len(self.active_tools))

    def open_stream(self):
        """Send the request; when the server says the context is too large, compact and send once more."""
        try:
            self.stream = provider_calls.chat_completion_create(
                session_id=self.session_id,
                quiet=self.quiet,
                model=self.model,
                messages=self.request_messages(),
                tools=self.active_tools,
                stream=True,
                stream_options={"include_usage": True},
                should_interrupt=self.request_interrupt,
                on_retry=self.retry_notice,
                **self.request_options,
            )
        except Exception as e:
            if (
                config_store.configured_bool(["provider", "compactOnOverflow"], True)
                and is_context_overflow_error(e)
            ):
                error_info = classify_provider_error(e)
                prune_payload = compaction_run.prune_media_blocks_for_overflow(self.messages)
                if self.session_id:
                    session_store.log_event(
                        self.session_id,
                        "provider.context_overflow",
                        provider_context_overflow_payload(len(self.messages), e, error_info),
                    )
                    if prune_payload["pruned_blocks"]:
                        session_store.log_event(
                            self.session_id,
                            "provider.media_pruned",
                            provider_pruned_payload("context_overflow", prune_payload),
                        )
                    if prune_payload["pruned_text_messages"]:
                        session_store.log_event(
                            self.session_id,
                            "provider.text_pruned",
                            provider_pruned_payload("context_overflow", prune_payload),
                        )
                if not self.quiet:
                    print("\n" + format_cli_context_overflow_retry(), flush=True)
                # The provider counted more tokens than the estimate did.
                compaction_run.raise_token_calibration(self.model)
                emit_runtime_event(self.event_sink, "compaction.started", prompt_tokens=self.pressure_tokens, threshold=self.threshold, source="overflow")
                self.reduction = compaction_run.reduce_context(
                    self.messages, self.system_prompt, self.model, self.session_id, self.threshold, self.fixed_tokens, quiet=self.quiet,
                )
                self.prompt_tokens = 0
                self.last_request_estimate = estimate_messages_tokens(self.messages) + self.fixed_tokens
                emit_runtime_event(
                    self.event_sink,
                    "compaction.completed",
                    message_count=len(self.messages),
                    estimated_tokens=self.reduction.get("after_tokens"),
                    summarized=True,
                )
                self.stream = provider_calls.chat_completion_create(
                    session_id=self.session_id,
                    quiet=self.quiet,
                    model=self.model,
                    messages=self.request_messages(),
                    tools=self.active_tools,
                    stream=True,
                    stream_options={"include_usage": True},
                    should_interrupt=self.request_interrupt,
                    on_retry=self.retry_notice,
                    **self.request_options,
                )
                if self.session_id:
                    session_store.log_event(
                        self.session_id,
                        "provider.context_overflow_recovered",
                        provider_context_overflow_recovered_payload(len(self.messages)),
                    )
                emit_runtime_event(self.event_sink, "provider.context_overflow.recovered", message_count=len(self.messages))
            else:
                if self.session_id:
                    session_store.clear_session_busy(self.session_id, "error", error=str(e))
                emit_runtime_event(self.event_sink, "provider.request.failed", error=str(e))
                raise

    def read_stream(self):
        """Read the reply as it streams, retrying a reply that broke off before showing anything."""
        self.stream_attempt = 1
        self.stream_max_attempts = max(1, config_store.configured_int(["provider", "streamMaxAttempts"], 3))
        self.partial_stream_recovery = False
        cli_prefix_printed = False
        while True:
            if self.turn_control is not None and self.interactive_turn_id:
                self.turn_control.set_stream_closer(
                    self.interactive_turn_id,
                    lambda active_stream=self.stream: provider_calls.close_provider_stream(active_stream),
                )

            def on_first_output(started_at: float = self.request_started_at) -> None:
                elapsed = time.monotonic() - started_at
                if not self.quiet:
                    print("\n" + format_cli_first_token(elapsed), flush=True)
                emit_runtime_event(self.event_sink, "assistant.first_token", elapsed_seconds=elapsed)

            def on_content(delta: str, content_chars: int) -> None:
                nonlocal cli_prefix_printed
                if not self.quiet and not cli_prefix_printed:
                    print(format_assistant_stream_prefix(runtime_env.APP_NAME), end="", flush=True)
                    cli_prefix_printed = True
                emit_runtime_event(self.event_sink, "assistant.delta", delta=delta, content_chars=content_chars)
                if not self.quiet:
                    print(delta, end="", flush=True)

            def on_debug_chunk(payload: dict[str, object]) -> None:
                if (
                    self.session_id
                    and os.environ.get("ANVIL_CODE_STREAM_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
                ):
                    session_store.log_event(self.session_id, "provider.stream_chunk", payload)

            try:
                self.stream_result = consume_provider_stream(
                    self.stream,
                    object_get=object_get,
                    delta_text=provider_calls._delta_text,
                    on_first_output=on_first_output,
                    on_content=on_content,
                    on_reasoning=lambda delta: emit_runtime_event(self.event_sink, "assistant.reasoning", delta=delta),
                    on_debug_chunk=on_debug_chunk,
                    should_interrupt=(
                        lambda: bool(
                            self.turn_control is not None
                            and self.interactive_turn_id
                            and self.turn_control.interrupt_requested(self.interactive_turn_id)
                        )
                    ),
                    close_stream=lambda active_stream=self.stream: provider_calls.close_provider_stream(active_stream),
                    first_chunk_timeout=float(self.stream_limits["first_token"]),
                    idle_timeout=float(self.stream_limits["idle"]),
                )
            except StreamConsumptionError as stream_error:
                self.stream_result = stream_error.result
                self.interrupted_now = bool(
                    self.turn_control is not None
                    and self.interactive_turn_id
                    and self.turn_control.interrupt_requested(self.interactive_turn_id)
                )
                flow = self.handle_stream_failure(on_content, on_first_output, stream_error)
                if flow is _CONTINUE:
                    continue
            finally:
                if self.turn_control is not None and self.interactive_turn_id:
                    self.turn_control.set_stream_closer(self.interactive_turn_id, None)
            break

    def handle_stream_failure(self, on_content, on_first_output, stream_error):
        """A stream that failed: stop if the user interrupted, retry if nothing was shown, otherwise keep what arrived."""
        if self.interrupted_now:
            self.stream_result.interrupted = True
        elif not self.stream_result.visible_output and self.stream_attempt < self.stream_max_attempts:
            delay = min(4, 2 ** (self.stream_attempt - 1))
            if self.session_id:
                session_store.log_event(self.session_id, "provider.stream_retry", {
                    "attempt": self.stream_attempt,
                    "max_attempts": self.stream_max_attempts,
                    "delay_seconds": delay,
                    "error": str(stream_error.cause),
                })
            emit_runtime_event(
                self.event_sink,
                "provider.stream.retry",
                attempt=self.stream_attempt,
                max_attempts=self.stream_max_attempts,
                delay_seconds=delay,
                error=str(stream_error.cause),
            )
            provider_calls.close_provider_stream(self.stream)
            time.sleep(delay)
            self.stream_attempt += 1
            try:
                if self.stream_attempt >= self.stream_max_attempts and self.stream_max_attempts > 1:
                    # Last attempt: ask for the complete answer in one
                    # piece. This gets through where streaming does not
                    # (for example a proxy that holds back partial data).
                    emit_runtime_event(
                        self.event_sink,
                        "provider.stream.nonstreaming",
                        timeout_seconds=self.stream_limits["request"],
                    )
                    if self.session_id:
                        session_store.log_event(self.session_id, "provider.stream_nonstreaming_attempt", {"attempt": self.stream_attempt})
                    self.stream = tool_runner.completion_as_stream(provider_calls.chat_completion_create(
                        session_id=self.session_id,
                        quiet=self.quiet,
                        model=self.model,
                        messages=self.request_messages(),
                        tools=self.active_tools,
                        stream=False,
                        should_interrupt=self.request_interrupt,
                        on_retry=self.retry_notice,
                        **self.request_options,
                    ))
                else:
                    self.stream = provider_calls.chat_completion_create(
                        session_id=self.session_id,
                        quiet=self.quiet,
                        model=self.model,
                        messages=self.request_messages(),
                        tools=self.active_tools,
                        stream=True,
                        stream_options={"include_usage": True},
                        should_interrupt=self.request_interrupt,
                        on_retry=self.retry_notice,
                        **self.request_options,
                    )
            except Exception as retry_error:
                if self.session_id:
                    session_store.clear_session_busy(self.session_id, "error", error=str(retry_error))
                    session_store.log_event(self.session_id, "provider.stream_retry_failed", {
                        "attempt": self.stream_attempt,
                        "max_attempts": self.stream_max_attempts,
                        "error": str(retry_error),
                    })
                emit_runtime_event(
                    self.event_sink,
                    "provider.stream.failed",
                    attempt=self.stream_attempt,
                    error=str(retry_error),
                )
                raise
            return _CONTINUE
        elif self.stream_result.text and not self.stream_result.tool_calls and self.partial_recoveries < self.partial_recovery_limit:
            self.partial_recoveries += 1
            self.messages.append({"role": "assistant", "content": self.stream_result.text})
            self.messages.append({
                "role": "user",
                "content": (
                "The previous response stream was interrupted. Continue exactly where it stopped. "
                "Do not repeat completed text. Do not repeat completed tool actions."
                ),
            })
            self.partial_stream_recovery = True
            if self.session_id:
                session_store.log_event(self.session_id, "provider.stream_partial_recovery", {
                    "content_chars": len(self.stream_result.text),
                    "error": str(stream_error.cause),
                })
            emit_runtime_event(
                self.event_sink,
                "provider.stream.partial_recovery",
                content_chars=len(self.stream_result.text),
            )
        elif self.stream_result.reasoning_text and not self.stream_result.tool_calls:
            self.stream_result.text = self.stream_result.reasoning_text
            if not self.stream_result.first_output_seen:
                on_first_output()
                self.stream_result.first_output_seen = True
            on_content(self.stream_result.text, len(self.stream_result.text))
            emit_runtime_event(
                self.event_sink,
                "provider.stream.reasoning_recovery",
                reasoning_chars=len(self.stream_result.reasoning_text),
            )
        else:
            if self.session_id:
                session_store.log_event(
                    self.session_id,
                    "provider.stream_failed",
                    provider_stream_failed_payload(
                        stream_error.cause,
                        classify_provider_error(stream_error.cause),
                    ),
                )
                session_store.clear_session_busy(self.session_id, "error", error=str(stream_error.cause))
            emit_runtime_event(self.event_sink, "provider.stream.failed", error=str(stream_error.cause))
            raise stream_error.cause from stream_error

    def absorb_stream_result(self):
        """Take over what the stream produced: text, tool calls, token counts, an interruption."""
        self.text = self.stream_result.text
        self.reasoning_text = self.stream_result.reasoning_text
        self.content_chunks = self.stream_result.content_chunks
        self.reasoning_chunks = self.stream_result.reasoning_chunks
        self.tool_call_chunks = self.stream_result.tool_call_chunks
        self.empty_chunks = self.stream_result.empty_chunks
        self.tc_map = self.stream_result.tool_calls
        self.finish_reason = self.stream_result.finish_reason
        self.first_token_seen = self.stream_result.first_output_seen
        stream_interrupted = self.stream_result.interrupted
        usage_prompt = self.stream_result.usage.prompt_tokens
        usage_completion = self.stream_result.usage.completion_tokens
        usage_total = self.stream_result.usage.total_tokens
        if usage_prompt:
            self.prompt_tokens = usage_prompt
            self.total_prompt_tokens += usage_prompt
            if not self.partial_stream_recovery:
                compaction_run.record_token_calibration(self.model, usage_prompt, self.last_request_estimate)
        if usage_completion:
            self.total_completion_tokens += usage_completion
        if usage_total:
            self.total_tokens += usage_total

        if self.partial_stream_recovery:
            return _CONTINUE

        if (
            self.turn_control is not None
            and self.interactive_turn_id
            and self.turn_control.interrupt_requested(self.interactive_turn_id)
        ):
            stream_interrupted = True

        if stream_interrupted:
            f"msg-{uuid4().hex[:12]}"
            if self.text:
                self.messages.append({"role": "assistant", "content": self.text})
            emit_runtime_event(
                self.event_sink,
                "turn.interrupted",
                phase="model",
                content_chars=len(self.text),
            )
            self.turn_control.clear_interrupt(self.interactive_turn_id)
            if tool_runner.apply_pending_steering(
                self.messages,
                self.turn_control,
                self.interactive_turn_id,
                self.event_sink,
                self.session_id,
            ):
                return _CONTINUE
            if self.session_id:
                session_store.clear_session_busy(self.session_id, "idle", finish_reason="interrupted")
            return _Return(self.prompt_tokens)

    def retry_empty_answer(self):
        """The model reasoned but answered nothing: ask once more without streaming."""
        if not self.text and not self.tcs and self.reasoning_text:
            emit_runtime_event(self.event_sink, "provider.stream.reasoning_recovery_retry", reasoning_chars=len(self.reasoning_text))
            if self.session_id:
                session_store.log_event(self.session_id, "provider.stream_reasoning_retry", {
                    "reasoning_chars": len(self.reasoning_text),
                    "finish_reason": self.finish_reason,
                })
            try:
                response = provider_calls.chat_completion_create(
                    session_id=self.session_id,
                    quiet=self.quiet,
                    model=self.model,
                    messages=self.request_messages(),
                    tools=self.active_tools,
                    stream=False,
                    **self.request_options,
                )
                retry_text, retry_tcs, retry_finish_reason, retry_prompt, retry_completion, retry_total = (
                    extract_non_stream_assistant_response(response)
                )
                if retry_prompt:
                    self.prompt_tokens = retry_prompt
                    self.total_prompt_tokens += retry_prompt
                if retry_completion:
                    self.total_completion_tokens += retry_completion
                if retry_total:
                    self.total_tokens += retry_total
                if retry_finish_reason:
                    self.finish_reason = retry_finish_reason
                if retry_tcs:
                    self.tcs = retry_tcs
                    if self.session_id:
                        session_store.log_event(self.session_id, "provider.stream_reasoning_recovered", {
                            "mode": "non_stream_tool_calls",
                            "tool_count": len(self.tcs),
                            "finish_reason": self.finish_reason,
                        })
                elif retry_text:
                    self.text = retry_text
                    if self.session_id:
                        session_store.log_event(self.session_id, "provider.stream_reasoning_recovered", {
                            "mode": "non_stream_content",
                            "content_chars": len(self.text),
                            "finish_reason": self.finish_reason,
                        })
                    if not self.first_token_seen:
                        self.first_token_seen = True
                        self.elapsed = time.monotonic() - self.request_started_at
                        emit_runtime_event(self.event_sink, "assistant.first_token", elapsed_seconds=self.elapsed)
                    emit_runtime_event(self.event_sink, "assistant.delta", delta=self.text, content_chars=len(self.text))
                    if not self.quiet:
                        print(format_assistant_stream_prefix(runtime_env.APP_NAME), end="", flush=True)
                        print(self.text, end="", flush=True)
                else:
                    self.text = self.reasoning_text
                    if self.session_id:
                        session_store.log_event(self.session_id, "provider.stream_reasoning_recovered", {
                            "mode": "reasoning_text_recovery",
                            "reasoning_chars": len(self.reasoning_text),
                            "finish_reason": self.finish_reason,
                        })
                    if not self.first_token_seen:
                        self.first_token_seen = True
                        self.elapsed = time.monotonic() - self.request_started_at
                        emit_runtime_event(self.event_sink, "assistant.first_token", elapsed_seconds=self.elapsed)
                    emit_runtime_event(self.event_sink, "assistant.delta", delta=self.text, content_chars=len(self.text), reasoning_recovery=True)
                    if not self.quiet:
                        print(format_assistant_stream_prefix(runtime_env.APP_NAME), end="", flush=True)
                        print(self.text, end="", flush=True)
            except Exception as e:
                if self.session_id:
                    session_store.log_event(self.session_id, "provider.stream_reasoning_retry_failed", {
                        "error": str(e),
                        "reasoning_chars": len(self.reasoning_text),
                    })
                self.text = self.reasoning_text
                if not self.first_token_seen:
                    self.first_token_seen = True
                    self.elapsed = time.monotonic() - self.request_started_at
                    emit_runtime_event(self.event_sink, "assistant.first_token", elapsed_seconds=self.elapsed)
                emit_runtime_event(self.event_sink, "assistant.delta", delta=self.text, content_chars=len(self.text), reasoning_recovery=True)
                if not self.quiet:
                    print(format_assistant_stream_prefix(runtime_env.APP_NAME), end="", flush=True)
                    print(self.text, end="", flush=True)

    def finish_without_tools(self):
        """No tool call means the turn is over, unless the model claimed a change it never made."""
        if not self.tcs:
            f"msg-{uuid4().hex[:12]}"
            self.elapsed = time.monotonic() - self.request_started_at
            if not self.quiet:
                print()
                print(format_cli_completed(self.elapsed), flush=True)
            self.messages.append({"role": "assistant", "content": self.text or ""})
            if (
                not self.unperformed_change_checked
                and not self.changing_tool_succeeded
                and self.can_change_files
                and tool_runner.claims_a_change(self.text or "")
                # After shell commands the claim may be true (the command did
                # the work). Code shown in the answer is the sign that an edit
                # was described instead of made.
                and (not self.shell_command_ran or "```" in (self.text or ""))
            ):
                # The answer says something was changed, but no tool call that
                # changes anything has succeeded in this turn. Ask once.
                self.unperformed_change_checked = True
                self.messages.append({"role": "user", "content": tool_runner.UNPERFORMED_CHANGE_REMINDER})
                if self.session_id:
                    session_store.log_event(self.session_id, "assistant.unperformed_change_checked", {"content_chars": len(self.text or "")})
                emit_runtime_event(self.event_sink, "assistant.unperformed_change_checked")
                return _CONTINUE
            if tool_runner.apply_pending_steering(
                self.messages,
                self.turn_control,
                self.interactive_turn_id,
                self.event_sink,
                self.session_id,
            ):
                return _CONTINUE
            emit_runtime_event(
                self.event_sink,
                "assistant.completed",
                finish_reason=self.finish_reason,
                content_chars=len(self.text or ""),
                prompt_tokens=self.total_prompt_tokens or self.prompt_tokens,
                completion_tokens=self.total_completion_tokens,
                total_tokens=self.total_tokens or ((self.total_prompt_tokens or self.prompt_tokens) + self.total_completion_tokens),
                elapsed_seconds=self.elapsed,
            )
            if self.session_id:
                session_store.log_event(self.session_id, "assistant.completed", assistant_completed_payload(
                    self.finish_reason,
                    self.text,
                    self.prompt_tokens,
                ))
                session_store.clear_session_busy(self.session_id, "idle", finish_reason=self.finish_reason, prompt_tokens=self.prompt_tokens)
            emit_runtime_event(
                self.event_sink,
                "session.status",
                status="idle",
                finish_reason=self.finish_reason,
                prompt_tokens=self.total_prompt_tokens or self.prompt_tokens,
                completion_tokens=self.total_completion_tokens,
                total_tokens=self.total_tokens or ((self.total_prompt_tokens or self.prompt_tokens) + self.total_completion_tokens),
            )
            return _Return(self.prompt_tokens)

    def run_tool_round(self) -> bool:
        """Record the tool calls, run them, and add their results to the conversation.

        Returns True when the person refused one of them: the turn then ends and waits for them.
        """
        self.messages.append({
            "role": "assistant",
            "content": self.text or "",
            "tool_calls": [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["args"]},
                }
                for tc in self.tcs
            ],
        })
        if self.session_id:
            session_store.log_event(self.session_id, "assistant.tool_calls", assistant_tool_calls_payload(self.tcs, self.prompt_tokens))
        if not self.quiet:
            print("\n" + format_cli_tool_plan(len(self.tcs), time.monotonic() - self.request_started_at), flush=True)
        emit_runtime_event(
            self.event_sink,
            "assistant.tool_calls",
            count=len(self.tcs),
            tools=[str(tc.get("name") or "") for tc in self.tcs],
            prompt_tokens=self.prompt_tokens,
        )

        # 병렬/직렬 도구 실행
        if self.session_id:
            turn_id = f"turn-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
            session_store.set_session_busy(self.session_id, "tools", turn_id=turn_id, tool_count=len(self.tcs))
            session_store.log_event(self.session_id, "turn.started", turn_started_payload(turn_id, self.tcs, self.permission_overlay))
        else:
            turn_id = None
        emit_runtime_event(self.event_sink, "session.status", status="tools", turn_id=turn_id, tool_count=len(self.tcs))
        emit_runtime_event(self.event_sink, "turn.started", turn_id=turn_id, tool_count=len(self.tcs))
        if self.turn_control is not None and self.interactive_turn_id:
            self.turn_control.set_phase(self.interactive_turn_id, "tools")
        tool_results = tool_runner.run_tools_with_parallelism(
            self.tcs,
            self.session_id,
            turn_id,
            self.permission_overlay,
            self.event_sink,
            self.turn_control,
            self.interactive_turn_id,
        )

        for tc, result in tool_results:
            preview = tool_call_preview(tc["args"] or "{}")
            label = format_tool_run_header(str(tc.get("name") or ""), preview)
            if not self.quiet:
                print(f"\n{label}")

            result_summary = tool_result_summary(result)
            status = tool_result_status(result)
            is_err = status == "failed"
            lines = result_summary["lines"]
            str(result_summary["preview"])
            if is_err:
                if not self.quiet:
                    print(format_tool_error_line(lines[1] if len(lines) > 1 else ""))
                if self.session_id:
                    lines[1] if len(lines) > 1 else ""
            else:
                if not self.quiet:
                    print(format_tool_result_preview(lines))

            self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

        for tc, result_message in zip(self.tcs, self.messages[-len(self.tcs):], strict=False):
            if file_tools._tool_failed(result_message.get("content")):
                continue
            if str(tc.get("name") or "") in tool_runner.FILE_CHANGING_TOOLS:
                self.changing_tool_succeeded = True
            elif str(tc.get("name") or "") == "Bash":
                self.shell_command_ran = True
        round_signature = _tool_round_signature(self.tcs, self.messages[-len(self.tcs):])
        self.recent_round_signatures.append(round_signature)
        repeat_count = self.recent_round_signatures.count(round_signature)
        self.rounds_since_repeat_nudge += 1
        if (
            repeat_count >= runtime_env.TOOL_REPEAT_NUDGE_AT
            and self.rounds_since_repeat_nudge >= runtime_env.TOOL_REPEAT_NUDGE_AT
            and self.messages
            and self.messages[-1].get("role") == "tool"
        ):
            self.rounds_since_repeat_nudge = 0
            self.messages[-1]["content"] = (
                f"{self.messages[-1]['content']}\n\n"
                f"<system-reminder>You have made this exact tool call {repeat_count} times and got the same result "
                "each time. Repeating it will not change anything. Try a different approach, or if you are blocked, "
                "stop and tell the user what is blocking you.</system-reminder>"
            )
        if any(str(tc.get("name") or "") == "TodoWrite" for tc in self.tcs):
            self.rounds_since_todo_update = 0
        else:
            self.rounds_since_todo_update += 1
        reminder = tool_impls.todo_reminder(self.session_id, self.rounds_since_todo_update)
        if reminder and self.messages and self.messages[-1].get("role") == "tool":
            # Attached to the newest tool result so no extra message is needed.
            self.messages[-1]["content"] = f"{self.messages[-1]['content']}\n\n{reminder}"
            self.rounds_since_todo_update = 0

        if self.session_id:
            changed_files = sorted({
                str(event.get("target") or "")
                for event in snapshot_store._active_snapshot_events(self.session_id)
                if turn_label(event) == turn_id
            })
            session_store.log_event(self.session_id, "turn.completed", turn_completed_payload(turn_id, self.tcs, changed_files))
            session_store.clear_session_busy(self.session_id, "assistant", turn_id=turn_id)
        emit_runtime_event(self.event_sink, "turn.completed", turn_id=turn_id, tool_count=len(self.tcs))
        return any(waits_for_user(result) for _tc, result in tool_results)


def _chat_loop(
    messages: list,
    system_prompt: str,
    model: str = runtime_env.MODEL,
    session_id: str | None = None,
    request_options: dict | None = None,
    max_rounds: int | None = None,
    permission_overlay: dict | None = None,
    openai_tools: list[dict] | None = None,
    quiet: bool = False,
    event_sink=None,
    turn_control: TurnController | None = None,
    interactive_turn_id: str | None = None,
) -> int:
    """에이전트 루프. prompt_tokens를 반환."""
    return ChatTurn(messages, system_prompt, model, session_id, request_options, max_rounds, permission_overlay, openai_tools, quiet, event_sink, turn_control, interactive_turn_id).run()
