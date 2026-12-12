"""Running tool calls: hooks, parallel groups, events, steering."""
from __future__ import annotations

import json
import re
import time
import difflib
from types import SimpleNamespace
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Callable

from anvil_code.frontmatter import (
    agent_tool_names,
)
from anvil_code.provider import (
    object_get,
)
from anvil_code.runtime_control import (
    CancellationToken,
    OperationCancelled,
)
from anvil_code.repl_modes import (
    READ_ONLY_TOOLS,
    permission_mode as repl_permission_mode,
)
from anvil_code.turn_control import TurnController
from anvil_code.tool_execution import (
    parse_tool_args_strict,
    validate_tool_arguments,
    tool_call_preview,
    tool_call_execution_groups,
    tool_completed_payload,
    tool_failed_payload,
    tool_result_status,
    tool_started_payload,
)
from anvil_code.tools.common import PermissionDeniedText, tool_error, tool_success
from anvil_code.app import (
    session_store,
    config_store,
    extension_store,
    permission_gate,
    tool_table,
)
from anvil_code.runtime_events import emit_runtime_event


# ── 병렬/직렬 도구 실행 ───────────────────────────────────────────────────────


FILE_CHANGING_TOOLS = frozenset({"Write", "Edit", "ApplyPatch"})
_CHANGE_CLAIM_RE = re.compile(
    r"(수정|변경|추가|작성|생성|적용|반영|교체|삭제|구현)\s*(을|를)?\s*(했|하였|완료|마쳤|해\s*두|해\s*놓)"
    r"|고쳤|바꿨|바꾸었|만들었|넣었|커밋했|커밋\s*완료"
    r"|\b(?:i(?:'ve| have)?\s+)?(?:fixed|updated|modified|changed|added|created|wrote|edited|renamed|implemented|committed)\b",
    re.IGNORECASE,
)
UNPERFORMED_CHANGE_REMINDER = (
    "<system-reminder>\n방금 답변은 무언가를 수정·추가·실행했다고 말하지만, 이번 차례에 파일을 바꾸거나 명령을 실행한 도구 호출은 "
    "성공한 적이 없습니다. 답변에 코드를 보여 주는 것만으로는 파일이 바뀌지 않습니다.\n"
    "- 실제로 바꾸려던 것이면 지금 Edit, Write 같은 도구를 호출해 수행한 뒤 결과를 보고하세요.\n"
    "- 바꾸지 않는 것이 맞다면(설명만 요청받은 경우 등) 아무것도 바꾸지 않았다고 분명히 답하세요.\n"
    "이 알림은 사용자에게 보이지 않습니다. 알림 자체는 언급하지 마세요.\n</system-reminder>"
)


def claims_a_change(text: str) -> bool:
    """Whether an answer states that something was changed or done."""
    return bool(text and _CHANGE_CLAIM_RE.search(text))


def task_call_is_read_only(call: dict, _tool_def: dict) -> bool:
    """A sub-agent whose own tool list cannot change files may run beside others."""
    if call.get("name") != "Task":
        return False
    try:
        arguments = json.loads(call.get("args") or "{}")
    except (TypeError, ValueError):
        return False
    if not isinstance(arguments, dict) or arguments.get("background"):
        return False
    try:
        agent = extension_store.load_anvil_codes().get(str(arguments.get("agent") or ""))
    except Exception:
        return False
    if not agent:
        return False
    tools = agent_tool_names(agent)
    return bool(tools) and not (set(tools) & FILE_CHANGING_TOOLS)


def _tool_call_execution_groups(tcs: list[dict], tool_map: dict[str, dict] | None = None) -> list[dict[str, object]]:
    return tool_call_execution_groups(
        tcs,
        tool_table.TOOL_MAP if tool_map is None else tool_map,
        task_call_is_read_only,
    )


def _tool_execution_timeout_seconds() -> int:
    return config_store.configured_int(["toolExecution", "timeoutSeconds"], 120)


def execute_tool(
    tc: dict,
    session_id: str | None = None,
    turn_id: str | None = None,
    permission_overlay: dict | None = None,
    event_sink=None,
    cancellation_token: CancellationToken | None = None,
) -> tuple[dict, str]:
    started_at = time.monotonic()
    tool_name = str(tc.get("name") or "")
    args_text = str(tc.get("args") or "")
    preview = tool_call_preview(args_text)
    tool_def = tool_table.TOOL_MAP.get(tool_name)
    if event_sink:
        emit_runtime_event(event_sink, "tool.started", turn_id=turn_id, tool_call_id=tc.get("id"), name=tool_name, preview=preview)
    if session_id:
        session_store.log_event(session_id, "tool.started", tool_started_payload(
            turn_id, tc.get("id"), tool_name, preview, args_text, tool_def
        ))
    inp, argument_error = parse_tool_args_strict(args_text)
    if argument_error is None and tool_def:
        inp, argument_error = validate_tool_arguments(tool_name, tool_def.get("parameters"), inp)
    if session_id:
        inp["__session_id"] = session_id
    if turn_id:
        inp["__turn_id"] = turn_id
    if tc.get("id"):
        inp["__tool_call_id"] = tc.get("id")
    if event_sink:
        inp["__event_sink"] = event_sink
    if cancellation_token is not None:
        inp["__cancellation_token"] = cancellation_token
    try:
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()
        if repl_permission_mode.get() == "plan" and tool_name not in READ_ONLY_TOOLS:
            result = tool_error(PermissionDeniedText(f"Plan mode does not allow {tool_name}."))
        elif tool_def and argument_error:
            # Nothing runs on arguments that are malformed or incomplete.
            result = tool_error(argument_error)
        elif tool_def:
            overlay_token = permission_gate.PERMISSION_OVERLAY.set(permission_overlay)
            try:
                result = tool_def["fn"](inp)
            finally:
                permission_gate.PERMISSION_OVERLAY.reset(overlay_token)
        else:
            available = sorted(tool_table.TOOL_MAP)
            close = difflib.get_close_matches(tool_name, available, n=1, cutoff=0.5)
            hint = f" '{close[0]}'을(를) 의도하셨나요?" if close else ""
            result = tool_error(f"알 수 없는 도구 '{tool_name}'.{hint} 사용할 수 있는 도구: {', '.join(available)}")
        if not isinstance(result, str):
            result = tool_success(json.dumps(result, ensure_ascii=False, default=str))
    except OperationCancelled as exc:
        result = tool_error(f"도구 실행이 취소되었습니다: {exc}")
    except Exception as exc:
        result = tool_error(f"{tool_name or 'tool'} 실행 예외: {type(exc).__name__}: {exc}")
        if session_id:
            session_store.log_event(session_id, "tool.exception", {
                "turn_id": turn_id,
                "tool_call_id": tc.get("id"),
                "name": tool_name,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    suppress_terminal_event = cancellation_token is not None and cancellation_token.cancelled
    if session_id:
        duration_ms = int((time.monotonic() - started_at) * 1000)
        status = tool_result_status(result)
        if status == "failed" and not suppress_terminal_event:
            if event_sink:
                emit_runtime_event(event_sink, "tool.failed", turn_id=turn_id, tool_call_id=tc.get("id"), name=tool_name, preview=preview, duration_ms=duration_ms, result=result)
            session_store.log_event(session_id, "tool.failed", tool_failed_payload(
                turn_id, tc.get("id"), tool_name, preview, duration_ms, result
            ))
        elif not suppress_terminal_event:
            if event_sink:
                emit_runtime_event(event_sink, "tool.completed", turn_id=turn_id, tool_call_id=tc.get("id"), name=tool_name, preview=preview, duration_ms=duration_ms, result=result)
            session_store.log_event(session_id, "tool.completed", tool_completed_payload(
                turn_id, tc.get("id"), tool_name, preview, duration_ms, result
            ))
    elif event_sink and not suppress_terminal_event:
        duration_ms = int((time.monotonic() - started_at) * 1000)
        status = tool_result_status(result)
        emit_runtime_event(
            event_sink,
            "tool.failed" if status == "failed" else "tool.completed",
            turn_id=turn_id,
            tool_call_id=tc.get("id"),
            name=tool_name,
            preview=preview,
            duration_ms=duration_ms,
            result=result,
        )
    return tc, result

def run_tools_with_parallelism(
    tcs: list[dict],
    session_id: str | None = None,
    turn_id: str | None = None,
    permission_overlay: dict | None = None,
    event_sink=None,
    turn_control: TurnController | None = None,
    interactive_turn_id: str | None = None,
) -> list[tuple[dict, str]]:
    results: list[tuple[dict, str]] = []
    for group_plan in _tool_call_execution_groups(tcs):
        group = list(group_plan.get("calls") or [])
        if group_plan.get("mode") == "parallel" and len(group) > 1:
            timeout_seconds = _tool_execution_timeout_seconds()
            group_started_at = time.monotonic()
            ex = ThreadPoolExecutor(max_workers=len(group))
            cancellation_tokens = [CancellationToken() for _ in group]
            interrupt_callbacks: list[Callable[[], None]] = []
            if turn_control is not None and interactive_turn_id:
                for token in cancellation_tokens:
                    def callback(active_token: CancellationToken = token) -> None:
                        active_token.cancel("steering interrupt")
                    interrupt_callbacks.append(callback)
                    turn_control.add_interrupt_callback(interactive_turn_id, callback)
            futures = {
                ex.submit(
                    copy_context().run,
                    execute_tool,
                    t,
                    session_id,
                    turn_id,
                    permission_overlay,
                    event_sink,
                    cancellation_tokens[i],
                ): i
                for i, t in enumerate(group)
            }
            group_results: list[tuple[dict, str] | None] = [None] * len(group)
            try:
                done, not_done = wait(futures, timeout=timeout_seconds)
                for fut in done:
                    group_results[futures[fut]] = fut.result()
                if not_done:
                    for fut in not_done:
                        index = futures[fut]
                        tc = group[index]
                        cancellation_tokens[index].cancel(f"timeout after {timeout_seconds}s")
                        fut.cancel()
                        tool_name = str(tc.get("name") or "")
                        preview = tool_call_preview(str(tc.get("args") or ""))
                        duration_ms = int((time.monotonic() - group_started_at) * 1000)
                        result = tool_error(
                            f"도구 실행이 {timeout_seconds}초를 초과해 중단되었습니다: {tool_name} {preview}".strip()
                        )
                        if event_sink:
                            emit_runtime_event(
                                event_sink,
                                "tool.failed",
                                turn_id=turn_id,
                                tool_call_id=tc.get("id"),
                                name=tool_name,
                                preview=preview,
                                duration_ms=duration_ms,
                                result=result,
                                timeout=True,
                            )
                        if session_id:
                            session_store.log_event(session_id, "tool.failed", tool_failed_payload(
                                turn_id, tc.get("id"), tool_name, preview, duration_ms, result
                            ))
                        group_results[index] = (tc, result)
                    wait(not_done, timeout=1.0)
            finally:
                if turn_control is not None and interactive_turn_id:
                    for callback in interrupt_callbacks:
                        turn_control.remove_interrupt_callback(interactive_turn_id, callback)
                ex.shutdown(wait=False, cancel_futures=True)
            results.extend(item for item in group_results if item is not None)
        else:
            for tc in group:
                cancellation_token = CancellationToken()
                def interrupt_callback(active_token: CancellationToken = cancellation_token) -> None:
                    active_token.cancel("steering interrupt")
                if turn_control is not None and interactive_turn_id:
                    turn_control.add_interrupt_callback(interactive_turn_id, interrupt_callback)
                try:
                    results.append(execute_tool(
                        tc,
                        session_id,
                        turn_id,
                        permission_overlay,
                        event_sink,
                        cancellation_token,
                    ))
                finally:
                    if turn_control is not None and interactive_turn_id:
                        turn_control.remove_interrupt_callback(interactive_turn_id, interrupt_callback)

    return results


def apply_pending_steering(
    messages: list,
    turn_control: TurnController | None,
    interactive_turn_id: str | None,
    event_sink=None,
    session_id: str | None = None,
) -> int:
    """Append queued steering at a safe model/tool boundary."""
    if turn_control is None or not interactive_turn_id:
        return 0
    queued = turn_control.drain_steering(interactive_turn_id)
    for item in queued:
        text = item.text.strip()
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        emit_runtime_event(
            event_sink,
            "steering.applied",
            steering_id=item.id,
            text=text,
        )
        if session_id:
            session_store.log_event(session_id, "steering.applied", {
                "steering_id": item.id,
                "text": text,
            })
    return len(queued)


def completion_as_stream(response: object) -> list:
    """Present a complete (non-streamed) answer in the shape the stream reader expects."""
    choices = object_get(response, "choices") or []
    if not choices:
        raise RuntimeError("The model server returned an empty response.")
    choice = choices[0]
    message = object_get(choice, "message")
    tool_calls = []
    for index, call in enumerate(object_get(message, "tool_calls") or []):
        function = object_get(call, "function")
        tool_calls.append(SimpleNamespace(
            index=index,
            id=object_get(call, "id"),
            type="function",
            function=SimpleNamespace(
                name=object_get(function, "name"),
                arguments=object_get(function, "arguments"),
            ),
        ))
    delta = SimpleNamespace(
        content=object_get(message, "content"),
        reasoning=object_get(message, "reasoning"),
        reasoning_content=object_get(message, "reasoning_content"),
        tool_calls=tool_calls or None,
    )
    finish = object_get(choice, "finish_reason") if choice is not None else None
    chunks = [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish or "stop")])]
    usage = object_get(response, "usage")
    if usage:
        chunks.append(SimpleNamespace(usage=usage, choices=[]))
    return chunks


