"""Tool execution formatting helpers for Anvil Code."""
from __future__ import annotations

import json
import re
from collections.abc import Callable


def bash_request_from_input(
    inp: dict,
    cwd: str,
    default_timeout: int | float,
    path_expander: Callable[[str], str],
) -> dict[str, object]:
    command = str(inp.get("command") or "")
    workdir = path_expander(str(inp.get("workdir") or cwd))
    try:
        timeout = float(inp.get("timeout") or default_timeout)
    except Exception:
        timeout = float(default_timeout)
    return {
        "command": command,
        "workdir": workdir,
        "timeout": timeout,
        "session_id": inp.get("__session_id"),
        "tool_call_id": inp.get("__tool_call_id"),
        "turn_id": inp.get("__turn_id"),
        "event_sink": inp.get("__event_sink"),
        "run_in_background": bool(inp.get("run_in_background")),
        "cancellation_token": inp.get("__cancellation_token"),
    }


def bash_elapsed_ms(started_at: float, now: float) -> int:
    return max(0, int((now - started_at) * 1000))


def bash_timeout_message(timeout: float) -> str:
    return f"명령이 {timeout}초 타임아웃을 초과했습니다."


def parse_tool_args(args_json: str) -> dict:
    try:
        parsed = json.loads(args_json or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_tool_args_strict(args_json: str) -> tuple[dict, str | None]:
    """Parse tool arguments; the second value explains what is wrong, if anything."""
    text = (args_json or "").strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, (
            f"도구 인자가 올바른 JSON이 아닙니다 ({exc.msg}, 위치 {exc.pos}). "
            "인자 전체를 하나의 JSON 객체로 다시 보내세요. 문자열 안의 따옴표와 줄바꿈은 이스케이프해야 합니다."
        )
    if not isinstance(parsed, dict):
        return {}, "도구 인자는 JSON 객체여야 합니다(예: {\"file_path\": \"...\"})."
    return parsed, None


_JSON_TYPE_NAMES = {"string": "문자열", "number": "숫자", "integer": "정수", "boolean": "true/false", "array": "배열", "object": "객체"}


def _coerce_argument(value: object, expected: str) -> tuple[object, bool]:
    """Return (value, ok). Harmless mismatches a model often makes are converted."""
    if expected == "string":
        if isinstance(value, str):
            return value, True
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value), True
        return value, False
    if expected in {"number", "integer"}:
        if isinstance(value, bool):
            return value, False
        if isinstance(value, (int, float)):
            return value, True
        if isinstance(value, str):
            try:
                number = float(value)
            except ValueError:
                return value, False
            return (int(number) if number.is_integer() else number), True
        return value, False
    if expected == "boolean":
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
            return value.strip().lower() == "true", True
        return value, False
    if expected == "array":
        if isinstance(value, list):
            return value, True
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                return value, False
            return (parsed, True) if isinstance(parsed, list) else (value, False)
        return value, False
    if expected == "object":
        return value, isinstance(value, dict)
    return value, True


def validate_tool_arguments(name: str, parameters: object, arguments: dict) -> tuple[dict, str | None]:
    """Check arguments against the tool's schema before the tool runs.

    A call with a missing required argument or a misnamed one must fail with a
    message the model can act on; running it anyway produces a plausible but
    wrong result (for example a directory listing instead of a file).
    """
    if not isinstance(parameters, dict):
        return arguments, None
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        return arguments, None
    required = [str(item) for item in parameters.get("required") or []]
    given = {key: value for key, value in arguments.items() if not str(key).startswith("__")}
    cleaned = dict(arguments)
    problems: list[str] = []
    missing = [key for key in required if key not in given or given[key] is None or given[key] == ""]
    unknown = [key for key in given if key not in properties]
    if missing:
        problems.append("필수 인자가 없습니다: " + ", ".join(missing))
    if unknown and (missing or parameters.get("additionalProperties") is False):
        problems.append("알 수 없는 인자: " + ", ".join(unknown))
    for key, value in given.items():
        spec = properties.get(key)
        expected = spec.get("type") if isinstance(spec, dict) else None
        if not isinstance(expected, str) or value is None:
            continue
        converted, ok = _coerce_argument(value, expected)
        if not ok:
            problems.append(f"{key}: {_JSON_TYPE_NAMES.get(expected, expected)} 형식이어야 합니다")
            continue
        cleaned[key] = converted
        allowed = spec.get("enum")
        if isinstance(allowed, list) and converted not in allowed:
            problems.append(f"{key}: {', '.join(map(str, allowed))} 중 하나여야 합니다")
    if not problems:
        return cleaned, None
    usage = ", ".join(f"{key}{'(필수)' if key in required else ''}" for key in properties)
    return cleaned, f"{name} 호출 인자가 잘못되었습니다. " + "; ".join(problems) + f". 사용할 수 있는 인자: {usage}"


TEXT_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_text_tool_calls(text: str, known_tools: set[str]) -> tuple[str, list[dict[str, str]]]:
    """Recover tool calls a model wrote into its answer text.

    Some servers pass ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``
    through as plain content instead of structured calls. Returns the text
    without those blocks and the calls, or the text unchanged when no block
    names a known tool.
    """
    if "<tool_call>" not in text:
        return text, []
    calls: list[dict[str, str]] = []
    for index, match in enumerate(TEXT_TOOL_CALL_RE.finditer(text)):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        name = str(payload.get("name") or "")
        arguments = payload.get("arguments", payload.get("parameters", {}))
        if name not in known_tools:
            continue
        if isinstance(arguments, str):
            args_text = arguments
        else:
            args_text = json.dumps(arguments if isinstance(arguments, dict) else {}, ensure_ascii=False)
        calls.append({"id": f"text-call-{index}", "name": name, "args": args_text})
    if not calls:
        return text, []
    return TEXT_TOOL_CALL_RE.sub("", text).strip(), calls


def tool_call_preview(args_json: str) -> str:
    inp = parse_tool_args(args_json)
    if inp.get("agent") and inp.get("task"):
        return f"{inp.get('agent')}: {inp.get('task')}"[:60]
    return str(
        inp.get("command") or inp.get("file_path") or
        inp.get("pattern") or inp.get("query") or inp.get("path") or
        inp.get("task") or inp.get("old_str") or inp.get("new_str") or ""
    )[:60]


def tool_error_text(result: str) -> str:
    lines = result.split("\n")
    return lines[1] if len(lines) > 1 else result[:300]


def tool_result_summary(result: str, max_preview_chars: int = 1_000, max_preview_lines: int = 8) -> dict[str, object]:
    lines = result.split("\n")
    return {
        "is_error": result.startswith("<tool_error>"),
        "lines": lines,
        "preview": "\n".join(lines[:max_preview_lines])[:max_preview_chars],
    }


def tool_result_status(result: str) -> str:
    return "failed" if result.startswith("<tool_error>") else "completed"


def tool_result_line_count(result: str) -> int:
    return len((result or "").splitlines())


def tool_call_execution_groups(
    tcs: list[dict],
    tool_map: dict[str, dict],
    call_is_safe=None,
) -> list[dict[str, object]]:
    """Group consecutive calls that may run at the same time.

    A tool is concurrent when its definition says so. ``call_is_safe`` can also
    allow a single call of an otherwise serial tool (a read-only sub-agent).
    """
    def safe(call: dict) -> bool:
        tool_def = tool_map.get(str(call.get("name") or ""))
        if not tool_def:
            return False
        if tool_def.get("concurrent_safe"):
            return True
        return bool(call_is_safe and call_is_safe(call, tool_def))

    groups: list[dict[str, object]] = []
    index = 0
    while index < len(tcs):
        if not safe(tcs[index]):
            groups.append({"mode": "serial", "calls": [tcs[index]]})
            index += 1
            continue
        calls = []
        while index < len(tcs) and safe(tcs[index]):
            calls.append(tcs[index])
            index += 1
        groups.append({"mode": "parallel" if len(calls) > 1 else "serial", "calls": calls})
    return groups


def tool_started_payload(
    turn_id: str | None,
    tool_call_id: object,
    name: str,
    preview: str,
    args_text: str,
    tool_def: dict | None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "turn_id": turn_id,
        "tool_call_id": tool_call_id,
        "name": name,
        "preview": preview,
        "args_chars": len(args_text),
        "concurrent_safe": bool(tool_def.get("concurrent_safe")) if tool_def else False,
    }
    return payload


def tool_completed_payload(
    turn_id: str | None,
    tool_call_id: object,
    name: str,
    preview: str,
    duration_ms: int,
    result: str,
) -> dict[str, object]:
    return {
        "turn_id": turn_id,
        "tool_call_id": tool_call_id,
        "name": name,
        "preview": preview,
        "duration_ms": duration_ms,
        "result_chars": len(result),
        "result_lines": tool_result_line_count(result),
    }


def tool_failed_payload(
    turn_id: str | None,
    tool_call_id: object,
    name: str,
    preview: str,
    duration_ms: int,
    result: str,
) -> dict[str, object]:
    return {
        **tool_completed_payload(turn_id, tool_call_id, name, preview, duration_ms, result),
        "error": tool_error_text(result),
    }


def edit_fuzzy_matched_payload(file_path: str, score: float | None, old_str: str, match_old: str) -> dict[str, object]:
    return {
        "target": file_path,
        "score": score,
        "old_chars": len(old_str or ""),
        "matched_chars": len(match_old or ""),
    }


def tool_selection_applied_payload(model: str, tools: list[str], warnings: list[str]) -> dict[str, object]:
    return {
        "model": model,
        "tools": tools,
        "warnings": warnings,
    }


def format_write_result_message(
    file_path: str,
    line_count: int,
    snapshot_step_id: str | None,
    diagnostics_text: str,
    diff: str,
    diff_formatter,
) -> str:
    lines = [f"파일 저장 완료: {file_path} ({line_count}줄)"]
    if snapshot_step_id:
        lines.append(f"Snapshot: {snapshot_step_id}")
    if diagnostics_text:
        lines.append(diagnostics_text)
    msg = "\n".join(lines)
    if diff:
        msg += "\n\nDiff:\n" + diff_formatter(diff)
    return msg


def format_edit_result_message(
    file_path: str,
    replacement_count: int,
    fuzzy_score: float | None,
    snapshot_step_id: str | None,
    diagnostics_text: str,
    diff: str,
    diff_formatter,
) -> str:
    lines = [f"수정 완료 ({replacement_count}곳 교체): {file_path}"]
    if fuzzy_score is not None:
        lines.append(f"Fuzzy match applied: score={fuzzy_score:.3f}")
    if snapshot_step_id:
        lines.append(f"Snapshot: {snapshot_step_id}")
    if diagnostics_text:
        lines.append(diagnostics_text)
    msg = "\n".join(lines)
    if diff:
        msg += "\n\nDiff:\n" + diff_formatter(diff)
    return msg


def format_apply_patch_result_message(
    target_paths: list[str],
    snapshot_step_ids: list[str],
    diagnostics_text: str,
) -> str:
    lines = [
        f"패치 적용 완료: {len(target_paths)}개 파일",
        "Targets:",
        *[f"  - {path}" for path in target_paths],
    ]
    if snapshot_step_ids:
        lines.append("Snapshots:")
        lines.extend(f"  - {step_id}" for step_id in snapshot_step_ids)
    if diagnostics_text:
        lines.append(diagnostics_text)
    return "\n".join(lines)
