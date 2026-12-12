"""Provider error classification helpers for Anvil Code."""
from __future__ import annotations

from uuid import uuid4


def provider_int(provider: dict[str, object], key: str, default: int, minimum: int = 1) -> int:
    try:
        parsed = int(provider.get(key, default))
        return parsed if parsed >= minimum else default
    except Exception:
        return default


def provider_config_from_config(config: object) -> dict:
    if not isinstance(config, dict):
        return {}
    provider = config.get("provider")
    return provider if isinstance(provider, dict) else {}


def active_model_from_config(config: object, requested_model: str | None, default_model: str) -> str:
    if requested_model:
        return str(requested_model)
    if isinstance(config, dict):
        model = config.get("model")
        if model:
            return str(model)
    return default_model


def context_window_size(
    model: str,
    provider: object,
    built_in_windows: dict[str, int],
    default_window: int,
) -> int:
    lm = model.lower()
    try:
        if isinstance(provider, dict):
            configured_windows = provider.get("contextWindows")
            if isinstance(configured_windows, dict):
                for key, size in sorted(
                    configured_windows.items(),
                    key=lambda item: len(str(item[0])),
                    reverse=True,
                ):
                    try:
                        parsed = int(size)
                    except Exception:
                        continue
                    if str(key).lower() in lm and parsed > 0:
                        return parsed
            configured_default = provider_int(
                provider,
                "defaultContextWindow",
                default_window,
            )
        else:
            configured_default = default_window
    except Exception:
        configured_default = default_window
    for key, size in sorted(
        built_in_windows.items(),
        key=lambda item: len(str(item[0])),
        reverse=True,
    ):
        if key in lm:
            return size
    return configured_default


def auto_compact_threshold(
    model: str,
    provider: object,
    built_in_windows: dict[str, int],
    default_window: int,
    default_reserved_output_tokens: int,
    default_auto_buffer: int,
) -> int:
    if isinstance(provider, dict):
        reserved_output = provider_int(
            provider,
            "reservedOutputTokens",
            default_reserved_output_tokens,
            minimum=0,
        )
        auto_buffer = provider_int(
            provider,
            "autoCompactBuffer",
            default_auto_buffer,
            minimum=0,
        )
    else:
        reserved_output = default_reserved_output_tokens
        auto_buffer = default_auto_buffer
    window = context_window_size(model, provider, built_in_windows, default_window)
    return max(1, window - max(0, reserved_output) - max(0, auto_buffer))


def format_provider_status(
    model: str,
    provider: object,
    context_window: int,
    auto_compact: int,
    api_key_set: bool,
    base_url_set: bool,
    default_reserved_output_tokens: int,
    default_auto_buffer: int,
) -> str:
    provider_config = provider if isinstance(provider, dict) else {}
    known_provider_keys = {
        "maxAttempts",
        "streamMaxAttempts",
        "initialDelaySeconds",
        "maxDelaySeconds",
        "compactOnOverflow",
        "defaultContextWindow",
        "contextWindows",
        "connectTimeoutSeconds",
        "firstTokenTimeoutSeconds",
        "streamIdleTimeoutSeconds",
        "requestTimeoutSeconds",
        "requestOptions",
        "reservedOutputTokens",
        "autoCompactBuffer",
        "overflowTextMaxChars",
    }
    compatibility_keys = sorted(str(key) for key in provider_config if str(key) not in known_provider_keys)
    compact_on_overflow = provider_config.get("compactOnOverflow", True)
    context_windows = provider_config.get("contextWindows")
    context_window_keys = sorted(str(key) for key in context_windows) if isinstance(context_windows, dict) else []
    lines = [
        "provider status:",
        f"  model: {model}",
        f"  context_window: {context_window}",
        f"  auto_compact_threshold: {auto_compact}",
        f"  api_key: {'set' if api_key_set else 'unset'}",
        f"  base_url: {'configured' if base_url_set else 'unset'}",
        "  retry:",
        f"    maxAttempts: {provider_int(provider_config, 'maxAttempts', 3)}",
        f"    streamMaxAttempts: {provider_int(provider_config, 'streamMaxAttempts', 3)}",
        f"    initialDelaySeconds: {provider_int(provider_config, 'initialDelaySeconds', 1, minimum=0)}",
        f"    maxDelaySeconds: {provider_int(provider_config, 'maxDelaySeconds', 8, minimum=0)}",
        f"    compactOnOverflow: {bool(compact_on_overflow)}",
        "  compaction_reserve:",
        f"    reservedOutputTokens: {provider_int(provider_config, 'reservedOutputTokens', default_reserved_output_tokens, minimum=0)}",
        f"    autoCompactBuffer: {provider_int(provider_config, 'autoCompactBuffer', default_auto_buffer, minimum=0)}",
        f"    overflowTextMaxChars: {provider_int(provider_config, 'overflowTextMaxChars', 12_000, minimum=0)}",
        f"  context_windows: {', '.join(context_window_keys) if context_window_keys else '(built-in only)'}",
    ]
    if compatibility_keys:
        lines.append("  compatibility_keys: " + ", ".join(compatibility_keys))
    return "\n".join(lines)


def exception_status_code(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def retry_after_seconds(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        return int(float(raw)) if raw is not None else None
    except Exception:
        return None


def provider_error_source(exc: Exception) -> str:
    module = exc.__class__.__module__.split(".")[0]
    if module and module not in {"builtins", "__main__"}:
        return module
    return exc.__class__.__name__


def is_context_overflow_error(exc: Exception) -> bool:
    status = exception_status_code(exc)
    message = str(exc).lower()
    overflow_markers = (
        "context length",
        "context_length",
        "maximum context",
        "max context",
        "context window",
        "too many tokens",
        "token limit",
        "tokens exceed",
        "input is too long",
        "request too large",
    )
    return status in {400, 413} and any(marker in message for marker in overflow_markers)


def provider_recovery_action(category: str, retryable: bool) -> str:
    if category == "context_overflow":
        return "compact_and_retry"
    if category == "rate_limit":
        return "wait_and_retry"
    if retryable:
        return "retry_with_backoff"
    return "inspect_error"


def classify_provider_error(exc: Exception) -> dict[str, object]:
    status = exception_status_code(exc)
    message = str(exc).lower()
    category = "unknown"
    retryable = False

    if is_context_overflow_error(exc):
        category = "context_overflow"
    elif status == 429 or "rate limit" in message:
        category = "rate_limit"
        retryable = True
    elif status == 408 or "timeout" in message or "timed out" in message:
        category = "timeout"
        retryable = True
    elif status == 409:
        category = "conflict"
        retryable = True
    elif status is not None and status >= 500:
        category = "server_error"
        retryable = True
    elif "connection" in message:
        category = "connection"
        retryable = True
    elif "overload" in message or "overloaded" in message:
        category = "overloaded"
        retryable = True
    elif "temporarily unavailable" in message or "service unavailable" in message:
        category = "unavailable"
        retryable = True

    retry_after = retry_after_seconds(exc)
    info: dict[str, object] = {
        "provider": provider_error_source(exc),
        "category": category,
        "status": status,
        "retryable": retryable,
    }
    if retry_after is not None:
        info["retry_after_seconds"] = retry_after
    info["action"] = provider_recovery_action(category, retryable)
    return info


def provider_failed_payload(
    attempt: int,
    max_attempts: int,
    error: object,
    error_info: dict[str, object],
) -> dict[str, object]:
    return {
        "attempt": attempt,
        "max_attempts": max_attempts,
        "error": str(error),
        **error_info,
    }


def provider_retry_payload(
    attempt: int,
    max_attempts: int,
    sleep_seconds: int,
    error: object,
    error_info: dict[str, object],
) -> dict[str, object]:
    return {
        "attempt": attempt,
        "max_attempts": max_attempts,
        "sleep_seconds": sleep_seconds,
        "error": str(error),
        **error_info,
    }


def provider_stream_failed_payload(error: object, error_info: dict[str, object]) -> dict[str, object]:
    return {
        "error": str(error),
        **error_info,
    }


def provider_context_overflow_payload(
    message_count: int,
    error: object,
    error_info: dict[str, object],
) -> dict[str, object]:
    return {
        "message_count": message_count,
        "error": str(error),
        **error_info,
    }


def provider_pruned_payload(reason: str, prune_payload: dict[str, object]) -> dict[str, object]:
    return {
        "reason": reason,
        **prune_payload,
    }


def provider_context_overflow_recovered_payload(message_count: int) -> dict[str, object]:
    return {"message_count": message_count}


def object_get(value: object, key: str, default=None):
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def delta_text(delta: object, *names: str) -> str:
    for name in names:
        value = object_get(delta, name)
        if value:
            return str(value)
    return ""


def extract_chat_message_content(response: object) -> str:
    choices = response["choices"] if isinstance(response, dict) else getattr(response, "choices", [])
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else getattr(choice, "message", None)
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(getattr(message, "content", "") or "")


def normalise_tool_call(tool_call: object, index: int = 0) -> dict:
    function = object_get(tool_call, "function") or {}
    return {
        "id": str(object_get(tool_call, "id") or f"call_{uuid4().hex[:12]}"),
        "name": str(object_get(function, "name") or ""),
        "args": str(object_get(function, "arguments") or ""),
        "index": int(object_get(tool_call, "index", index) or index),
    }


def extract_non_stream_assistant_response(response: object) -> tuple[str, list[dict], str | None, int, int, int]:
    choices = response["choices"] if isinstance(response, dict) else getattr(response, "choices", [])
    if not choices:
        return "", [], None, 0, 0, 0
    choice = choices[0]
    message = object_get(choice, "message") or {}
    content = str(object_get(message, "content") or "")
    tool_calls = object_get(message, "tool_calls") or []
    tcs = [normalise_tool_call(tool_call, index) for index, tool_call in enumerate(tool_calls)]
    finish_reason = object_get(choice, "finish_reason")
    usage = object_get(response, "usage") or {}
    prompt_tokens = int(object_get(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(object_get(usage, "completion_tokens", 0) or 0)
    total_tokens = int(object_get(usage, "total_tokens", 0) or 0)
    return content, tcs, str(finish_reason) if finish_reason else None, prompt_tokens, completion_tokens, total_tokens
