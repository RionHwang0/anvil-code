"""Model requests: retries, stall detection, error classification."""
from __future__ import annotations
from anvil_code.runtime_logging import logger

import threading
import time
from contextvars import copy_context

from anvil_code.cli_ui import (
    format_cli_provider_retry,
)
from anvil_code.provider import (
    classify_provider_error,
    delta_text,
    extract_chat_message_content,
    provider_failed_payload,
    provider_retry_payload,
)
from anvil_code.app import (
    config_store,
    runtime_env,
    session_store,
)


# ── Provider retry/backoff ───────────────────────────────────────────────────


class ProviderRequestInterrupted(BaseException):
    """The user interrupted while the request was waiting for the server.

    Not an Exception subclass: error handling between the request and the agent
    loop must not mistake an interrupt for a provider failure.
    """


def provider_timeouts() -> dict[str, int]:
    """Waiting limits for model requests, in seconds."""
    return {
        "connect": max(1, config_store.configured_int(["provider", "connectTimeoutSeconds"], runtime_env.DEFAULT_CONNECT_TIMEOUT_SECONDS)),
        "first_token": max(1, config_store.configured_int(["provider", "firstTokenTimeoutSeconds"], runtime_env.DEFAULT_FIRST_TOKEN_TIMEOUT_SECONDS)),
        "idle": max(1, config_store.configured_int(["provider", "streamIdleTimeoutSeconds"], runtime_env.DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS)),
        "request": max(1, config_store.configured_int(["provider", "requestTimeoutSeconds"], runtime_env.DEFAULT_REQUEST_TIMEOUT_SECONDS)),
    }


def _call_interruptibly(call, should_interrupt):
    """Run a blocking provider call so an interrupt does not have to wait for it.

    The call runs on a helper thread. When the user interrupts, this returns at
    once; the helper finishes on its own (its network timeout bounds it) and any
    late stream is closed.
    """
    if should_interrupt is None:
        return call()
    outcome: dict[str, object] = {}
    done = threading.Event()

    def run() -> None:
        try:
            outcome["value"] = call()
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            done.set()

    threading.Thread(target=copy_context().run, args=(run,), name="anvil-code-provider-request", daemon=True).start()
    while not done.wait(0.1):
        if should_interrupt():
            def discard_late_result() -> None:
                done.wait()
                close_provider_stream(outcome.get("value"))

            threading.Thread(target=discard_late_result, name="anvil-code-provider-discard", daemon=True).start()
            raise ProviderRequestInterrupted()
    if "error" in outcome:
        raise outcome["error"]  # type: ignore[misc]
    return outcome.get("value")


def chat_completion_create(
    session_id: str | None = None,
    quiet: bool = False,
    should_interrupt=None,
    on_retry=None,
    **kwargs,
):
    attempts = config_store.configured_int(["provider", "maxAttempts"], 3)
    initial_delay = config_store.configured_int(["provider", "initialDelaySeconds"], 1)
    max_delay = config_store.configured_int(["provider", "maxDelaySeconds"], 8)
    attempts = max(1, attempts)
    if "timeout" not in kwargs:
        limits = provider_timeouts()
        # A streaming request must produce its first data within the first-token
        # limit; a request that does not stream may take the full request limit.
        read_limit = limits["first_token"] if kwargs.get("stream") else limits["request"]
        kwargs["timeout"] = runtime_env.ProviderTimeout(float(limits["request"]), connect=float(limits["connect"]), read=float(read_limit))

    for attempt in range(1, attempts + 1):
        try:
            return _call_interruptibly(
                lambda: runtime_env.openai_client(kwargs.get("model")).chat.completions.create(**kwargs),
                should_interrupt,
            )
        except ProviderRequestInterrupted:
            raise
        except Exception as e:
            error_info = classify_provider_error(e)
            retryable = bool(error_info.get("retryable"))
            if not retryable or attempt >= attempts:
                if session_id:
                    session_store.log_event(session_id, "provider.failed", provider_failed_payload(
                        attempt,
                        attempts,
                        e,
                        error_info,
                    ))
                raise

            sleep_for = error_info.get("retry_after_seconds")
            if sleep_for is None:
                sleep_for = min(max_delay, initial_delay * (2 ** (attempt - 1)))
            sleep_for = max(0, int(sleep_for))
            if session_id:
                session_store.log_event(session_id, "provider.retry", provider_retry_payload(
                    attempt,
                    attempts,
                    sleep_for,
                    e,
                    error_info,
                ))
            if callable(on_retry):
                on_retry(attempt, attempts, sleep_for, e)
            if not quiet:
                print("\n" + format_cli_provider_retry(attempt, attempts, sleep_for), flush=True)
            waited = 0.0
            while waited < sleep_for:
                if should_interrupt is not None and should_interrupt():
                    raise ProviderRequestInterrupted() from None
                step = min(0.2, sleep_for - waited)
                time.sleep(step)
                waited += step


def _delta_text(delta: object, *names: str) -> str:
    return delta_text(delta, *names)


def run_model_smoke(model: str, session_id: str | None = None, timeout_seconds: float | None = None) -> str:
    kwargs = {
        "session_id": session_id,
        "model": model,
        "messages": [
            {"role": "system", "content": "Reply with exactly: OK"},
            {"role": "user", "content": "Anvil Code model smoke check."},
        ],
        "temperature": 0,
        "max_tokens": 8,
    }
    if timeout_seconds is not None:
        kwargs["timeout"] = timeout_seconds
    response = chat_completion_create(**kwargs)
    return extract_chat_message_content(response).strip() or "(empty response)"


def close_provider_stream(stream: object) -> None:
    close = getattr(stream, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:
        logger.debug("Provider stream close failed", exc_info=True)
