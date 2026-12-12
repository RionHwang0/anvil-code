"""Provider stream parsing independent from CLI and TUI presentation."""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any, Callable, Iterable, Iterator


@dataclass
class StreamUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class StreamResult:
    text: str = ""
    reasoning_text: str = ""
    tool_calls: dict[int, dict[str, str]] = field(default_factory=dict)
    finish_reason: str | None = None
    content_chunks: int = 0
    reasoning_chunks: int = 0
    tool_call_chunks: int = 0
    empty_chunks: int = 0
    first_output_seen: bool = False
    interrupted: bool = False
    usage: StreamUsage = field(default_factory=StreamUsage)

    @property
    def visible_output(self) -> bool:
        return bool(self.text or self.tool_calls)


class StreamConsumptionError(RuntimeError):
    def __init__(self, cause: Exception, result: StreamResult):
        super().__init__(str(cause))
        self.cause = cause
        self.result = result


class StreamStalledError(TimeoutError):
    """The provider sent nothing for longer than the allowed time."""

    def __init__(self, seconds: float, started: bool):
        self.seconds = seconds
        self.started = started
        phase = "stopped sending" if started else "sent no response"
        super().__init__(f"The model server {phase} for {int(seconds)}s (request timed out).")


class _StreamInterrupted(Exception):
    """The user interrupted while the reader was waiting for data."""


def watched_chunks(
    stream: Iterable[Any],
    *,
    first_chunk_timeout: float | None,
    idle_timeout: float | None,
    should_interrupt: Callable[[], bool] | None = None,
    close_stream: Callable[[], None] | None = None,
    poll_seconds: float = 0.1,
) -> Iterator[Any]:
    """Yield stream chunks while watching for silence and for an interrupt.

    A blocked network read cannot be cancelled from another thread, and closing
    the connection does not reliably wake it. The read therefore runs on a
    helper thread; this side waits with a timeout, so a silent server or an
    interrupt is noticed within ``poll_seconds`` and the caller moves on. The
    abandoned reader ends when the connection closes or its own timeout fires.
    """
    chunks: queue.Queue[tuple[str, Any]] = queue.Queue()
    # The reader fetches one chunk per permit, so it never runs ahead of the
    # consumer: chunk N+1 is requested only after chunk N has been handled.
    permits = threading.Semaphore(0)
    abandoned = threading.Event()

    def reader() -> None:
        try:
            iterator = iter(stream)
            while True:
                permits.acquire()
                if abandoned.is_set():
                    return
                try:
                    item = next(iterator)
                except StopIteration:
                    chunks.put(("end", None))
                    return
                chunks.put(("chunk", item))
        except BaseException as exc:  # delivered to the consumer
            chunks.put(("error", exc))

    threading.Thread(target=reader, name="anvil-code-stream-reader", daemon=True).start()
    # perf_counter, not monotonic: tests replace time.monotonic with scripted values.
    clock = time.perf_counter
    last_data_at = clock()
    started = False
    try:
        while True:
            permits.release()
            while True:
                try:
                    kind, value = chunks.get(timeout=poll_seconds)
                    break
                except queue.Empty:
                    if should_interrupt and should_interrupt():
                        if close_stream:
                            close_stream()
                        raise _StreamInterrupted() from None
                    limit = idle_timeout if started else first_chunk_timeout
                    if limit and clock() - last_data_at > limit:
                        if close_stream:
                            close_stream()
                        raise StreamStalledError(limit, started) from None
            if kind == "chunk":
                started = True
                last_data_at = clock()
                yield value
            elif kind == "end":
                return
            else:
                raise value
    finally:
        abandoned.set()
        permits.release()


def consume_provider_stream(
    stream: Iterable[Any],
    *,
    object_get: Callable[..., Any],
    delta_text: Callable[..., str],
    on_first_output: Callable[[], None] | None = None,
    on_content: Callable[[str, int], None] | None = None,
    on_reasoning: Callable[[str], None] | None = None,
    on_debug_chunk: Callable[[dict[str, object]], None] | None = None,
    should_interrupt: Callable[[], bool] | None = None,
    close_stream: Callable[[], None] | None = None,
    first_chunk_timeout: float | None = None,
    idle_timeout: float | None = None,
) -> StreamResult:
    """Consume one OpenAI-compatible stream while retaining partial state.

    With ``first_chunk_timeout`` or ``idle_timeout`` set, a server that goes
    silent raises StreamStalledError (inside StreamConsumptionError) instead of
    blocking, and an interrupt is honored while waiting for data.
    """
    result = StreamResult()
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    text_chars = 0

    def materialize_text() -> None:
        result.text = "".join(text_parts)
        result.reasoning_text = "".join(reasoning_parts)

    source: Iterable[Any] = stream
    if first_chunk_timeout or idle_timeout:
        source = watched_chunks(
            stream,
            first_chunk_timeout=first_chunk_timeout,
            idle_timeout=idle_timeout,
            should_interrupt=should_interrupt,
            close_stream=close_stream,
        )

    try:
        for chunk in source:
            if should_interrupt and should_interrupt():
                result.interrupted = True
                if close_stream:
                    close_stream()
                break

            usage = getattr(chunk, "usage", None)
            if usage:
                prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion = int(getattr(usage, "completion_tokens", 0) or 0)
                total = int(getattr(usage, "total_tokens", 0) or 0)
                result.usage = StreamUsage(prompt, completion, total or prompt + completion)

            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            content_delta = delta_text(delta, "content")
            reasoning_delta = delta_text(delta, "reasoning", "reasoning_content")
            delta_tool_calls = object_get(delta, "tool_calls")

            has_output = bool(content_delta or delta_tool_calls)
            if has_output and not result.first_output_seen:
                result.first_output_seen = True
                if on_first_output:
                    on_first_output()

            if content_delta:
                result.content_chunks += 1
                text_parts.append(content_delta)
                text_chars += len(content_delta)
                if on_content:
                    on_content(content_delta, text_chars)
            elif reasoning_delta:
                result.reasoning_chunks += 1
                reasoning_parts.append(reasoning_delta)
                if on_reasoning:
                    on_reasoning(reasoning_delta)
            elif not delta_tool_calls:
                result.empty_chunks += 1

            if delta_tool_calls:
                result.tool_call_chunks += 1
                for tool_call in delta_tool_calls:
                    index = int(object_get(tool_call, "index", 0) or 0)
                    current = result.tool_calls.setdefault(index, {"id": "", "name": "", "args": ""})
                    tool_call_id = object_get(tool_call, "id")
                    function = object_get(tool_call, "function")
                    function_name = object_get(function, "name") if function else None
                    function_arguments = object_get(function, "arguments") if function else None
                    if tool_call_id:
                        current["id"] = str(tool_call_id)
                    if function_name:
                        current["name"] += str(function_name)
                    if function_arguments:
                        current["args"] += str(function_arguments)

            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason:
                result.finish_reason = str(finish_reason)
            if on_debug_chunk:
                on_debug_chunk({
                    "has_content": bool(content_delta),
                    "has_reasoning": bool(reasoning_delta),
                    "has_tool_calls": bool(delta_tool_calls),
                    "finish_reason": finish_reason,
                })
    except _StreamInterrupted:
        result.interrupted = True
    except Exception as exc:
        materialize_text()
        raise StreamConsumptionError(exc, result) from exc
    materialize_text()
    return result
