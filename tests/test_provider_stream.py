"""Reading the model reply: stalls, retries, broken-off answers, interrupts."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from anvil_code import app
import os
from anvil_code.provider_stream import (
    StreamConsumptionError,
    StreamStalledError,
    consume_provider_stream,
    watched_chunks,
)
from anvil_code.turn_control import TurnController

os.environ.setdefault("OPENAI_API_KEY", "test-key")


def test_complete_answer_is_read_like_a_stream():
    call = SimpleNamespace(id="c1", function=SimpleNamespace(name="Read", arguments='{"file_path": "a"}'))
    message = SimpleNamespace(content="읽겠습니다", tool_calls=[call])
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
    )
    from anvil_code.provider_stream import consume_provider_stream

    result = consume_provider_stream(
        app.tool_runner.completion_as_stream(response),
        object_get=app.tool_runner.object_get,
        delta_text=app.provider_calls._delta_text,
    )
    assert result.text == "읽겠습니다" and result.finish_reason == "tool_calls"
    assert result.tool_calls[0] == {"id": "c1", "name": "Read", "args": '{"file_path": "a"}'}
    assert result.usage.prompt_tokens == 10
    with pytest.raises(RuntimeError):
        app.tool_runner.completion_as_stream(SimpleNamespace(choices=[]))


class Chunk:
    usage = None

    def __init__(self, content: str = "", finish_reason: str | None = None, tool_calls=None):
        self.choices = [SimpleNamespace(
            delta=SimpleNamespace(
                content=content or None,
                reasoning=None,
                reasoning_content=None,
                tool_calls=tool_calls,
            ),
            finish_reason=finish_reason,
        )]


def test_stream_retries_before_any_visible_output():
    def broken_stream():
        raise ConnectionError("stream dropped")
        yield  # pragma: no cover

    events = []
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "hello"}]
    with patch.object(
        app.provider_calls,
        "chat_completion_create",
        side_effect=[broken_stream(), [Chunk("recovered", "stop")]],
    ) as create, patch.object(app.snapshot_store.time, "sleep"), \
         patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
        app.chat_loop._chat(messages, "system", openai_tools=[], quiet=True, event_sink=events.append)

    assert create.call_count == 2
    assert messages[-1]["content"] == "recovered"
    assert any(event["type"] == "provider.stream.retry" for event in events)


def test_partial_stream_is_preserved_and_continued_without_tool_replay():
    def partial_stream():
        yield Chunk("partial response", None)
        raise ConnectionError("stream dropped")

    requests = []

    def create(**kwargs):
        requests.append([dict(item) for item in kwargs["messages"]])
        return partial_stream() if len(requests) == 1 else [Chunk(" continued", "stop")]

    events = []
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "hello"}]
    with patch.object(app.provider_calls, "chat_completion_create", side_effect=create), \
         patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
        app.chat_loop._chat(messages, "system", openai_tools=[], quiet=True, event_sink=events.append)

    assert len(requests) == 2
    assert requests[1][-2]["content"] == "partial response"
    assert "Do not repeat completed tool actions" in requests[1][-1]["content"]
    assert messages[-1]["content"] == " continued"
    assert any(event["type"] == "provider.stream.partial_recovery" for event in events)


def stalling(*items, hold=None):
    """Yield the items, then block the way a silent connection does."""
    release = hold or threading.Event()

    def generator():
        yield from items
        release.wait(30)

    return generator(), release


def test_no_first_chunk_is_reported_within_the_limit():
    stream, release = stalling()
    started = time.perf_counter()
    with pytest.raises(StreamStalledError) as caught:
        list(watched_chunks(stream, first_chunk_timeout=0.3, idle_timeout=5, poll_seconds=0.02))
    release.set()
    assert time.perf_counter() - started < 2
    assert caught.value.started is False


def chunk(text=None, finish=None):
    delta = SimpleNamespace(content=text, reasoning=None, reasoning_content=None, tool_calls=None)
    return SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


def consume(stream, **kwargs):
    return consume_provider_stream(
        stream,
        object_get=app.tool_runner.object_get,
        delta_text=app.provider_calls._delta_text,
        **kwargs,
    )


def test_silence_after_some_output_uses_the_idle_limit_and_keeps_the_text():
    stream, release = stalling(chunk("절반까지 "), chunk("쓰다가"))
    with pytest.raises(StreamConsumptionError) as caught:
        consume(stream, first_chunk_timeout=5, idle_timeout=0.3)
    release.set()
    assert isinstance(caught.value.cause, StreamStalledError) and caught.value.cause.started is True
    assert caught.value.result.text == "절반까지 쓰다가"


def test_interrupt_is_honored_while_waiting_for_data():
    stream, release = stalling(chunk("partial"))
    flag = threading.Event()
    threading.Timer(0.2, flag.set).start()
    started = time.perf_counter()
    result = consume(stream, first_chunk_timeout=30, idle_timeout=30, should_interrupt=flag.is_set)
    release.set()
    assert result.interrupted is True and result.text == "partial"
    assert time.perf_counter() - started < 2


def test_a_healthy_stream_is_unchanged_and_read_in_step():
    order = []

    def source():
        for index in range(5):
            order.append(f"produced {index}")
            yield chunk(str(index))

    seen = []
    for item in watched_chunks(source(), first_chunk_timeout=5, idle_timeout=5):
        order.append(f"handled {item.choices[0].delta.content}")
        seen.append(item.choices[0].delta.content)
    assert seen == ["0", "1", "2", "3", "4"]
    # The reader never gets ahead of the consumer.
    assert order[:4] == ["produced 0", "handled 0", "produced 1", "handled 1"]


def no_config():
    return patch.object(app.config_store, "config_candidates", return_value=[]), \
        patch.object(app.config_store, "_workspace_config_candidates", return_value=[])


def test_request_waiting_for_headers_can_be_interrupted():
    release = threading.Event()
    flag = threading.Event()

    def blocked_create(**_kwargs):
        release.wait(30)
        return []

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=blocked_create)))
    threading.Timer(0.2, flag.set).start()
    started = time.perf_counter()
    first, second = no_config()
    with first, second, patch.object(app.runtime_env, "openai_client", return_value=fake_client):
        with pytest.raises(app.provider_calls.ProviderRequestInterrupted):
            app.provider_calls.chat_completion_create(model="m", messages=[], stream=True, should_interrupt=flag.is_set)
    release.set()
    assert time.perf_counter() - started < 2


def test_streaming_requests_carry_time_limits_and_no_hidden_retries():
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return []

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    first, second = no_config()
    with first, second, patch.object(app.runtime_env, "openai_client", return_value=fake_client):
        app.provider_calls.chat_completion_create(model="m", messages=[], stream=True)
        streaming = captured["timeout"]
        app.provider_calls.chat_completion_create(model="m", messages=[], stream=False)
        blocking = captured["timeout"]
    assert streaming.connect == 15 and streaming.read == 180
    assert blocking.read == 600
    with patch.object(app.runtime_env, "OpenAI") as constructor:
        app.runtime_env.new_openai_client("key")
    assert constructor.call_args.kwargs["max_retries"] == 0


def test_turn_retries_a_silent_stream_then_answers():
    requests = []
    releases = []

    def create(**kwargs):
        requests.append(1)
        if len(requests) <= 2:
            stream, release = stalling()
            releases.append(release)
            return stream
        # The last attempt asks for the whole answer without streaming.
        assert kwargs["stream"] is False and "stream_options" not in kwargs
        message = SimpleNamespace(content="정상 응답", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)

    events = []
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]
    first, second = no_config()
    limits = {"connect": 1, "first_token": 0.3, "idle": 0.3, "request": 5}
    with first, second, \
            patch.object(app.provider_calls, "provider_timeouts", return_value=limits), \
            patch.object(app.provider_calls, "chat_completion_create", side_effect=create), \
            patch.object(app.snapshot_store.time, "sleep"):
        app.chat_loop._chat(messages, "s", openai_tools=[], quiet=True, event_sink=events.append)
    for release in releases:
        release.set()
    assert len(requests) == 3
    assert messages[-1] == {"role": "assistant", "content": "정상 응답"}
    retries = [event for event in events if event["type"] == "provider.stream.retry"]
    assert len(retries) == 2 and "sent no response" in retries[0]["error"]


def test_turn_gives_up_on_a_server_that_stays_silent():
    releases = []

    def create(**kwargs):
        if not kwargs["stream"]:
            raise TimeoutError("Request timed out.")
        stream, release = stalling()
        releases.append(release)
        return stream

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]
    first, second = no_config()
    limits = {"connect": 1, "first_token": 0.2, "idle": 0.2, "request": 5}
    started = time.perf_counter()
    with first, second, \
            patch.object(app.provider_calls, "provider_timeouts", return_value=limits), \
            patch.object(app.provider_calls, "chat_completion_create", side_effect=create), \
            patch.object(app.snapshot_store.time, "sleep"):
        with pytest.raises(TimeoutError):
            app.chat_loop._chat(messages, "s", openai_tools=[], quiet=True)
    for release in releases:
        release.set()
    assert len(releases) == 2  # two streamed attempts, then one without streaming
    assert time.perf_counter() - started < 5
    assert "서버 응답이 시간 안에" in app.runtime_env.format_repl_error(StreamStalledError(180, False))


def test_an_answer_that_keeps_breaking_off_is_resumed_only_a_few_times():
    releases = []

    def create(**kwargs):
        stream, release = stalling(chunk("절반까지 "))
        releases.append(release)
        return stream

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]
    first, second = no_config()
    limits = {"connect": 1, "first_token": 0.2, "idle": 0.2, "request": 5}
    with first, second, \
            patch.object(app.provider_calls, "provider_timeouts", return_value=limits), \
            patch.object(app.provider_calls, "chat_completion_create", side_effect=create), \
            patch.object(app.snapshot_store.time, "sleep"):
        with pytest.raises(StreamStalledError):
            app.chat_loop._chat(messages, "s", openai_tools=[], quiet=True)
    for release in releases:
        release.set()
    assert len(releases) == 4  # the first attempt and three resumptions


def test_interrupt_during_the_request_ends_the_turn_cleanly():
    controller = TurnController()
    turn_id = controller.start_turn()
    release = threading.Event()

    def blocked_create(**_kwargs):
        release.wait(30)
        return []

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=blocked_create)))
    events = []
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]
    threading.Timer(0.2, lambda: controller.request_interrupt(turn_id)).start()
    started = time.perf_counter()
    first, second = no_config()
    with first, second, patch.object(app.runtime_env, "openai_client", return_value=fake_client):
        app.chat_loop._chat(
            messages, "s", openai_tools=[], quiet=True, event_sink=events.append,
            turn_control=controller, interactive_turn_id=turn_id,
        )
    release.set()
    assert time.perf_counter() - started < 2
    assert any(event["type"] == "turn.interrupted" for event in events)
    assert messages[-1]["role"] == "user"
