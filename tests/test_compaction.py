"""Token estimates and compaction of long conversations."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch
from anvil_code import app
from anvil_code.compaction import (
    estimate_message_tokens,
    compact_tool_result_text,
    estimate_text_tokens,
    tool_result_cap_for_budget,
    trim_messages_to_token_budget,
)

os.environ.setdefault("OPENAI_API_KEY", "test-key")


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


def test_chat_compacts_before_first_provider_request():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "x" * 20_000},
    ]
    requests = []

    def create(**kwargs):
        requests.append([dict(item) for item in kwargs["messages"]])
        return [Chunk("done", "stop")]

    compacted = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "summary"},
    ]
    with patch.object(app.compaction_run, "get_auto_compact_threshold", return_value=100), \
         patch.object(app.compaction_run, "compact_conversation", return_value=compacted) as compact, \
         patch.object(app.provider_calls, "chat_completion_create", side_effect=create), \
         patch.object(app.config_store, "config_candidates", return_value=[]), \
         patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
        app.chat_loop._chat(messages, "system", openai_tools=[], quiet=True)

    compact.assert_called_once()
    assert requests[0] == compacted
    assert messages[-1]["content"] == "done"


def test_every_model_uses_the_same_240k_window():
    with patch.object(app.config_store, "load_config", return_value={}):
        for name in ("qwen-3.6-35b", "gpt-4o-mini", "gpt-4", "anything-else"):
            assert app.compaction_run.get_context_window_size(name) == 240_000


def test_korean_text_is_not_counted_as_ascii():
    korean = "퇴직연금 중도인출 신청 서류를 확인합니다. " * 100
    assert estimate_text_tokens(korean) > len(korean) * 0.6
    assert estimate_text_tokens("abcd" * 1000) == 1000


def test_tool_call_arguments_count_toward_the_estimate():
    plain = {"role": "assistant", "content": ""}
    writing = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "type": "function", "function": {"name": "Write", "arguments": "y" * 4000}}],
    }
    assert estimate_message_tokens(writing) > estimate_message_tokens(plain) + 900


def tool_rounds(count, size, start=0):
    messages = []
    for index in range(start, start + count):
        call_id = f"call-{index}"
        messages.append({
            "role": "assistant",
            "content": "reading",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
        })
        messages.append({"role": "tool", "tool_call_id": call_id, "content": "x" * size})
    return messages


def orphan_tool_results(messages):
    known = set()
    orphans = 0
    for message in messages:
        for call in message.get("tool_calls") or []:
            known.add(call["id"])
        if message.get("role") == "tool" and message.get("tool_call_id") not in known:
            orphans += 1
    return orphans


def test_tail_never_starts_with_a_tool_result():
    messages = [{"role": "user", "content": "go"}] + tool_rounds(10, 4000)
    for budget in (500, 1500, 2500, 5000, 9000):
        kept = trim_messages_to_token_budget(messages, budget)
        assert kept and kept[0]["role"] != "tool"
        assert orphan_tool_results(kept) == 0


def test_summary_input_keeps_tool_output_whole_when_it_fits():
    assert tool_result_cap_for_budget([20_000] * 5, 2_000, 150_000, 4_000) == 0
    assert tool_result_cap_for_budget([20_000] * 5, 2_000, 60_000, 4_000) == 8_000
    assert tool_result_cap_for_budget([200_000] * 9, 2_000, 60_000, 4_000) == 4_000
    shortened, pruned, omitted = compact_tool_result_text("a" * 500 + "MIDDLE" + "z" * 500, 300)
    assert pruned and omitted > 600
    assert shortened.startswith("a" * 200) and shortened.endswith("z" * 100)


def summary_response(text="summary"):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def isolated_config():
    return patch.object(app.config_store, "config_candidates", return_value=[]), \
        patch.object(app.config_store, "_workspace_config_candidates", return_value=[])


def test_value_in_the_middle_of_a_file_reaches_the_summarizer():
    hidden = "SECRET_1 = 참나무"
    body = "filler line\n" * 900 + hidden + "\n" + "filler line\n" * 900
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for index in range(12):
        call_id = f"call-{index}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "Read", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": body})
    seen = {}

    def create(**kwargs):
        seen["input"] = kwargs["messages"][1]["content"]
        return summary_response()

    first, second = isolated_config()
    with first, second, patch.object(app.provider_calls, "chat_completion_create", side_effect=create):
        app.compaction_run.compact_conversation(list(messages), "sys", "qwen-3.6-35b", None, quiet=True)
    assert seen["input"].count(hidden) >= 5


def test_one_long_turn_shrinks_and_keeps_the_request():
    request = "모든 파일을 읽고 버그를 고쳐 주세요"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": request}] + tool_rounds(60, 8000)
    before = app.compaction_run.estimate_messages_tokens(messages)
    first, second = isolated_config()
    with first, second, patch.object(app.provider_calls, "chat_completion_create", return_value=summary_response()):
        compacted = app.compaction_run.compact_conversation(list(messages), "sys", "qwen-3.6-35b", None, quiet=True)
    after = app.compaction_run.estimate_messages_tokens(compacted)
    assert before > 100_000
    assert after < 50_000
    assert request in compacted[1]["content"]
    assert orphan_tool_results(compacted) == 0
    roles = [message["role"] for message in compacted]
    for index in range(len(roles) - 1):
        assert not (roles[index] == "assistant" and roles[index + 1] == "assistant")


def test_summary_request_fits_the_summary_models_window():
    messages = [{"role": "system", "content": "sys"}]
    for _ in range(400):
        messages += [{"role": "user", "content": "q" * 400}, {"role": "assistant", "content": "a" * 6000}]
    seen = {}

    def create(**kwargs):
        seen["tokens"] = sum(estimate_text_tokens(item["content"]) for item in kwargs["messages"])
        return summary_response()

    first, second = isolated_config()
    with first, second, \
            patch.object(app.compaction_run, "get_context_window_size", return_value=32_000), \
            patch.object(app.provider_calls, "chat_completion_create", side_effect=create):
        app.compaction_run.compact_conversation(list(messages), "sys", "small-model", None, quiet=True)
    assert seen["tokens"] < 32_000 - 4_000


def test_failed_summary_keeps_requests_and_tool_pairs():
    request = "배포 스크립트를 점검해 주세요"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": request}] + tool_rounds(41, 8000)
    first, second = isolated_config()
    with first, second, patch.object(app.provider_calls, "chat_completion_create", side_effect=RuntimeError("boom")):
        compacted = app.compaction_run.compact_conversation(list(messages), "sys", "qwen-3.6-35b", None, quiet=True)
    assert compacted[0]["role"] == "system" and compacted[1]["role"] == "user"
    assert request in compacted[1]["content"]
    assert orphan_tool_results(compacted) == 0
    assert app.compaction_run.estimate_messages_tokens(compacted) < 50_000


def test_reduce_context_summarizes_in_place():
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}] + tool_rounds(40, 28_000)
    first, second = isolated_config()
    with first, second, patch.object(app.provider_calls, "chat_completion_create", return_value=summary_response()) as create:
        result = app.compaction_run.reduce_context(messages, "sys", "qwen-3.6-35b", None, threshold=200_000)
    assert create.call_count == 1
    assert result["summarized"] is True
    assert result["after_tokens"] < 60_000 < result["before_tokens"]
    assert orphan_tool_results(messages) == 0


def test_provider_usage_calibrates_the_estimate():
    app.compaction_run.TOKEN_CALIBRATION.pop("calibration-model", None)
    assert app.compaction_run.calibrated_tokens("calibration-model", 10_000) == 10_000
    app.compaction_run.record_token_calibration("calibration-model", 18_000, 10_000)
    assert app.compaction_run.calibrated_tokens("calibration-model", 10_000) == 18_000
    app.compaction_run.record_token_calibration("calibration-model", 100, 10)  # too small to trust
    assert app.compaction_run.calibrated_tokens("calibration-model", 10_000) == 18_000
    app.compaction_run.TOKEN_CALIBRATION.pop("calibration-model", None)


def test_default_window_is_240k():
    first, second = isolated_config()
    with first, second:
        assert app.compaction_run.get_context_window_size("qwen-3.6-35b") == 240_000
        assert app.compaction_run.get_auto_compact_threshold("qwen-3.6-35b") == 200_000


def test_second_compaction_in_one_task_keeps_recent_work_and_the_request():
    request = "모든 파일을 읽고 버그를 고쳐 주세요"
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": request}] + tool_rounds(60, 8000)
    first, second = isolated_config()
    with first, second, patch.object(app.provider_calls, "chat_completion_create", return_value=summary_response("first summary")):
        once = app.compaction_run.compact_conversation(list(messages), "sys", "qwen-3.6-35b", None, quiet=True)
        grown = once + tool_rounds(60, 8000, start=100)
        seen = {}

        def create(**kwargs):
            seen["input"] = kwargs["messages"][1]["content"]
            return summary_response("second summary")

        with patch.object(app.provider_calls, "chat_completion_create", side_effect=create):
            twice = app.compaction_run.compact_conversation(list(grown), "sys", "qwen-3.6-35b", None, quiet=True)
    assert "first summary" in seen["input"]
    assert request in twice[1]["content"]
    assert twice[1]["content"].count(request) == 1
    assert twice[-1] is grown[-1]
    assert 20_000 < app.compaction_run.estimate_messages_tokens(twice) < 50_000
    assert orphan_tool_results(twice) == 0
