"""Context window sizing, token estimates and conversation compaction."""
from __future__ import annotations

import math

from anvil_code.compaction import (
    compact_tool_result_text,
    compaction_completed_payload,
    compaction_failed_payload,
    compaction_started_payload,
    content_text_for_token_estimate,
    estimate_messages_tokens,
    estimate_text_tokens,
    summary_source_messages,
    trim_summary_lines_to_token_budget,
    trim_tail_to_token_budget,
    last_user_request_text,
    tool_result_cap_for_budget,
)
from anvil_code.cli_ui import (
    format_cli_compaction_completed,
    format_cli_compaction_failed,
    format_cli_compaction_started,
)
from anvil_code.frontmatter import (
    agent_request_options,
)
from anvil_code.media_pruning import (
    prune_media_blocks_for_overflow as package_prune_media_blocks_for_overflow,
)
from anvil_code.provider import (
    auto_compact_threshold,
    context_window_size,
)
from anvil_code.app import (
    runtime_env,
    session_store,
    config_store,
    extension_store,
    provider_calls,
)


# ── Auto-Compaction (Source-Code services/compact/autoCompact.ts 기반) ────────

# Every model is treated as a 240k-token window; there is no per-model table.
# A different size is only used when the config sets one on purpose
# (provider.contextWindows or provider.defaultContextWindow).
_CONTEXT_WINDOWS: dict[str, int] = {}
_DEFAULT_CONTEXT_WINDOW = 240_000
MAX_OUTPUT_TOKENS_FOR_SUMMARY = 4_000
_RESERVED_OUTPUT_TOKENS = 16_000
AUTOCOMPACT_BUFFER = 24_000
TOKEN_CALIBRATION: dict[str, float] = {}
_TOKEN_CALIBRATION_RANGE = (0.6, 3.0)
_COMPACTION_SUMMARY_PREFIX = "[이전 대화 요약]"
_DEFAULT_TAIL_MAX_TOKENS = 40_000
_COMPACTION_REQUEST_HEADING = "[현재 진행 중인 사용자 요청 원문]"
_COMPACTION_ACK_TEXT = "이전 대화 내용을 확인했습니다. 계속 진행하겠습니다."

_COMPACT_SUMMARY_REQUIREMENTS = """Your summary must include:
1. Primary Request and Intent: all of the user's explicit requests and intents
2. Key Technical Concepts: technologies, frameworks, patterns discussed
3. Files and Code Sections: specific files examined/modified/created with code snippets
4. Errors and Fixes: all errors encountered and how they were resolved
5. Problem Solving: problems solved and ongoing work
6. All User Messages: list ALL user messages verbatim
7. Pending Tasks: tasks explicitly requested but not yet completed
8. Current Work: what was being worked on immediately before this summary

Be thorough. Future work will continue from this summary without access to the original conversation."""

_COMPACT_SYSTEM_PROMPT = f"""CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.
Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions.

{_COMPACT_SUMMARY_REQUIREMENTS}"""

def get_context_window_size(model: str) -> int:
    try:
        provider = config_store.load_config().get("provider", {})
    except Exception:
        provider = {}
    return context_window_size(
        model,
        provider,
        _CONTEXT_WINDOWS,
        _DEFAULT_CONTEXT_WINDOW,
    )

def get_auto_compact_threshold(model: str) -> int:
    try:
        provider = config_store.load_config().get("provider", {})
    except Exception:
        provider = {}
    return auto_compact_threshold(
        model,
        provider,
        _CONTEXT_WINDOWS,
        _DEFAULT_CONTEXT_WINDOW,
        _RESERVED_OUTPUT_TOKENS,
        AUTOCOMPACT_BUFFER,
    )


def compaction_agent_summary_settings(default_model: str) -> tuple[str, str, dict, str]:
    try:
        agent = extension_store.load_anvil_codes().get("compaction")
    except Exception:
        agent = None
    if not agent:
        return _COMPACT_SYSTEM_PROMPT, default_model, {}, "inline"
    prompt = f"""CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.
You are using Anvil Code's dedicated compaction agent path.

# Compaction Agent Instructions
{agent.prompt}

# Summary Requirements
{_COMPACT_SUMMARY_REQUIREMENTS}"""
    return prompt, extension_store._agent_model(agent, default_model), agent_request_options(agent), str(agent.path)


def is_compaction_summary_message(message: dict) -> bool:
    if message.get("role") != "user":
        return False
    content = message.get("content")
    return isinstance(content, str) and content.startswith(_COMPACTION_SUMMARY_PREFIX)


def recent_tail_messages(messages: list, tail_turns: int) -> list:
    non_system = [m for m in messages if m.get("role") != "system"]
    if tail_turns <= 0:
        return []
    user_seen = 0
    first_user_index: int | None = None
    start: int | None = None
    for i in range(len(non_system) - 1, -1, -1):
        if non_system[i].get("role") == "user" and not is_compaction_summary_message(non_system[i]):
            user_seen += 1
            first_user_index = i
            if user_seen >= tail_turns:
                start = i
                break
    if start is None:
        start = first_user_index
    if start is None:
        # A long task that was already compacted has no user message left in
        # the list: its request lives beside the summary. The recent work is
        # everything after that summary.
        for i in range(len(non_system) - 1, -1, -1):
            if is_compaction_summary_message(non_system[i]):
                start = i + 1
                if start < len(non_system) and non_system[start].get("content") == _COMPACTION_ACK_TEXT:
                    start += 1
                break
    return non_system[start:] if start is not None else []


def _pinned_request_from_summary(message: dict) -> str:
    """The request text a previous compaction stored beside its summary."""
    content = str(message.get("content") or "")
    start = content.find(_COMPACTION_REQUEST_HEADING)
    if start < 0:
        return ""
    text = content[start + len(_COMPACTION_REQUEST_HEADING):]
    end = text.rfind("\n\n[최근 작업")
    return (text[:end] if end >= 0 else text).strip()


def extract_prior_compaction_summaries(messages: list) -> tuple[list[str], list]:
    summaries: list[str] = []
    remaining: list = []
    for message in messages:
        if isinstance(message, dict) and is_compaction_summary_message(message):
            content = str(message.get("content") or "")
            summary_text = content[len(_COMPACTION_SUMMARY_PREFIX):].strip()
            pinned_at = summary_text.find(_COMPACTION_REQUEST_HEADING)
            if pinned_at >= 0:
                summary_text = summary_text[:pinned_at].strip()
            if summary_text:
                summaries.append(summary_text)
            continue
        remaining.append(message)
    return summaries, remaining


def prune_media_blocks_for_overflow(messages: list) -> dict[str, int]:
    text_limit = config_store.configured_int(["provider", "overflowTextMaxChars"], 12_000)
    return package_prune_media_blocks_for_overflow(messages, text_limit)


def token_calibration(model: str) -> float:
    """Ratio of the provider's real prompt tokens to the local estimate."""
    return TOKEN_CALIBRATION.get(model, 1.0)


def record_token_calibration(model: str, provider_prompt_tokens: int, estimated_tokens: int) -> float:
    low, high = _TOKEN_CALIBRATION_RANGE
    if provider_prompt_tokens > 0 and estimated_tokens >= 500:
        observed = min(high, max(low, provider_prompt_tokens / estimated_tokens))
        previous = TOKEN_CALIBRATION.get(model)
        # Move most of the way to the newest measurement; one odd reading
        # should not swing the threshold.
        TOKEN_CALIBRATION[model] = observed if previous is None else previous * 0.3 + observed * 0.7
    return token_calibration(model)


def raise_token_calibration(model: str, factor: float = 1.25) -> float:
    """The provider rejected a request the estimate called safe: count higher."""
    _low, high = _TOKEN_CALIBRATION_RANGE
    TOKEN_CALIBRATION[model] = min(high, token_calibration(model) * factor)
    return TOKEN_CALIBRATION[model]


def calibrated_tokens(model: str, estimated_tokens: int) -> int:
    return int(math.ceil(estimated_tokens * token_calibration(model)))


def reduce_context(
    messages: list,
    system_prompt: str,
    model: str,
    session_id: str | None,
    threshold: int,
    fixed_tokens: int = 0,
    quiet: bool = False,
) -> dict[str, object]:
    """Summarize the older conversation and keep the recent work verbatim.

    ``messages`` is updated in place. Old tool output is not cut away on its
    own: the summarizer reads it first, so what mattered is carried forward.
    """
    before = calibrated_tokens(model, estimate_messages_tokens(messages) + fixed_tokens)
    compacted = compact_conversation(messages, system_prompt, model, session_id, quiet=quiet)
    messages.clear()
    messages.extend(compacted)
    return {
        "before_tokens": before,
        "after_tokens": calibrated_tokens(model, estimate_messages_tokens(messages) + fixed_tokens),
        "summarized": True,
        "threshold": threshold,
    }


def summary_source_lines(source_messages: list, tool_result_max_chars: int) -> tuple[list[str], int, int]:
    """The conversation as lines for the summary request, with long tool results cut.

    Returns the lines, how many tool results were cut, and how many characters that removed.
    """
    pruned_tool_results = 0
    pruned_tool_chars = 0
    conv_lines = []
    for m in source_messages:
        if m["role"] == "system":
            continue
        content = m.get("content") or ""
        if isinstance(content, str):
            if m.get("role") == "tool":
                content, pruned, omitted = compact_tool_result_text(content, tool_result_max_chars)
                if pruned:
                    pruned_tool_results += 1
                    pruned_tool_chars += omitted
            conv_lines.append(f"[{m['role'].upper()}]: {content}")
        elif isinstance(content, list):
            parts = []
            for b in content:
                if isinstance(b, dict):
                    if b.get("type") == "text":
                        parts.append(b.get("text", ""))
                    elif b.get("type") == "tool_result":
                        tool_text, pruned, omitted = compact_tool_result_text(
                            b.get("content", ""),
                            tool_result_max_chars,
                        )
                        if pruned:
                            pruned_tool_results += 1
                            pruned_tool_chars += omitted
                        parts.append(f"[도구 결과]: {tool_text}")
            conv_lines.append(f"[{m['role'].upper()}]: " + "\n".join(parts))
    return conv_lines, pruned_tool_results, pruned_tool_chars


def _request_outside_tail(messages: list, tail: list) -> str:
    """A request that is no longer in the kept tail is restated next to the
    summary, so the model never loses what it was asked to do."""
    tail_ids = {id(message) for message in tail}
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        if is_compaction_summary_message(message):
            # Compacted before within the same task: carry its request forward.
            return _pinned_request_from_summary(message)
        if id(message) not in tail_ids:
            return last_user_request_text([message], is_compaction_summary_message)
        return ""
    return ""


def _summary_token_budget(summary_model: str, summary_system_prompt: str, prior_summaries: list[str], configured: int) -> int:
    """The summary request must itself fit the summary model's window."""
    room = (
        get_context_window_size(summary_model)
        - MAX_OUTPUT_TOKENS_FOR_SUMMARY
        - estimate_text_tokens(summary_system_prompt)
        - sum(estimate_text_tokens(text) for text in prior_summaries)
        - 2_000
    )
    room = int(room / max(1.0, token_calibration(summary_model)))
    if configured <= 0 or configured > room:
        return max(1_000, room)
    return configured


def _tool_result_cap(source_messages: list, summary_max_tokens: int, configured: int) -> int:
    """Tool output goes to the summarizer whole when it fits; otherwise every
    result is shortened to the largest size that fits."""
    tool_lengths: list[int] = []
    other_chars = 0
    for m in source_messages:
        content = m.get("content") or ""
        if m.get("role") == "tool" and isinstance(content, str):
            tool_lengths.append(len(content))
        elif m.get("role") != "system":
            other_chars += len(content_text_for_token_estimate(content)) + 16
    return tool_result_cap_for_budget(tool_lengths, other_chars, summary_max_tokens, configured)


def _summary_request_text(prior_summaries: list[str], conversation_text: str) -> str:
    """What the summarizer is asked: a fresh summary, or earlier summaries merged with the new part."""
    if not prior_summaries:
        return f"다음 대화를 요약해주세요:\n\n{conversation_text}"
    prior_text = "\n\n".join(f"[기존 요약 {i}]\n{summary}" for i, summary in enumerate(prior_summaries, 1))
    return (
        "기존 압축 요약을 먼저 반영한 뒤, 이어지는 새 대화 내용을 통합해서 하나의 최신 요약으로 갱신해주세요.\n\n"
        f"{prior_text}\n\n[새로 요약할 대화]\n{conversation_text}"
    )


def _kept_without_summary(source_messages: list, prior_summaries: list[str], current_request: str) -> tuple[str, str]:
    """No summary is available. Keep every request the user made and the
    recent work; the tail starts at a safe boundary, so no tool result
    is left without the call that produced it."""
    requests = [
        last_user_request_text([m], is_compaction_summary_message, 2_000)
        for m in source_messages
        if m.get("role") == "user" and not is_compaction_summary_message(m)
    ]
    retained_lines = ["(요약을 만들지 못해 이전 대화의 세부 내용은 생략되었습니다.)"]
    retained_lines.extend(prior_summaries)
    if requests:
        retained_lines.append("[이전 사용자 요청]")
        retained_lines.extend(f"- {text}" for text in requests[-10:] if text)
    retained_request = "" if any(current_request == text for text in requests[-10:]) else current_request
    return "\n".join(retained_lines), retained_request


def compact_conversation(
    messages: list,
    system_prompt: str,
    model: str = runtime_env.MODEL,
    session_id: str | None = None,
    quiet: bool = False,
) -> list:
    if not quiet:
        print("\n" + format_cli_compaction_started(), end="", flush=True)

    compaction_system_prompt, compaction_model, compaction_request_options, compaction_agent_source = (
        compaction_agent_summary_settings(model)
    )
    tail_turns = config_store.configured_int(["compaction", "tailTurns"], 2)
    tail_max_tokens = config_store.configured_int(["compaction", "tailMaxTokens"], _DEFAULT_TAIL_MAX_TOKENS)
    tail = recent_tail_messages(messages, tail_turns)
    untrimmed_tail_count = len(tail)
    tail = trim_tail_to_token_budget(tail, tail_max_tokens)
    tail_token_estimate = estimate_messages_tokens(tail)
    source_messages = summary_source_messages(messages, tail)
    prior_summaries, source_messages = extract_prior_compaction_summaries(source_messages)
    tool_result_max_chars = config_store.configured_int(["compaction", "toolResultMaxChars"], 4_000)
    summary_max_tokens = config_store.configured_int(["compaction", "summaryMaxTokens"], 0)
    current_request = _request_outside_tail(messages, tail)
    summary_max_tokens = _summary_token_budget(compaction_model, compaction_system_prompt, prior_summaries, summary_max_tokens)
    tool_result_max_chars = _tool_result_cap(source_messages, summary_max_tokens, tool_result_max_chars)
    if session_id:
        start_payload = compaction_started_payload(
            len(messages),
            tail_turns,
            tail_max_tokens,
            tool_result_max_chars,
            summary_max_tokens,
            len(tail),
            tail_token_estimate,
            max(0, untrimmed_tail_count - len(tail)),
            len(prior_summaries),
            model,
            compaction_model,
            compaction_agent_source,
        )
        session_store.log_event(session_id, "compaction.started", start_payload)
    conv_lines, pruned_tool_results, pruned_tool_chars = summary_source_lines(source_messages, tool_result_max_chars)

    conv_lines, omitted_summary_blocks, summary_source_token_estimate = trim_summary_lines_to_token_budget(
        list(filter(None, conv_lines)),
        summary_max_tokens,
    )
    conversation_text = "\n\n".join(conv_lines)
    summary_input = _summary_request_text(prior_summaries, conversation_text)

    try:
        response = provider_calls.chat_completion_create(
            session_id=session_id,
            quiet=quiet,
            model=compaction_model,
            messages=[
                {"role": "system", "content": compaction_system_prompt},
                {"role": "user", "content": summary_input},
            ],
            max_tokens=MAX_OUTPUT_TOKENS_FOR_SUMMARY,
            stream=False,
            **compaction_request_options,
        )
        summary = response.choices[0].message.content or "(요약 실패)"
        if not quiet:
            print(" " + format_cli_compaction_completed(len(messages)))
        if session_id:
            completed_payload = compaction_completed_payload(
                len(source_messages),
                len(tail),
                tail_token_estimate,
                len(prior_summaries),
                pruned_tool_results,
                pruned_tool_chars,
                omitted_summary_blocks,
                summary_source_token_estimate,
                compaction_model,
                compaction_agent_source,
                summary,
            )
            session_store.log_event(session_id, "compaction.completed", completed_payload)
        return _compacted_messages(system_prompt, summary, current_request, tail, tail_turns)
    except Exception as e:
        if not quiet:
            print(" " + format_cli_compaction_failed(e))
        if session_id:
            failed_payload = compaction_failed_payload(e)
            session_store.log_event(session_id, "compaction.failed", failed_payload)
        retained_text, retained_request = _kept_without_summary(source_messages, prior_summaries, current_request)
        return _compacted_messages(system_prompt, retained_text, retained_request, tail, tail_turns)


def _compacted_messages(
    system_prompt: str,
    summary: str,
    current_request: str,
    tail: list,
    tail_turns: int,
) -> list:
    parts = [f"{_COMPACTION_SUMMARY_PREFIX}\n{summary}"]
    if current_request:
        parts.append(f"{_COMPACTION_REQUEST_HEADING}\n{current_request}")
    parts.append(f"[최근 작업(최대 {tail_turns}개 턴)은 원문으로 보존됩니다.]")
    compacted = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    # When the kept tail resumes mid-turn with an assistant message, an extra
    # acknowledgement would put two assistant messages in a row.
    if not tail or tail[0].get("role") != "assistant":
        compacted.append({"role": "assistant", "content": _COMPACTION_ACK_TEXT})
    return compacted + tail
