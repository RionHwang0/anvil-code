"""Conversation compaction helpers for Anvil Code."""
from __future__ import annotations

import json
import math


def content_text_for_token_estimate(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block.get("text") or ""))
                elif "content" in block:
                    parts.append(str(block.get("content") or ""))
                else:
                    parts.append(json.dumps(block, ensure_ascii=False, sort_keys=True))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False, sort_keys=True)
    return str(content)


MESSAGE_OVERHEAD_TOKENS = 4
WIDE_CHAR_TOKENS = 1.0


def text_token_estimate(text: str) -> float:
    """Token estimate that does not undercount Korean, Chinese or Japanese text.

    ASCII averages about four characters per token; a Hangul syllable or CJK
    character is usually a token of its own. Multi-byte characters are counted
    from the UTF-8 size, which keeps this fast on large transcripts.
    """
    if not text:
        return 0.0
    chars = len(text)
    try:
        extra_bytes = len(text.encode("utf-8", "surrogatepass")) - chars
    except UnicodeError:
        extra_bytes = 0
    # Three-byte characters (Hangul, most CJK) contribute two extra bytes each.
    wide = min(chars, extra_bytes / 2)
    return (chars - wide) / 4 + wide * WIDE_CHAR_TOKENS


def tool_calls_text_for_token_estimate(tool_calls: object) -> str:
    """Tool call names and arguments are sent to the model and must be counted."""
    if not isinstance(tool_calls, list):
        return ""
    parts: list[str] = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
        if isinstance(function, dict):
            name, arguments = function.get("name"), function.get("arguments")
        else:
            name, arguments = getattr(function, "name", ""), getattr(function, "arguments", "")
        parts.append(f"{name or ''} {arguments or ''}")
    return "\n".join(parts)


def estimate_message_tokens(message: dict) -> int:
    role = str(message.get("role") or "")
    content = content_text_for_token_estimate(message.get("content"))
    calls = tool_calls_text_for_token_estimate(message.get("tool_calls"))
    total = text_token_estimate(role) + text_token_estimate(content) + text_token_estimate(calls)
    return max(1, math.ceil(total) + (MESSAGE_OVERHEAD_TOKENS if calls else 0))


def estimate_messages_tokens(messages: list) -> int:
    return sum(estimate_message_tokens(message) for message in messages if isinstance(message, dict))


def turn_groups(messages: list) -> list[list[dict]]:
    groups: list[list[dict]] = []
    current: list[dict] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "user":
            if current:
                groups.append(current)
            current = [message]
        elif current:
            current.append(message)
        else:
            groups.append([message])
    if current:
        groups.append(current)
    return groups


def trim_tail_to_token_budget(tail: list, max_tokens: int) -> list:
    if max_tokens <= 0 or not tail:
        return tail
    groups = turn_groups(tail)
    kept: list[list[dict]] = []
    total = 0
    for group in reversed(groups):
        group_tokens = estimate_messages_tokens(group)
        if kept and total + group_tokens > max_tokens:
            break
        kept.insert(0, group)
        total += group_tokens
    selected = [message for group in kept for message in group]
    if total > max_tokens:
        # One request followed by many tool rounds is a single turn. Keep only
        # its most recent rounds; the earlier ones go to the summary.
        selected = trim_messages_to_token_budget(selected, max_tokens)
    return selected


def trim_messages_to_token_budget(messages: list, max_tokens: int) -> list:
    """Keep the newest messages within budget, starting at a safe boundary.

    The kept part never starts with a tool result, so every tool result still
    follows the assistant message that requested it. The newest round is kept
    even when it alone is over budget.
    """
    if max_tokens <= 0 or not messages:
        return messages
    total = 0
    start = len(messages)
    for index in range(len(messages) - 1, -1, -1):
        total += estimate_message_tokens(messages[index])
        if total > max_tokens and start < len(messages):
            break
        start = index
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    if start >= len(messages):
        # Everything in budget was tool output: fall back to the last request
        # for tools together with its results.
        start = len(messages) - 1
        while start > 0 and messages[start].get("role") == "tool":
            start -= 1
    return messages[start:]


def last_user_request_text(messages: list, is_summary, max_chars: int = 8_000) -> str:
    """The newest real user message, so a compacted context keeps the request."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user" or is_summary(message):
            continue
        text = content_text_for_token_estimate(message.get("content")).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[: max_chars // 2] + "\n...\n" + text[-(max_chars // 2):]
        return text
    return ""


def compact_tool_result_text(text: object, max_chars: int) -> tuple[str, bool, int]:
    """Shorten one tool result for the summary request, keeping both ends."""
    rendered = str(text or "")
    if max_chars <= 0 or len(rendered) <= max_chars:
        return rendered, False, 0
    head = rendered[: max_chars * 2 // 3]
    tail = rendered[-(max_chars // 3):] if max_chars >= 3 else ""
    omitted = len(rendered) - len(head) - len(tail)
    return (
        f"{head}\n...[tool output pruned for compaction: omitted {omitted} chars]...\n{tail}",
        True,
        omitted,
    )


TOOL_RESULT_CAP_STEPS = (128_000, 64_000, 32_000, 16_000, 8_000)


def tool_result_cap_for_budget(result_lengths: list[int], other_tokens: int, max_tokens: int, floor_chars: int) -> int:
    """Largest per-result size at which the summary request still fits.

    Returns 0 when every tool result fits in full. The summarizer should see
    tool output whole whenever the window allows: a value in the middle of a
    file cannot be carried into the summary once it has been cut away.
    """
    def fits(cap: int) -> bool:
        chars = sum(length if cap <= 0 else min(length, cap) for length in result_lengths)
        # Tool output is counted at one token per character here, the cost of
        # Korean text, so the request cannot come out larger than planned.
        return other_tokens + chars <= max_tokens

    if max_tokens <= 0 or fits(0):
        return 0
    for cap in TOOL_RESULT_CAP_STEPS:
        if cap > floor_chars and fits(cap):
            return cap
    return max(1, floor_chars)


def estimate_text_tokens(text: str) -> int:
    return max(1, math.ceil(text_token_estimate(text)))


def trim_summary_lines_to_token_budget(lines: list[str], max_tokens: int) -> tuple[list[str], int, int]:
    if max_tokens <= 0 or not lines:
        return lines, 0, estimate_text_tokens("\n\n".join(lines)) if lines else 0
    kept: list[str] = []
    total = 0
    omitted = 0
    for line in reversed(lines):
        line_tokens = estimate_text_tokens(line)
        if kept and total + line_tokens > max_tokens:
            omitted += 1
            continue
        kept.insert(0, line)
        total += line_tokens
    if omitted:
        marker = f"[older conversation omitted before compaction summary: {omitted} message blocks over token budget]"
        kept.insert(0, marker)
        total += estimate_text_tokens(marker)
    return kept, omitted, total


def summary_source_messages(messages: list, tail: list) -> list:
    if not tail:
        return messages
    tail_ids = {id(m) for m in tail}
    return [m for m in messages if id(m) not in tail_ids]


def compaction_started_payload(
    message_count: int,
    tail_turns: int,
    tail_max_tokens: int,
    tool_result_max_chars: int,
    summary_max_tokens: int,
    tail_message_count: int,
    tail_token_estimate: int,
    tail_trimmed_messages: int,
    prior_summary_count: int,
    model: str,
    summary_model: str,
    compaction_agent_source: str,
) -> dict[str, object]:
    return {
        "message_count": message_count,
        "tail_turns": tail_turns,
        "tail_max_tokens": tail_max_tokens,
        "tool_result_max_chars": tool_result_max_chars,
        "summary_max_tokens": summary_max_tokens,
        "tail_message_count": tail_message_count,
        "tail_token_estimate": tail_token_estimate,
        "tail_trimmed_messages": tail_trimmed_messages,
        "prior_summary_count": prior_summary_count,
        "model": model,
        "summary_model": summary_model,
        "compaction_agent_source": compaction_agent_source,
    }


def compaction_completed_payload(
    source_message_count: int,
    tail_message_count: int,
    tail_token_estimate: int,
    prior_summary_count: int,
    pruned_tool_results: int,
    pruned_tool_chars: int,
    summary_omitted_blocks: int,
    summary_source_token_estimate: int,
    summary_model: str,
    compaction_agent_source: str,
    summary: str,
) -> dict[str, object]:
    return {
        "source_message_count": source_message_count,
        "tail_message_count": tail_message_count,
        "tail_token_estimate": tail_token_estimate,
        "prior_summary_count": prior_summary_count,
        "pruned_tool_results": pruned_tool_results,
        "pruned_tool_chars": pruned_tool_chars,
        "summary_omitted_blocks": summary_omitted_blocks,
        "summary_source_token_estimate": summary_source_token_estimate,
        "summary_model": summary_model,
        "compaction_agent_source": compaction_agent_source,
        "summary_chars": len(summary),
    }


def compaction_failed_payload(error: object) -> dict[str, object]:
    return {"error": str(error)}
