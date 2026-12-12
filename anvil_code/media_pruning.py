"""Message pruning helpers for provider context recovery."""
from __future__ import annotations


MEDIA_CONTENT_BLOCK_TYPES = {
    "audio",
    "file",
    "image",
    "image_url",
    "input_audio",
    "input_file",
    "input_image",
    "video",
}


def prune_media_blocks_for_overflow(messages: list, text_limit: int = 12_000) -> dict[str, int]:
    pruned_blocks = 0
    pruned_messages = 0
    pruned_text_messages = 0
    pruned_text_chars = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            if text_limit > 0 and len(content) > text_limit:
                omitted = len(content) - text_limit
                message["content"] = (
                    content[:text_limit]
                    + f"\n...[text pruned during context-overflow recovery: omitted {omitted} chars]..."
                )
                pruned_text_messages += 1
                pruned_text_chars += omitted
            continue
        if not isinstance(content, list):
            continue
        changed = False
        pruned_content = []
        for block in content:
            if isinstance(block, dict) and str(block.get("type") or "") in MEDIA_CONTENT_BLOCK_TYPES:
                block_type = str(block.get("type") or "media")
                pruned_content.append({
                    "type": "text",
                    "text": f"[{block_type} pruned during context-overflow recovery]",
                })
                pruned_blocks += 1
                changed = True
            elif (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                and text_limit > 0
                and len(block.get("text", "")) > text_limit
            ):
                text = str(block.get("text") or "")
                omitted = len(text) - text_limit
                pruned_content.append({
                    **block,
                    "text": (
                        text[:text_limit]
                        + f"\n...[text pruned during context-overflow recovery: omitted {omitted} chars]..."
                    ),
                })
                pruned_text_messages += 1
                pruned_text_chars += omitted
                changed = True
            else:
                pruned_content.append(block)
        if changed:
            message["content"] = pruned_content
            pruned_messages += 1
    return {
        "pruned_blocks": pruned_blocks,
        "pruned_messages": pruned_messages,
        "pruned_text_messages": pruned_text_messages,
        "pruned_text_chars": pruned_text_chars,
    }
