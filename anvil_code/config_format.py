"""Config display helpers for Anvil Code."""
from __future__ import annotations


def format_config_instruction_lines(instructions: object, prefix: str = "  - ") -> list[str]:
    if not isinstance(instructions, list):
        return []
    lines = []
    for item in instructions:
        if isinstance(item, str) and item.strip():
            lines.append(f"{prefix}{item.strip()}")
            continue
        if isinstance(item, dict):
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                title = item.get("title")
                title_prefix = f"{title.strip()}: " if isinstance(title, str) and title.strip() else ""
                lines.append(f"{prefix}{title_prefix}{content.strip()}")
                continue
            parts = []
            for key in ("title", "path", "description"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
            if parts:
                lines.append(prefix + " - ".join(parts))
    return lines


def format_configured_instructions(instructions: object) -> str:
    lines = format_config_instruction_lines(instructions)
    if not lines:
        return "configured instruction 없음"
    return "\n".join([
        "configured instructions:",
        "  문자열/content 지침은 system prompt에 포함됩니다. path 항목은 자동으로 로드되지 않습니다.",
        *lines,
    ])


