"""Extension listing renderers for Anvil Code."""
from __future__ import annotations

from collections.abc import Callable


def _config(item: object) -> dict:
    value = getattr(item, "config", {})
    return value if isinstance(value, dict) else {}


def _meta(item: object) -> dict:
    value = getattr(item, "meta", {})
    return value if isinstance(value, dict) else {}


def _warnings(item: object) -> list:
    value = getattr(item, "warnings", [])
    return value if isinstance(value, list) else []


def _meta_str(meta: object, key: str, default: str = "") -> str:
    if not isinstance(meta, dict):
        return default
    value = meta.get(key, default)
    if value is None:
        return default
    return str(value).strip()


def format_agents(
    agents: dict[str, object],
    app_name: str,
    extension_dir: str,
    agent_model: Callable[[object, str], str],
    agent_tool_names: Callable[[object], list[str]],
) -> str:
    if not agents:
        return f"등록된 {app_name} 에이전트가 없습니다. {extension_dir}/{{agent,agents}}/**/*.md 파일을 추가하세요."
    lines = [f"사용 가능한 {app_name} 에이전트:"]
    for name, agent in sorted(agents.items()):
        config = _config(agent)
        if config.get("hidden"):
            continue
        desc = _meta_str(_meta(agent), "description")
        mode = str(config.get("mode") or "")
        model = agent_model(agent, "")
        suffix = []
        if desc:
            suffix.append(desc)
        if mode:
            suffix.append(f"mode: {mode}")
        if model:
            suffix.append(f"model: {model}")
        if config.get("color"):
            suffix.append(f"color: {config['color']}")
        if config.get("steps"):
            suffix.append(f"steps: {config['steps']}")
        tools = agent_tool_names(agent)
        if tools:
            suffix.append("tools: " + ", ".join(tools))
        warnings = _warnings(agent)
        if warnings:
            suffix.append(f"warnings: {len(warnings)}")
        lines.append(f"  {name}" + (f" - {' | '.join(suffix)}" if suffix else ""))
    if len(lines) == 1:
        lines.append("  (표시할 에이전트 없음; hidden 에이전트는 직접 이름으로만 실행)")
    return "\n".join(lines)


