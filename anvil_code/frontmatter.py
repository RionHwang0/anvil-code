"""Markdown frontmatter and metadata helpers for Anvil Code extensions."""
from __future__ import annotations

import json
import re
import copy
from collections.abc import Callable
from pathlib import Path

from anvil_code.config import strip_jsonc


VALID_COMMAND_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
COMMAND_ALLOWED_META_KEYS = {
    "agent",
    "background",
    "description",
    "hints",
    "model",
    "source",
    "subtask",
}
VALID_AGENT_MODES = {"primary", "subagent", "all"}
EXTENSION_CONTROL_KEYS = {"disabled", "enabled"}


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---", 4)
    if end == -1:
        return {}, text
    raw_meta = text[4:end].strip()
    body = text[end + 4:].lstrip("\n")
    meta: dict[str, str] = {}
    for line in raw_meta.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta, body


def frontmatter_warnings(text: str) -> list[str]:
    if text.startswith("---\n") and text.find("\n---", 4) == -1:
        return ["frontmatter: opening marker has no closing marker"]
    return []


def meta_str(meta: dict[str, object], key: str, default: str = "") -> str:
    value = meta.get(key, default)
    return str(value).strip() if value is not None else default


def meta_bool(meta: dict[str, object], key: str, default: bool = False) -> bool:
    value = meta.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def meta_int(meta: dict[str, object], key: str, minimum: int = 1) -> int | None:
    value = meta.get(key)
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return parsed if parsed >= minimum else None


def meta_float(meta: dict[str, object], key: str, minimum: float = 0.0, maximum: float = 2.0) -> float | None:
    value = meta.get(key)
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return parsed if minimum <= parsed <= maximum else None


def parse_meta_json_object(meta: dict[str, object], key: str, warnings: list[str]) -> dict | None:
    value = meta.get(key)
    if value in (None, ""):
        return None
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        warnings.append(f"{key}: expected JSON object")
        return None
    try:
        parsed = json.loads(strip_jsonc(value))
    except Exception as e:
        warnings.append(f"{key}: invalid JSON object: {e}")
        return None
    if not isinstance(parsed, dict):
        warnings.append(f"{key}: expected JSON object")
        return None
    return parsed


def parse_meta_list(meta: dict[str, object], key: str, warnings: list[str]) -> list[str]:
    def clean(item: object) -> str:
        return str(item).strip().strip('"').strip("'")

    value = meta.get(key)
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [clean(item) for item in value if clean(item)]
    if not isinstance(value, str):
        warnings.append(f"{key}: expected list or comma-separated string")
        return []
    stripped = value.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(strip_jsonc(stripped))
        except Exception as e:
            warnings.append(f"{key}: invalid JSON list: {e}")
            return []
        if not isinstance(parsed, list):
            warnings.append(f"{key}: expected JSON list")
            return []
        return [clean(item) for item in parsed if clean(item)]
    return [clean(item) for item in stripped.split(",") if clean(item)]


def normalize_command_config(
    name: str,
    path: Path,
    body: str,
    meta: dict[str, object],
) -> tuple[dict[str, object], list[str]]:
    warnings: list[str] = []
    placeholders = sorted(set(re.findall(r"\$(?:ARGUMENTS|\d+)", body)), key=lambda item: (item != "$ARGUMENTS", item))
    for key in sorted(str(item) for item in meta):
        if key not in COMMAND_ALLOWED_META_KEYS:
            warnings.append(f"{key}: unknown command metadata key")
    hints = parse_meta_list(meta, "hints", warnings)
    for placeholder in placeholders:
        if placeholder not in hints:
            hints.append(placeholder)
    for hint in hints:
        if hint.startswith("$") and not re.fullmatch(r"\$(?:ARGUMENTS|\d+)", hint):
            warnings.append(f"hints: unsupported placeholder hint {hint!r}")
        elif hint.startswith("$") and hint not in placeholders:
            warnings.append(f"hints: placeholder {hint!r} is not used in command body")

    config: dict[str, object] = {
        "source": meta_str(meta, "source") or str(path),
        "subtask": meta_bool(meta, "subtask", False),
        "background": meta_bool(meta, "background", False),
        "hints": hints,
    }
    description = meta_str(meta, "description")
    if description:
        config["description"] = description
    agent = meta_str(meta, "agent")
    if agent:
        config["agent"] = agent
    model = meta_str(meta, "model")
    if model:
        config["model"] = model
    if not name.strip():
        warnings.append("name: command name is empty")
    elif not VALID_COMMAND_NAME_RE.fullmatch(name):
        warnings.append("name: command name should match [A-Za-z][A-Za-z0-9_-]*")
    if meta.get("subtask") not in (None, "") and str(meta.get("subtask")).strip().lower() not in {
        "1", "true", "yes", "on", "0", "false", "no", "off",
    }:
        warnings.append("subtask: expected boolean value")
    if meta.get("background") not in (None, "") and str(meta.get("background")).strip().lower() not in {
        "1", "true", "yes", "on", "0", "false", "no", "off",
    }:
        warnings.append("background: expected boolean value")
    if not body.strip():
        warnings.append("body: command body is empty")
    return config, warnings


def normalize_agent_config(
    meta: dict[str, object],
    validate_permission_rules: Callable[[object, object, str, list[str]], object],
) -> tuple[dict[str, object], list[str]]:
    warnings: list[str] = []
    mode = meta_str(meta, "mode", "primary").lower() or "primary"
    if mode not in VALID_AGENT_MODES:
        warnings.append(f"mode: invalid value {mode!r}; using primary")
        mode = "primary"

    steps = meta_int(meta, "steps", 1)
    if meta.get("steps") not in (None, "") and steps is None:
        warnings.append("steps: expected integer >= 1; ignored")

    temperature = meta_float(meta, "temperature", 0.0, 2.0)
    if meta.get("temperature") not in (None, "") and temperature is None:
        warnings.append("temperature: expected number between 0 and 2; ignored")

    top_p = meta_float(meta, "top_p", 0.0, 1.0)
    if top_p is None and meta.get("top-p") not in (None, ""):
        top_p = meta_float(meta, "top-p", 0.0, 1.0)
    if meta.get("top_p") not in (None, "") and top_p is None:
        warnings.append("top_p: expected number between 0 and 1; ignored")
    if meta.get("top-p") not in (None, "") and top_p is None:
        warnings.append("top-p: expected number between 0 and 1; ignored")

    raw_permissions = parse_meta_json_object(meta, "permissions", warnings)
    permissions = None
    if raw_permissions is not None:
        permissions = {}
        for kind, rules in raw_permissions.items():
            permissions[str(kind)] = validate_permission_rules(
                rules, {"*": "allow"}, f"agent.permissions.{kind}", warnings
            )
    tools = parse_meta_list(meta, "tools", warnings)

    config: dict[str, object] = {
        "mode": mode,
        "hidden": meta_bool(meta, "hidden", False),
    }
    model = meta_str(meta, "model")
    if model:
        config["model"] = model
    color = meta_str(meta, "color")
    if color:
        config["color"] = color
    if steps is not None:
        config["steps"] = steps
    if temperature is not None:
        config["temperature"] = temperature
    if top_p is not None:
        config["top_p"] = top_p
    if permissions is not None:
        config["permissions"] = permissions
    if tools:
        config["tools"] = tools
    return config, warnings


def agent_request_options(agent: object) -> dict:
    config = getattr(agent, "config", {})
    if not isinstance(config, dict):
        return {}
    options = {}
    if "temperature" in config:
        options["temperature"] = config["temperature"]
    if "top_p" in config:
        options["top_p"] = config["top_p"]
    return options


def agent_max_rounds(agent: object) -> int | None:
    config = getattr(agent, "config", {})
    if not isinstance(config, dict):
        return None
    steps = config.get("steps")
    return steps if isinstance(steps, int) and steps > 0 else None


def agent_permission_overlay(agent: object) -> dict | None:
    config = getattr(agent, "config", {})
    if not isinstance(config, dict):
        return None
    permissions = config.get("permissions")
    return permissions if isinstance(permissions, dict) and permissions else None


def agent_tool_names(agent: object) -> list[str]:
    config = getattr(agent, "config", {})
    if not isinstance(config, dict):
        return []
    tools = config.get("tools")
    if not isinstance(tools, list):
        return []
    names = []
    for item in tools:
        name = str(item).strip()
        if name and name not in names:
            names.append(name)
    return names


def derive_task_permission_overlay(
    agent: object,
    enabled_tool_names: list[str],
    tool_permission_kinds: dict[str, set[str]],
    mutating_permission_kinds: set[str],
) -> tuple[dict | None, list[str]]:
    base = copy.deepcopy(agent_permission_overlay(agent) or {})
    derived: list[str] = []
    enabled_kinds: set[str] = set()
    for name in enabled_tool_names:
        enabled_kinds.update(tool_permission_kinds.get(name, set()))
    for kind in sorted(enabled_kinds & mutating_permission_kinds):
        if kind not in base:
            base[kind] = {"*": "deny"}
            derived.append(kind)
    return (base if base else None), derived


def workspace_command_files(root: Path) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for base_name in ("command", "commands"):
        base = root / base_name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.md")):
            if path in seen:
                continue
            seen.add(path)
            files.append(path)
    return files


def workspace_agent_files(root: Path) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for base_name in ("agent", "agents"):
        base = root / base_name
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.md")):
            if path in seen:
                continue
            seen.add(path)
            files.append(path)
    return files


def extension_item_disabled(
    config: dict,
    section: str,
    name: str,
    coerce_bool: Callable[[object], bool | None],
) -> bool:
    area = config.get(section)
    if not isinstance(area, dict):
        return False
    policy = area.get(name)
    if not isinstance(policy, dict):
        return False
    if coerce_bool(policy.get("disabled")) is True:
        return True
    if coerce_bool(policy.get("enabled")) is False:
        return True
    return False


def extension_item_overrides(config: dict, section: str, name: str) -> dict[str, object]:
    area = config.get(section)
    if not isinstance(area, dict):
        return {}
    policy = area.get(name)
    if not isinstance(policy, dict):
        return {}
    return {
        str(key): value
        for key, value in policy.items()
        if str(key) not in EXTENSION_CONTROL_KEYS
    }


def merge_extension_meta(meta: dict[str, object], overrides: dict[str, object]) -> dict[str, object]:
    if not overrides:
        return meta
    merged = dict(meta)
    merged.update(overrides)
    return merged


def apply_unknown_agent_warnings(commands: object, known_agents: set[str]) -> None:
    items = commands.values() if isinstance(commands, dict) else commands
    for command in items:
        config = getattr(command, "config", {})
        if not isinstance(config, dict):
            continue
        agent = str(config.get("agent") or "")
        if not agent or agent in known_agents:
            continue
        warnings = getattr(command, "warnings", None)
        if not isinstance(warnings, list):
            continue
        warning = f"agent: unknown agent {agent!r}"
        if warning not in warnings:
            warnings.append(warning)
