"""Config file parsing helpers for Anvil Code."""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple


ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
VALID_PERMISSION_ACTIONS = {"allow", "ask", "deny"}
PERMISSION_START_MODES = ("default", "acceptEdits", "autoApprove", "plan")


def strip_jsonc(text: str) -> str:
    out = []
    i = 0
    in_string = False
    escaped = False
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            i += 2
            while i < len(text) and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < len(text) and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def read_jsonc_with_error(path: Path) -> tuple[dict, str | None]:
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(strip_jsonc(text))
        if not isinstance(data, dict):
            return {}, "top-level JSON value must be an object"
        return data, None
    except Exception as e:
        return {}, str(e)


def substitute_env_in_string(value: str, path: str, warnings: list[str], environ: dict[str, str] | None = None) -> str:
    env = environ if environ is not None else os.environ

    def repl(match: re.Match) -> str:
        name = match.group(1)
        default = match.group(2)
        env_value = env.get(name)
        if env_value is not None:
            return env_value
        if default is not None:
            return default
        warnings.append(f"{path}: environment variable {name} is not set; using empty string")
        return ""

    return ENV_PLACEHOLDER_RE.sub(repl, value)


def substitute_config_env(
    config: object,
    warnings: list[str] | None = None,
    path: str = "config",
    environ: dict[str, str] | None = None,
) -> object:
    if warnings is None:
        warnings = []
    if isinstance(config, str):
        return substitute_env_in_string(config, path, warnings, environ)
    if isinstance(config, list):
        return [
            substitute_config_env(item, warnings, f"{path}[{idx}]", environ)
            for idx, item in enumerate(config)
        ]
    if isinstance(config, dict):
        return {
            key: substitute_config_env(value, warnings, f"{path}.{key}", environ)
            for key, value in config.items()
        }
    return config


def coerce_config_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return None


def config_bool_at_path(config: dict, path_keys: list[str], default: bool) -> bool:
    value: object = config
    for key in path_keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    coerced = coerce_config_bool(value)
    return default if coerced is None else coerced


def config_string_equals_at_path(config: dict, path_keys: list[str], default: str, expected: str) -> bool:
    value: object = config
    for key in path_keys:
        if not isinstance(value, dict):
            value = default
            break
        value = value.get(key, default)
    return str(value).strip().lower() == expected.strip().lower()


def coerce_config_int(value: object, minimum: int = 1) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except Exception:
        return None
    return parsed if parsed >= minimum else None


def merge_permission_rules(permission_kind: str, base_rules: object, override_rules: object) -> object:
    if not isinstance(base_rules, dict) or not isinstance(override_rules, dict):
        return override_rules
    if permission_kind != "read":
        return override_rules

    merged: dict = {}
    for pattern in (".env", ".env.*"):
        if pattern in override_rules:
            merged[pattern] = override_rules[pattern]
        elif pattern in base_rules:
            merged[pattern] = base_rules[pattern]
    for pattern, action in override_rules.items():
        if pattern not in merged:
            merged[pattern] = action
    return merged


def merge_instruction_values(base_value: object, override_value: object) -> object:
    if not isinstance(override_value, (list, str)):
        return override_value
    merged: list[object] = []
    if isinstance(base_value, list):
        merged.extend(base_value)
    elif isinstance(base_value, str) and base_value.strip():
        merged.append(base_value)
    if isinstance(override_value, list):
        merged.extend(override_value)
    elif isinstance(override_value, str) and override_value.strip():
        merged.append(override_value)
    return merged


def merge_config(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key == "additionalWorkingDirectories":
            existing = [str(item) for item in merged.get(key, []) if item]
            for item in value if isinstance(value, list) else []:
                item = str(item)
                if item not in existing:
                    existing.append(item)
            merged[key] = existing
        elif key == "permissions" and isinstance(value, dict):
            existing_permissions = dict(merged.get(key, {})) if isinstance(merged.get(key), dict) else {}
            for permission_kind, rules in value.items():
                existing_permissions[permission_kind] = merge_permission_rules(
                    str(permission_kind),
                    existing_permissions.get(permission_kind),
                    rules,
                )
            merged[key] = existing_permissions
        elif key == "instructions":
            merged[key] = merge_instruction_values(merged.get(key), value)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def warning_config_path(message: str) -> str:
    head = message.split(":", 1)[0].strip()
    return head or "config"


def config_get(config: dict, path_keys: list[str]) -> object:
    value: object = config
    for key in path_keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def config_set(config: dict, path_keys: list[str], value: object) -> None:
    current = config
    for key in path_keys[:-1]:
        child = current.get(key)
        if not isinstance(child, dict):
            child = {}
            current[key] = child
        current = child
    current[path_keys[-1]] = value


def apply_int_rules(
    validated: dict,
    defaults: dict,
    rules: list[tuple[list[str], int]],
    warnings: list[str],
) -> None:
    for path_keys, minimum in rules:
        value = config_get(validated, path_keys)
        coerced = coerce_config_int(value, minimum)
        if coerced is None:
            warnings.append(f"{'.'.join(path_keys)}: expected integer >= {minimum}; using default")
            coerced = config_get(defaults, path_keys)
        config_set(validated, path_keys, coerced)


def apply_bool_rules(
    validated: dict,
    defaults: dict,
    rules: list[list[str]],
    warnings: list[str],
) -> None:
    for path_keys in rules:
        value = config_get(validated, path_keys)
        coerced = coerce_config_bool(value)
        if coerced is None:
            warnings.append(f"{'.'.join(path_keys)}: expected boolean; using default")
            coerced = config_get(defaults, path_keys)
        config_set(validated, path_keys, coerced)


def apply_enum_rules(
    validated: dict,
    defaults: dict,
    rules: list[tuple[list[str], tuple[str, ...]]],
    warnings: list[str],
    root_key: str | None = None,
) -> None:
    for path_keys, allowed_values in rules:
        if root_key is not None and path_keys[0] != root_key:
            continue
        value = str(config_get(validated, path_keys) or config_get(defaults, path_keys)).strip().lower()
        if value not in allowed_values:
            expected = " or ".join(sorted(allowed_values, reverse=True))
            warnings.append(f"{'.'.join(path_keys)}: expected {expected}; using {allowed_values[0]}")
            value = allowed_values[0]
        config_set(validated, path_keys, value)


def validate_tools_config(value: object, warnings: list[str]) -> dict:
    if not isinstance(value, dict):
        warnings.append("tools: expected object; using default")
        return {}
    tools = {}
    for name, policy in value.items():
        name_str = str(name).strip()
        path = f"tools.{name_str or name}"
        if not name_str:
            warnings.append(f"{path}: expected non-empty tool name; skipped")
            continue
        if isinstance(policy, bool):
            tools[name_str] = policy
            continue
        if not isinstance(policy, dict):
            warnings.append(f"{path}: expected boolean or object; skipped")
            continue
        cleaned = {}
        if "enabled" in policy:
            enabled = coerce_config_bool(policy.get("enabled"))
            if enabled is None:
                warnings.append(f"{path}.enabled: expected boolean; skipped")
            else:
                cleaned["enabled"] = enabled
        if "disabled" in policy:
            disabled = coerce_config_bool(policy.get("disabled"))
            if disabled is None:
                warnings.append(f"{path}.disabled: expected boolean; skipped")
            else:
                cleaned["disabled"] = disabled
        for key, item_value in policy.items():
            key_str = str(key)
            if key_str in {"enabled", "disabled"}:
                continue
            warnings.append(f"{path}.{key_str}: unknown tool policy key; preserved for compatibility")
            cleaned[key_str] = item_value
        if not cleaned:
            warnings.append(f"{path}: expected enabled or disabled policy; skipped")
            continue
        tools[name_str] = cleaned
    return tools


def validate_instruction_config(value: object, warnings: list[str]) -> list[object]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if not isinstance(value, list):
        warnings.append("instructions: expected string or list; using default")
        return []
    instructions: list[object] = []
    known_keys = {"content", "description", "path", "title"}
    for idx, item in enumerate(value):
        path = f"instructions[{idx}]"
        if isinstance(item, str):
            text = item.strip()
            if text:
                instructions.append(text)
            else:
                warnings.append(f"{path}: expected non-empty string or object; skipped")
            continue
        if not isinstance(item, dict):
            warnings.append(f"{path}: expected non-empty string or object; skipped")
            continue
        cleaned = {}
        has_instruction = False
        for key, item_value in item.items():
            key_str = str(key)
            if key_str not in known_keys:
                warnings.append(f"{path}.{key_str}: unknown instruction key; preserved for compatibility")
                cleaned[key_str] = item_value
                continue
            if not isinstance(item_value, str) or not item_value.strip():
                warnings.append(f"{path}.{key_str}: expected non-empty string; skipped")
                continue
            cleaned[key_str] = item_value.strip()
            if key_str in {"content", "path"}:
                has_instruction = True
        if not cleaned or not has_instruction:
            warnings.append(f"{path}: expected object with non-empty content or path; skipped")
            continue
        instructions.append(cleaned)
    return instructions


def normalize_permission_alias(config: dict) -> None:
    if "permission" not in config:
        return
    alias_value = config.get("permission")
    existing = config.get("permissions")
    if isinstance(existing, dict) and isinstance(alias_value, dict):
        merged = dict(existing)
        for permission_kind, rules in alias_value.items():
            merged[permission_kind] = merge_permission_rules(
                str(permission_kind),
                merged.get(permission_kind),
                rules,
            )
        config["permissions"] = merged
        return
    if existing is None:
        config["permissions"] = alias_value


def validate_config_object_area(
    validated: dict,
    defaults: dict,
    key: str,
    warnings: list[str],
) -> None:
    if not isinstance(validated.get(key), dict):
        warnings.append(f"{key}: expected object; using default")
        validated[key] = copy.deepcopy(defaults[key])


def validate_provider_context_windows(value: object, warnings: list[str]) -> dict[str, int]:
    if not isinstance(value, dict):
        warnings.append("provider.contextWindows: expected object; using default")
        return {}
    cleaned: dict[str, int] = {}
    for pattern, raw_size in value.items():
        pattern_str = str(pattern).strip().lower()
        if not pattern_str:
            warnings.append("provider.contextWindows: expected non-empty model pattern; skipped")
            continue
        size = coerce_config_int(raw_size, 1)
        if size is None:
            warnings.append(f"provider.contextWindows.{pattern}: expected integer >= 1; skipped")
            continue
        cleaned[pattern_str] = size
    return cleaned


def validate_permission_rules(value: object, default: object, path: str, warnings: list[str]) -> object:
    if isinstance(value, dict):
        rules = {}
        for pattern, action in value.items():
            action_str = str(action).strip().lower()
            if action_str not in VALID_PERMISSION_ACTIONS:
                warnings.append(f"{path}.{pattern}: invalid action {action!r}; using allow")
                action_str = "allow"
            rules[str(pattern)] = action_str
        return rules

    if isinstance(value, list):
        rules = []
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                warnings.append(f"{path}[{idx}]: rule must be an object; skipped")
                continue
            pattern = str(item.get("pattern", "*"))
            action = str(item.get("action", "allow")).strip().lower()
            if action not in VALID_PERMISSION_ACTIONS:
                warnings.append(f"{path}[{idx}].action: invalid action {action!r}; using allow")
                action = "allow"
            rules.append({"pattern": pattern, "action": action})
        return rules or copy.deepcopy(default)

    warnings.append(f"{path}: expected object or list; using default")
    return copy.deepcopy(default)


def validate_permissions_config(value: object, default: dict, warnings: list[str]) -> dict:
    if not isinstance(value, dict):
        warnings.append("permissions: expected object; using default")
        return copy.deepcopy(default)
    cleaned_permissions = {}
    for kind, rules in value.items():
        kind_str = str(kind)
        if kind_str == "externalPaths":
            action = str(rules).strip().lower()
            if action not in VALID_PERMISSION_ACTIONS:
                warnings.append("permissions.externalPaths: invalid action; using allow")
                action = "allow"
            cleaned_permissions[kind_str] = action
            continue
        if kind_str == "defaultMode":      # the mode a session starts in; autoApprove = approvals off
            if str(rules) in PERMISSION_START_MODES:
                cleaned_permissions[kind_str] = str(rules)
            else:
                warnings.append("permissions.defaultMode: expected default, acceptEdits, autoApprove or plan; ignored")
            continue
        default_rules = default.get(kind_str, {"*": "allow"})
        cleaned_permissions[kind_str] = validate_permission_rules(
            rules, default_rules, f"permissions.{kind_str}", warnings
        )
    return cleaned_permissions


ValidateConfig = Callable[[dict], dict]
ReadJsoncWithError = Callable[[Path], Tuple[dict, Optional[str]]]


def config_source_diagnostics(
    scope: str,
    path: Path,
    data: dict,
    default_config: dict,
    validate_config: ValidateConfig,
    environ: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    env_warnings: list[str] = []
    source_data = substitute_config_env(copy.deepcopy(data), env_warnings, environ=environ)
    preview_config = merge_config(default_config, source_data if isinstance(source_data, dict) else {})
    preview = validate_config(preview_config)
    diagnostics: list[dict[str, str]] = []
    for warning in preview.get("configWarnings", []):
        diagnostics.append({
            "scope": scope,
            "path": str(path),
            "config_path": warning_config_path(str(warning)),
            "type": "schema",
            "message": warning,
        })
    for warning in env_warnings:
        diagnostics.append({
            "scope": scope,
            "path": str(path),
            "config_path": warning_config_path(str(warning)),
            "type": "environment",
            "message": warning,
        })
    return diagnostics


def load_config_from_sources(
    default_config: dict,
    global_candidates: Iterable[Path],
    workspace_candidates: Iterable[Path],
    validate_config: ValidateConfig,
    read_jsonc_with_error_fn: ReadJsoncWithError = read_jsonc_with_error,
    environ: dict[str, str] | None = None,
) -> dict:
    config = copy.deepcopy(default_config)
    env_warnings: list[str] = []
    sources = [{"scope": "default", "path": "built-in", "loaded": True}]
    diagnostics: list[dict[str, str]] = []
    for scope, candidates in (("global", global_candidates), ("workspace", workspace_candidates)):
        for candidate in candidates:
            if not candidate.exists():
                continue
            data, error = read_jsonc_with_error_fn(candidate)
            sources.append({
                "scope": scope,
                "path": str(candidate),
                "loaded": error is None,
                **({"error": error} if error else {}),
            })
            if error is None:
                diagnostics.extend(
                    config_source_diagnostics(scope, candidate, data, default_config, validate_config, environ)
                )
                config = merge_config(config, data)
            else:
                diagnostics.append({
                    "scope": scope,
                    "path": str(candidate),
                    "config_path": "config",
                    "type": "parse",
                    "message": error,
                })
    config = substitute_config_env(config, env_warnings, environ=environ)
    validated = validate_config(config)
    source_warnings = [
        f"{source['path']}: {source['error']}"
        for source in sources
        if source.get("error")
    ]
    if source_warnings:
        validated["configWarnings"] = list(validated.get("configWarnings", [])) + source_warnings
    if env_warnings:
        validated["configWarnings"] = list(validated.get("configWarnings", [])) + env_warnings
    validated["configSources"] = sources
    validated["configDiagnostics"] = diagnostics
    return validated
