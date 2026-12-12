"""Loading, merging and validating the settings files."""
from __future__ import annotations
from anvil_code.runtime_logging import logger
from anvil_code.atomic_io import atomic_write_json

import os
import copy
from pathlib import Path

from anvil_code.config import (
    config_bool_at_path,
    apply_bool_rules,
    apply_enum_rules,
    apply_int_rules,
    load_config_from_sources,
    normalize_permission_alias,
    read_jsonc_with_error,
    validate_instruction_config,
    validate_permissions_config,
    validate_provider_context_windows,
    validate_config_object_area,
    validate_tools_config,
)
from anvil_code.defaults import (
    CONFIG_ALLOWED_KEYS,
    CONFIG_ALLOWED_NESTED_KEYS,
    CONFIG_BOOL_RULES,
    CONFIG_ENUM_RULES,
    CONFIG_INT_RULES,
    default_config,
)
from anvil_code.app import (
    runtime_env,
)


# ── 설정 (추가 작업 디렉토리) ─────────────────────────────────────────────────


def config_candidates() -> list[Path]:
    home_config_dir = Path.home() / runtime_env.APP_DIR_NAME
    return [
        runtime_env.CONFIG_PATH,
        home_config_dir / "config.json",
    ]


def _workspace_config_candidates() -> list[Path]:
    roots = [Path(os.getcwd()) / runtime_env.WORKSPACE_EXTENSION_DIR]
    return [
        file
        for root in roots
        for file in (
            root / "config.jsonc",
            root / "config.json",
        )
    ]


def _default_config() -> dict:
    return default_config(
        model=runtime_env.MODEL,
        max_tool_output_chars=runtime_env.MAX_TOOL_OUTPUT_CHARS,
        default_bash_timeout=runtime_env.DEFAULT_BASH_TIMEOUT,
        environ=os.environ,
    )


_CONFIG_ALLOWED_KEYS = CONFIG_ALLOWED_KEYS
_CONFIG_ALLOWED_NESTED_KEYS = CONFIG_ALLOWED_NESTED_KEYS
_CONFIG_INT_RULES = CONFIG_INT_RULES
_CONFIG_BOOL_RULES = CONFIG_BOOL_RULES
_CONFIG_ENUM_RULES = CONFIG_ENUM_RULES


def _warn_unknown_config_keys(config: dict, warnings: list[str]) -> None:
    for key, value in config.items():
        key_str = str(key)
        if key_str.startswith("config"):
            continue
        if key_str not in _CONFIG_ALLOWED_KEYS:
            warnings.append(f"{key_str}: unknown config key; preserved for compatibility")
            continue
        nested_allowed = _CONFIG_ALLOWED_NESTED_KEYS.get(key_str)
        if nested_allowed is None or not isinstance(value, dict):
            continue
        for nested_key in value:
            nested_str = str(nested_key)
            if nested_str not in nested_allowed:
                warnings.append(f"{key_str}.{nested_str}: unknown config key; preserved for compatibility")


def _validate_config_object_area(
    validated: dict,
    defaults: dict,
    key: str,
    warnings: list[str],
) -> None:
    validate_config_object_area(validated, defaults, key, warnings)


def validate_config(config: dict) -> dict:
    defaults = _default_config()
    validated = copy.deepcopy(config)
    warnings: list[str] = []
    normalize_permission_alias(validated)
    _warn_unknown_config_keys(validated, warnings)

    model = validated.get("model")
    if not isinstance(model, str) or not model.strip():
        warnings.append("model: expected non-empty string; using default")
        validated["model"] = defaults["model"]

    dirs = validated.get("additionalWorkingDirectories")
    if isinstance(dirs, list):
        validated["additionalWorkingDirectories"] = [str(item) for item in dirs if str(item).strip()]
    else:
        warnings.append("additionalWorkingDirectories: expected list; using default")
        validated["additionalWorkingDirectories"] = copy.deepcopy(defaults["additionalWorkingDirectories"])

    for key in ("commands", "agents", "imageInput", "ocr"):
        _validate_config_object_area(validated, defaults, key, warnings)

    validated["instructions"] = validate_instruction_config(validated.get("instructions"), warnings)
    validated["tools"] = validate_tools_config(validated.get("tools"), warnings)

    apply_int_rules(validated, defaults, _CONFIG_INT_RULES, warnings)

    provider = validated.get("provider")
    defaults_provider = defaults.get("provider", {})
    if isinstance(provider, dict) and isinstance(defaults_provider, dict):
        provider["contextWindows"] = validate_provider_context_windows(
            provider.get("contextWindows", defaults_provider.get("contextWindows", {})),
            warnings,
        )

    apply_bool_rules(validated, defaults, _CONFIG_BOOL_RULES, warnings)

    diagnostics = validated.get("diagnostics")
    if not isinstance(diagnostics, dict):
        warnings.append("diagnostics: expected object; using default")
        validated["diagnostics"] = copy.deepcopy(defaults["diagnostics"])
    else:
        apply_enum_rules(validated, defaults, _CONFIG_ENUM_RULES, warnings, root_key="diagnostics")





    validated["permissions"] = validate_permissions_config(
        validated.get("permissions"),
        defaults["permissions"],
        warnings,
    )

    if warnings:
        validated["configWarnings"] = warnings
    else:
        validated.pop("configWarnings", None)
    return validated


_CONFIG_CACHE: dict[str, object] = {"key": None, "value": None}


def _config_cache_key(global_candidates: list[Path], workspace_candidates: list[Path]) -> tuple:
    """Everything the loaded configuration depends on: files, environment, defaults."""
    files = []
    for candidate in (*global_candidates, None, *workspace_candidates):
        if candidate is None:
            files.append(None)
            continue
        try:
            stat = candidate.stat()
            files.append((str(candidate), stat.st_mtime_ns, stat.st_size))
        except OSError:
            files.append((str(candidate), None, None))
    return (
        tuple(files),
        hash(frozenset(os.environ.items())),
        runtime_env.MODEL,
        runtime_env.MAX_TOOL_OUTPUT_CHARS,
        runtime_env.DEFAULT_BASH_TIMEOUT,
        validate_config,
        read_jsonc_with_error,
        load_config_from_sources,
    )


def load_config() -> dict:
    # The agent loop asks for settings about twenty times a round. Reading and
    # validating again is needed only when a config file or the environment changed.
    global_candidates = list(config_candidates())
    workspace_candidates = list(_workspace_config_candidates())
    try:
        key = _config_cache_key(global_candidates, workspace_candidates)
    except Exception:
        key = None
    if key is not None and _CONFIG_CACHE["key"] == key:
        return copy.deepcopy(_CONFIG_CACHE["value"])
    loaded = load_config_from_sources(
        _default_config(),
        global_candidates,
        workspace_candidates,
        validate_config,
        read_jsonc_with_error,
    )
    if key is not None:
        _CONFIG_CACHE["key"] = key
        _CONFIG_CACHE["value"] = copy.deepcopy(loaded)
    return loaded


REQUEST_OPTION_KEYS = frozenset({
    "temperature", "top_p", "max_tokens", "max_completion_tokens", "presence_penalty",
    "frequency_penalty", "seed", "stop", "reasoning_effort", "extra_body",
})


def configured_request_options() -> dict:
    """provider.requestOptions: sampling and reasoning settings for main requests."""
    try:
        options = load_config().get("provider", {}).get("requestOptions")
    except Exception:
        return {}
    if not isinstance(options, dict):
        return {}
    return {key: copy.deepcopy(value) for key, value in options.items() if key in REQUEST_OPTION_KEYS}


def configured_int(path_keys: list[str], default: int) -> int:
    value: object = load_config()
    for key in path_keys:
        if not isinstance(value, dict):
            return default
        value = value.get(key)
    try:
        parsed = int(value)  # type: ignore[arg-type]
        return parsed if parsed >= 0 else default
    except Exception:
        return default


def configured_bool(path_keys: list[str], default: bool) -> bool:
    return config_bool_at_path(load_config(), path_keys, default)


def configured_model_choices(environ: dict | None = None, config: dict | None = None) -> list[str]:
    """Models offered by /model, in the order written.

    The models set in the environment (see configured_model_profiles), else
    `availableModels` in the settings file.
    """
    names = [profile["name"] for profile in runtime_env.configured_model_profiles(environ)]
    if names or environ is not None:
        return names
    try:
        listed = (load_config() if config is None else config).get("availableModels")
    except Exception:
        listed = None
    for part in listed if isinstance(listed, list) else []:
        name = str(part).strip()
        if name and len(name) <= 200 and name not in names:
            names.append(name)
    return names


def remember_model_choice(model: str) -> bool:
    """Save a /model choice to the user settings file so the next session starts with it.

    As in Claude Code, a model set in the environment (OPENAI_MODEL) or with
    --model still comes first when the next session starts.
    """
    candidates = config_candidates()
    if not candidates:
        return False
    path = candidates[0]
    try:
        current, error = read_jsonc_with_error(path) if path.exists() else ({}, None)
        if error or not isinstance(current, dict):
            return False
        if current.get("model") == model:
            return True
        atomic_write_json(path, {**current, "model": model})
        return True
    except Exception:
        logger.debug("Saving the chosen model failed", exc_info=True)
        return False
