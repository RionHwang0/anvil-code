"""Environment file loading helpers for Anvil Code."""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


PLACEHOLDER_ENV_VALUES = {
    "",
    "sk-your-api-key-here",
    "your-openai-api-key",
    "internal-key-or-any-string",
}


def should_load_env_value(key: str, value: str) -> bool:
    if key.endswith("API_KEY") and value in PLACEHOLDER_ENV_VALUES:
        return False
    return True


def effective_api_key(
    configured_api_key: str | None = None,
    environ: Mapping[str, str] | None = None,
    key_name: str = "OPENAI_API_KEY",
) -> str | None:
    source = os.environ if environ is None else environ
    env_api_key = source.get(key_name)
    if env_api_key and should_load_env_value(key_name, env_api_key):
        return env_api_key
    if configured_api_key and should_load_env_value(key_name, configured_api_key):
        return configured_api_key
    return None


def redact_env_secrets(text: str, environ: Mapping[str, str] | None = None) -> str:
    source = os.environ if environ is None else environ
    redacted = text
    for key, value in source.items():
        if not key.endswith("API_KEY"):
            continue
        if not value or not should_load_env_value(key, value):
            continue
        redacted = redacted.replace(value, "[REDACTED]")
    return redacted


def ignored_placeholder_env(path: str = ".env", key_name: str = "OPENAI_API_KEY") -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key == key_name and not should_load_env_value(key, value):
                    return value
    except FileNotFoundError:
        return None
    return None


def api_key_doctor_detail(
    api_key: str | None,
    path: str = ".env",
    key_name: str = "OPENAI_API_KEY",
) -> tuple[bool, str]:
    if effective_api_key(api_key, key_name=key_name):
        return True, "configured"
    if api_key and not should_load_env_value(key_name, api_key):
        return False, f"{key_name} placeholder ignored in environment"
    if ignored_placeholder_env(path, key_name):
        return False, f"{key_name} placeholder ignored in {path}"
    return False, f"{key_name} missing"


def load_env_file(path: str = ".env") -> None:
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if should_load_env_value(key, value):
                    os.environ.setdefault(key, value)
    except FileNotFoundError:
        pass


def runtime_env_directories(
    executable: str,
    source_file: str,
    frozen: bool = False,
) -> list[Path]:
    dirs: list[Path] = []
    if frozen:
        dirs.append(Path(executable).resolve().parent)
    unique: list[Path] = []
    for directory in dirs:
        if directory not in unique:
            unique.append(directory)
    return unique


def load_startup_env_files(
    *,
    executable: str,
    source_file: str,
    frozen: bool = False,
    skip_project_env: bool = False,
    load_env=load_env_file,
) -> None:
    """Load runtime and project environment files in precedence order.

    Frozen binaries always load environment files beside the executable. When
    ``skip_project_env`` is true, files from both the current working directory
    and source checkout are intentionally skipped. This keeps tests and
    managed deployments isolated from a developer checkout's credentials.
    """
    for runtime_dir in runtime_env_directories(executable, source_file, frozen):
        for env_name in (".env", ".env.local"):
            runtime_env = runtime_dir / env_name
            if runtime_env.resolve() != Path(env_name).resolve():
                load_env(str(runtime_env))
    if skip_project_env:
        return
    load_env()
    load_env(".env.local")
    project_root = Path(source_file).resolve().parent
    for env_name in (".env", ".env.local"):
        project_env = project_root / env_name
        if project_env.resolve() != Path(env_name).resolve():
            load_env(str(project_env))
