"""Payloads and text for the non-interactive commands (--status, --doctor, ...)."""
from __future__ import annotations
from anvil_code.provider import format_provider_status as package_format_provider_status
from anvil_code.provider import provider_config_from_config

import json
import os
import sys
from pathlib import Path

from anvil_code.config_format import (
    format_configured_instructions as package_format_configured_instructions,
)
from anvil_code.cli_ui import (
    format_additional_dirs,
    format_cli_cwd,
    format_cli_unknown_args,
    format_cli_help,
    format_cli_model_current,
    format_cli_shortcuts,
    format_cli_status,
    format_cli_session_ids,
)
from anvil_code.env_loader import (
    api_key_doctor_detail,
    effective_api_key,
)
from anvil_code.provider import (
    active_model_from_config,
)
from anvil_code.app import (
    runtime_env,
    session_store,
    config_store,
    extension_store,
    permission_gate,
    compaction_run,
    tool_table,
)


def _set_runtime_api_key(api_key: str) -> None:
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
        runtime_env.API_KEY = os.environ.get("OPENAI_API_KEY")
        runtime_env.INITIAL_API_KEY = effective_api_key(runtime_env.API_KEY)
        runtime_env.client = runtime_env.new_openai_client(runtime_env.INITIAL_API_KEY) if runtime_env.INITIAL_API_KEY else None


def set_runtime_base_url(base_url: str | None) -> None:
    if base_url is None:
        return
    runtime_env.BASE_URL = base_url
    runtime_env.client = None


def apply_runtime_api_key_args(argv: list[str]) -> list[str]:
    remaining: list[str] = []
    for arg in argv:
        if arg == "--api-key-stdin":
            _set_runtime_api_key(sys.stdin.readline().strip())
        elif arg == "--api-key-prompt":
            import getpass
            _set_runtime_api_key(getpass.getpass("OPENAI_API_KEY: ").strip())
        else:
            remaining.append(arg)
    return remaining


def cli_doctor_checks(runtime_model: str) -> list[tuple[str, bool, str]]:
    extension_path = Path(os.getcwd()) / runtime_env.WORKSPACE_EXTENSION_DIR
    api_key_ok, api_key_detail = api_key_doctor_detail(runtime_env.API_KEY)
    return [
        ("api key", api_key_ok, api_key_detail),
        ("model", bool(runtime_model), runtime_model),
        ("cwd writable", os.access(os.getcwd(), os.W_OK), os.getcwd()),
        ("workspace extensions", extension_path.exists(), str(extension_path)),
        ("event logging", config_store.configured_bool(["events", "enabled"], True), "events.enabled"),
    ]


def cli_version_payload() -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "version",
        "exit_code": 0,
        "default_model": runtime_env.MODEL,
        "extension_dir": runtime_env.WORKSPACE_EXTENSION_DIR,
    }


def cli_shortcuts_payload() -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "shortcuts",
        "exit_code": 0,
        "shortcuts": format_cli_shortcuts(),
    }


def cli_commands_payload(query: str = "") -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "commands",
        "exit_code": 0,
        "query": query,
        "commands": format_cli_help(runtime_env.WORKSPACE_EXTENSION_DIR, query),
    }


def cli_instructions_payload() -> dict:
    config = config_store.load_config()
    instructions = config.get("instructions")
    count = len(instructions) if isinstance(instructions, list) else (1 if instructions else 0)
    return {
        "app": runtime_env.APP_NAME,
        "command": "instructions",
        "exit_code": 0,
        "instruction_count": count,
        "text": package_format_configured_instructions(instructions),
    }


def cli_status_payload(
    runtime_model: str,
    additional_dirs: list[str],
    context_window: int,
    threshold: int,
) -> dict:
    status = format_cli_status(
        runtime_env.APP_NAME,
        "not-started",
        runtime_model,
        os.getcwd(),
        0,
        0,
        context_window,
        threshold,
        additional_dirs,
        None,
    )
    return {
        "app": runtime_env.APP_NAME,
        "command": "status",
        "exit_code": 0,
        "session": "not-started",
        "model": runtime_model,
        "cwd": os.getcwd(),
        "message_count": 0,
        "prompt_tokens": 0,
        "context_window": context_window,
        "compact_threshold": threshold,
        "additional_dirs": additional_dirs,
        "extension_dir": runtime_env.WORKSPACE_EXTENSION_DIR,
        "status": status,
    }


def cli_sessions_payload(session_filter: str = "") -> dict:
    sessions = [str(session_id) for session_id in session_store.list_sessions()]
    needle = session_filter.strip().lower()
    filtered_sessions = [
        session_id for session_id in sorted(sessions)
        if not needle or needle in session_id.lower()
    ]
    return {
        "app": runtime_env.APP_NAME,
        "command": "sessions",
        "exit_code": 0,
        "filter": session_filter.strip(),
        "sessions": filtered_sessions,
        "session_dir": str(runtime_env.SESSION_DIR),
        "text": format_cli_session_ids(sessions, session_filter),
    }


def cli_permissions_payload(session_id: str = "") -> dict:
    session_id = session_id.strip()
    text = permission_gate.format_permissions(session_id or None)
    return {
        "app": runtime_env.APP_NAME,
        "command": "permissions",
        "exit_code": 0,
        "session_id": session_id,
        "permission_store": str(runtime_env.PERMISSION_STORE_PATH),
        "text": text,
    }


def cli_cwd_payload(additional_dirs: list[str]) -> dict:
    normalized_dirs = [str(item) for item in additional_dirs]
    return {
        "app": runtime_env.APP_NAME,
        "command": "cwd",
        "exit_code": 0,
        "cwd": os.getcwd(),
        "additional_dirs": normalized_dirs,
        "extension_dir": runtime_env.WORKSPACE_EXTENSION_DIR,
        "text": format_cli_cwd(os.getcwd(), normalized_dirs),
    }


def cli_dirs_payload(additional_dirs: object) -> dict:
    normalized_dirs = [str(item) for item in additional_dirs] if isinstance(additional_dirs, list) else []
    return {
        "app": runtime_env.APP_NAME,
        "command": "dirs",
        "exit_code": 0,
        "additional_dirs": normalized_dirs,
        "extension_dir": runtime_env.WORKSPACE_EXTENSION_DIR,
        "text": format_additional_dirs(additional_dirs),
    }


def cli_model_info_payload(runtime_model: str, base_url: str | None) -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "model-info",
        "exit_code": 0,
        "model": runtime_model,
        "base_url": base_url or "OpenAI default",
        "text": format_cli_model_current(runtime_env.APP_NAME, runtime_model, base_url),
    }


def cli_provider_payload(model: str | None = None) -> dict:
    config = config_store.load_config()
    active_model = active_model_from_config(config, model, runtime_env.MODEL)
    return {
        "app": runtime_env.APP_NAME,
        "command": "provider",
        "exit_code": 0,
        "model": active_model,
        "context_window": compaction_run.get_context_window_size(active_model),
        "auto_compact_threshold": compaction_run.get_auto_compact_threshold(active_model),
        "api_key_set": bool(runtime_env.API_KEY),
        "base_url_set": bool(runtime_env.BASE_URL),
        "text": format_provider_status(active_model),
    }


def cli_tools_payload() -> dict:
    tool_names = [str(tool.get("name") or "") for tool in tool_table._TOOLS if str(tool.get("name") or "")]
    return {
        "app": runtime_env.APP_NAME,
        "command": "tools",
        "exit_code": 0,
        "tool_count": len(tool_names),
        "tools": tool_names,
        "disabled": sorted(tool_table.disabled_tools_from_config()),
        "warnings": list(tool_table.TOOL_LOAD_WARNINGS),
        "text": tool_table.format_tools(),
    }


def cli_agents_payload() -> dict:
    agents = extension_store.load_anvil_codes()
    visible_agents = {
        name: agent
        for name, agent in agents.items()
        if not agent.config.get("hidden")
    }
    return {
        "app": runtime_env.APP_NAME,
        "command": "agents",
        "exit_code": 0,
        "agent_count": len(visible_agents),
        "agents": sorted(visible_agents),
        "extension_dir": runtime_env.WORKSPACE_EXTENSION_DIR,
        "text": extension_store.format_anvil_codes(agents),
    }


def cli_doctor_payload(runtime_model: str, checks: list[tuple[str, bool, str]]) -> dict:
    ok = all(ok for _label, ok, _detail in checks)
    return {
        "app": runtime_env.APP_NAME,
        "command": "doctor",
        "ok": ok,
        "exit_code": 0 if ok else 1,
        "model": runtime_model,
        "checks": [
            {"name": label, "ok": ok, "detail": detail}
            for label, ok, detail in checks
        ],
    }


def cli_model_smoke_payload(runtime_model: str, ok: bool, detail: str) -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "model-smoke",
        "ok": ok,
        "exit_code": 0 if ok else 1,
        "model": runtime_model,
        "response": detail,
    }


def cli_usage_error_payload(errors: list[str]) -> dict:
    return {
        "app": runtime_env.APP_NAME,
        "command": "args",
        "ok": False,
        "exit_code": 2,
        "errors": errors,
    }


def cli_self_check_payload(checks: list[tuple[str, bool, str]]) -> dict:
    ok = all(ok for _label, ok, _detail in checks)
    return {
        "app": runtime_env.APP_NAME,
        "command": "self-check",
        "ok": ok,
        "exit_code": 0 if ok else 1,
        "checks": [
            {"name": label, "ok": ok, "detail": detail}
            for label, ok, detail in checks
        ],
    }


def print_cli_usage_error(errors: list[str], json_output: bool) -> None:
    if json_output:
        print(json.dumps(cli_usage_error_payload(errors), ensure_ascii=False))
    else:
        print(format_cli_unknown_args(runtime_env.APP_NAME, errors, runtime_env.MODEL, runtime_env.WORKSPACE_EXTENSION_DIR))


def print_cli_payload(
    payload: dict[str, object],
    json_output: bool,
    display_key: str = "text",
) -> None:
    """Render a CLI payload consistently for human and machine consumers."""
    if json_output:
        print(json.dumps(payload, ensure_ascii=False))
        return
    print(payload[display_key])


def format_provider_status(model: str | None = None) -> str:
    config = config_store.load_config()
    provider = provider_config_from_config(config)
    active_model = active_model_from_config(config, model, runtime_env.MODEL)
    return package_format_provider_status(
        active_model,
        provider,
        compaction_run.get_context_window_size(active_model),
        compaction_run.get_auto_compact_threshold(active_model),
        bool(runtime_env.API_KEY),
        bool(runtime_env.BASE_URL),
        compaction_run.MAX_OUTPUT_TOKENS_FOR_SUMMARY,
        compaction_run.AUTOCOMPACT_BUFFER,
    )
