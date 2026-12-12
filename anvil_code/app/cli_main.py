"""Command-line entry: argument handling and starting a session (print mode or the screen)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from anvil_code.cli_ui import (
    format_cli_doctor,
    format_cli_dependency_missing,
    format_cli_args_help,
    format_cli_version,
    format_cli_model_smoke,
)
from anvil_code.cli_args import (
    pop_base_url_arg,
    pop_json_flag,
    pop_model_arg,
    pop_run_options,
    pop_timeout_arg,
    textual_available,
)
from anvil_code.runtime_settings import resolve_runtime_model
from anvil_code.runtime_logging import configure_runtime_logging
from anvil_code.self_check import self_check
from anvil_code.session_format import (
    session_started_payload,
)
from anvil_code.app import (
    runtime_env,
    session_store,
    config_store,
    provider_calls,
    compaction_run,
    tool_table,
    prompt_build,
    cli_info,
    print_mode,
    screen_session,
)


def latest_session_for_cwd(cwd: str | None = None) -> str | None:
    """The most recently saved root session that was started in this folder."""
    target = os.path.realpath(cwd or os.getcwd())
    index = session_store._load_session_index()
    candidates: list[tuple[float, str]] = []
    for session_id in session_store.list_sessions():
        metadata = index.get(session_id) or {}
        if metadata.get("role") not in (None, "root"):
            continue
        recorded = str(metadata.get("cwd") or "")
        if not recorded or os.path.realpath(recorded) != target:
            continue
        try:
            candidates.append(((runtime_env.SESSION_DIR / f"{session_id}.json").stat().st_mtime, session_id))
        except OSError:
            continue
    return max(candidates)[1] if candidates else None


def main(argv: list[str] | None = None) -> int:
    configure_runtime_logging(runtime_env.RUNTIME_PATHS.root / "logs" / "anvil-code.log")
    argv = sys.argv[1:] if argv is None else argv
    original_argv = list(argv)
    if argv and argv[0] == "qa-eval":
        from anvil_code.qa_eval.cli import main as qa_eval_main

        return qa_eval_main(list(argv[1:]), prompt_build.make_qa_judge)
    argv, run_options, run_options_error = pop_run_options(list(argv))
    if run_options_error:
        print(run_options_error, file=sys.stderr)
        return 2
    if argv in (["--help"], ["-h"]):
        print(format_cli_args_help(runtime_env.APP_NAME, runtime_env.MODEL, runtime_env.WORKSPACE_EXTENSION_DIR))
        return 0
    argv, json_output = pop_json_flag(argv)
    exit_code = run_listing_command(argv, json_output)
    if exit_code is not None:
        return exit_code
    key_arg_requested = any(arg in ("--api-key-stdin", "--api-key-prompt") for arg in argv)
    argv_without_key_args = [arg for arg in argv if arg not in ("--api-key-stdin", "--api-key-prompt")]
    argv = argv_without_key_args
    argv, model_override, model_arg_error = pop_model_arg(argv)
    if model_arg_error:
        cli_info.print_cli_usage_error([model_arg_error], json_output)
        return 2
    argv, timeout_seconds, timeout_arg_error = pop_timeout_arg(argv)
    if timeout_arg_error:
        cli_info.print_cli_usage_error([timeout_arg_error], json_output)
        return 2
    argv, base_url_override, base_url_arg_error = pop_base_url_arg(argv)
    if base_url_arg_error:
        cli_info.print_cli_usage_error([base_url_arg_error], json_output)
        return 2
    known_command_args = {"--doctor", "--model-info", "--model-smoke", "--self-check", "--status"}
    unknown_args = [arg for arg in argv if arg.startswith("--") and arg not in known_command_args]
    if unknown_args:
        cli_info.print_cli_usage_error(unknown_args, json_output)
        return 2
    if not argv and run_options.get("print_prompt") is None and any(
        arg.startswith("--")
        for arg in original_argv
    ):
        cli_info.print_cli_usage_error(["non-interactive modifier requires a command such as --doctor, --status, --tools, --sessions, --permissions, or --version"], json_output)
        return 2
    allowed_command_shapes = {(), ("--doctor",), ("--model-info",), ("--model-smoke",), ("--self-check",), ("--status",)}
    if tuple(argv) not in allowed_command_shapes:
        cli_info.print_cli_usage_error(argv, json_output)
        return 2
    if key_arg_requested:
        cli_info.apply_runtime_api_key_args([arg for arg in original_argv if arg in ("--api-key-stdin", "--api-key-prompt")])
    cli_info.set_runtime_base_url(base_url_override)

    if argv == ["--self-check"]:
        checks = self_check(Path(os.getcwd()))
        payload = cli_info.cli_self_check_payload(checks)
        if json_output:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(format_cli_doctor(runtime_env.APP_NAME + " self-check", checks))
        return int(payload["exit_code"])

    config = config_store.load_config()
    tool_warnings = tool_table.reload_tool_registry()
    additional_dirs = config.get("additionalWorkingDirectories", [])
    runtime_model = resolve_runtime_model(config, runtime_env.MODEL, model_override)
    runtime_env.set_active_model(runtime_model)

    exit_code = run_check_command(argv, runtime_model, additional_dirs, json_output, tool_warnings, timeout_seconds)
    if exit_code is not None:
        return exit_code

    return start_session(additional_dirs, runtime_model, run_options, json_output, tool_warnings)


def run_listing_command(argv, json_output) -> int | None:
    """Commands that only list something: --version, --tools, --sessions and the like."""
    if argv in (["--version"], ["-V"]):
        if json_output:
            print(json.dumps(cli_info.cli_version_payload(), ensure_ascii=False))
        else:
            print(format_cli_version(runtime_env.APP_NAME, runtime_env.MODEL, runtime_env.WORKSPACE_EXTENSION_DIR))
        return 0
    if argv == ["--shortcuts"]:
        payload = cli_info.cli_shortcuts_payload()
        cli_info.print_cli_payload(payload, json_output, display_key="shortcuts")
        return 0
    if argv and argv[0] == "--commands":
        if len(argv) > 2:
            cli_info.print_cli_usage_error(["--commands accepts at most one filter"], json_output)
            return 2
        payload = cli_info.cli_commands_payload(argv[1] if len(argv) == 2 else "")
        cli_info.print_cli_payload(payload, json_output, display_key="commands")
        return 0
    if argv == ["--instructions"]:
        payload = cli_info.cli_instructions_payload()
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv and argv[0] == "--sessions":
        if len(argv) > 2:
            cli_info.print_cli_usage_error(["--sessions accepts at most one filter"], json_output)
            return 2
        payload = cli_info.cli_sessions_payload(argv[1] if len(argv) == 2 else "")
        cli_info.print_cli_payload(payload, json_output)
        return 0
    if argv and argv[0] == "--permissions":
        if len(argv) > 2:
            cli_info.print_cli_usage_error(["--permissions accepts at most one session id"], json_output)
            return 2
        payload = cli_info.cli_permissions_payload(argv[1] if len(argv) == 2 else "")
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv == ["--cwd"]:
        config = config_store.load_config()
        payload = cli_info.cli_cwd_payload(config.get("additionalWorkingDirectories", []))
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv == ["--dirs"]:
        config = config_store.load_config()
        payload = cli_info.cli_dirs_payload(config.get("additionalWorkingDirectories", []))
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv == ["--tools"]:
        payload = cli_info.cli_tools_payload()
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv == ["--agents"]:
        payload = cli_info.cli_agents_payload()
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    if argv and argv[0] == "--provider":
        if len(argv) > 2:
            cli_info.print_cli_usage_error(["--provider accepts at most one model"], json_output)
            return 2
        payload = cli_info.cli_provider_payload(argv[1] if len(argv) == 2 else None)
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])
    return None


def run_check_command(argv, runtime_model, additional_dirs, json_output, tool_warnings, timeout_seconds) -> int | None:
    """Commands that need the settings and the model: --status, --doctor, --model-smoke and the like."""
    if argv == ["--status"]:
        context_window = compaction_run.get_context_window_size(runtime_model)
        threshold = compaction_run.get_auto_compact_threshold(runtime_model)
        payload = cli_info.cli_status_payload(
            runtime_model,
            [str(item) for item in additional_dirs],
            context_window,
            threshold,
        )
        cli_info.print_cli_payload(payload, json_output, display_key="status")
        return int(payload["exit_code"])


    if argv == ["--model-info"]:
        payload = cli_info.cli_model_info_payload(runtime_model, runtime_env.model_base_url(runtime_model))
        cli_info.print_cli_payload(payload, json_output)
        return int(payload["exit_code"])

    if argv == ["--doctor"]:
        checks = cli_info.cli_doctor_checks(runtime_model)
        payload = cli_info.cli_doctor_payload(runtime_model, checks)
        if json_output:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(format_cli_doctor(runtime_env.APP_NAME, checks))
        return int(payload["exit_code"])


    if argv == ["--model-smoke"]:
        try:
            smoke_response = provider_calls.run_model_smoke(runtime_model, timeout_seconds=timeout_seconds)
            if json_output:
                print(json.dumps(cli_info.cli_model_smoke_payload(runtime_model, True, smoke_response), ensure_ascii=False))
            else:
                print(format_cli_model_smoke(runtime_env.APP_NAME, runtime_model, True, smoke_response))
            return 0
        except Exception as e:
            error_detail = runtime_env.format_repl_error(e)
            if json_output:
                print(json.dumps(cli_info.cli_model_smoke_payload(runtime_model, False, error_detail), ensure_ascii=False))
            else:
                print(format_cli_model_smoke(runtime_env.APP_NAME, runtime_model, False, error_detail))
            return 1
    return None


def start_session(additional_dirs, runtime_model, run_options, json_output, tool_warnings) -> int:
    """Start a new or resumed session and run it: print mode, or the screen."""
    system_prompt = prompt_build.build_system_prompt(additional_dirs, runtime_model)
    messages = [{"role": "system", "content": system_prompt}]
    session_id = f"session-{int(time.time())}"
    resume_target = str(run_options.get("resume") or "")
    if not resume_target and run_options.get("continue"):
        resume_target = latest_session_for_cwd() or ""
        if not resume_target:
            print("No earlier session was found for this folder; starting a new one.", file=sys.stderr)
    if resume_target:
        resumed = session_store.load_session(resume_target) if resume_target in session_store.list_sessions() else None
        if not resumed:
            print(f"Session not found: {resume_target} (see --sessions)", file=sys.stderr)
            return 2
        # Keep the conversation, refresh the instructions for today's state.
        messages = [{"role": "system", "content": system_prompt}] + [
            message for message in resumed if isinstance(message, dict) and message.get("role") != "system"
        ]
        session_id = resume_target
    # the mode a session starts in: the option, else the environment, else the config (permissions.defaultMode)
    start_mode = str(run_options.get("permission_mode") or os.environ.get("ANVIL_CODE_INITIAL_PERMISSION_MODE")
                     or config_store.load_config().get("permissions", {}).get("defaultMode") or "")
    if start_mode:
        os.environ["ANVIL_CODE_INITIAL_PERMISSION_MODE"] = start_mode
    session_store.update_session_metadata(session_id, role="root", model=runtime_model, cwd=os.getcwd())
    session_store.remove_old_records_in_background(session_id)
    session_payload = session_started_payload(runtime_model, os.getcwd(), runtime_env.WORKSPACE_EXTENSION_DIR)
    session_store.log_event(session_id, "session.started", session_payload)
    context_window = compaction_run.get_context_window_size(runtime_model)
    threshold = compaction_run.get_auto_compact_threshold(runtime_model)

    if run_options.get("print_prompt") is not None:
        return print_mode.run_print_mode(
            str(run_options["print_prompt"]),
            messages,
            system_prompt,
            runtime_model,
            session_id,
            permission_mode=start_mode or "default",
            auto_approve=bool(run_options.get("auto_approve")),
            json_output=json_output,
            output_format=run_options.get("output_format"),
            max_turns=run_options.get("max_turns"),
        )

    if not textual_available():
        print(format_cli_dependency_missing("textual", "pip install -r requirements.txt"))
        return 1

    return screen_session.run_textual_repl(
        runtime_model,
        [str(item) for item in additional_dirs],
        tool_warnings,
        system_prompt,
        messages,
        session_id,
        context_window,
        threshold,
    )
