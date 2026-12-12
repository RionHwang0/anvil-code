"""Side-effect-free command-line argument parsing."""
from __future__ import annotations

from typing import cast


def pop_json_flag(argv: list[str]) -> tuple[list[str], bool]:
    return [arg for arg in argv if arg != "--json"], "--json" in argv


def pop_value_arg(
    argv: list[str],
    option: str,
    *,
    parse=lambda value: value,
    invalid_message: str | None = None,
) -> tuple[list[str], object | None, str | None]:
    remaining: list[str] = []
    override: object | None = None
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg == option:
            if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
                return argv, None, f"{option} requires a value"
            try:
                override = parse(argv[index + 1])
            except (TypeError, ValueError):
                return argv, None, invalid_message or f"{option} has an invalid value"
            index += 2
            continue
        remaining.append(arg)
        index += 1
    return remaining, override, None


def pop_model_arg(argv: list[str]) -> tuple[list[str], str | None, str | None]:
    remaining, value, error = pop_value_arg(argv, "--model")
    return remaining, str(value) if value is not None else None, error


def pop_base_url_arg(argv: list[str]) -> tuple[list[str], str | None, str | None]:
    remaining, value, error = pop_value_arg(argv, "--base-url")
    return remaining, str(value) if value is not None else None, error


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(value)
    return parsed


def pop_timeout_arg(argv: list[str]) -> tuple[list[str], float | None, str | None]:
    remaining, value, error = pop_value_arg(
        argv,
        "--timeout",
        parse=_positive_float,
        invalid_message="--timeout must be a positive number",
    )
    return remaining, cast(float | None, value), error


PERMISSION_MODE_NAMES = ("default", "acceptEdits", "autoApprove", "plan")
OUTPUT_FORMAT_NAMES = ("text", "json", "stream-json")


def pop_run_options(argv: list[str]) -> tuple[list[str], dict[str, object], str | None]:
    """Options that choose how a session runs, removed from ``argv``.

    -p/--print <prompt>   answer one prompt without the terminal UI ("-" reads stdin)
    -c/--continue         continue the most recent session started in this folder
    --resume <id>         continue a named session
    --permission-mode M   default, acceptEdits, autoApprove (approvals off) or plan
    --auto-approve        with --print: approve every action that would ask
    --output-format F     with --print: text (default), json, or stream-json (one event per line)
    --max-turns N         with --print: stop after N model steps
    """
    options: dict[str, object] = {
        "print_prompt": None,
        "continue": False,
        "resume": None,
        "permission_mode": None,
        "auto_approve": False,
        "output_format": None,
        "max_turns": None,
    }
    remaining: list[str] = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        value = argv[index + 1] if index + 1 < len(argv) else None
        if arg in {"-p", "--print"}:
            if value is None or (value.startswith("--") and value != "-"):
                options["print_prompt"] = "-"
                index += 1
            else:
                options["print_prompt"] = value
                index += 2
            continue
        if arg in {"-c", "--continue"}:
            options["continue"] = True
            index += 1
            continue
        if arg == "--resume":
            if value is None or value.startswith("-"):
                return argv, options, "--resume requires a session id (see --sessions)"
            options["resume"] = value
            index += 2
            continue
        if arg == "--permission-mode":
            if value not in PERMISSION_MODE_NAMES:
                return argv, options, "--permission-mode must be one of: " + ", ".join(PERMISSION_MODE_NAMES)
            options["permission_mode"] = value
            index += 2
            continue
        if arg == "--auto-approve":
            options["auto_approve"] = True
            index += 1
            continue
        if arg == "--output-format":
            if value not in OUTPUT_FORMAT_NAMES:
                return argv, options, "--output-format must be one of: " + ", ".join(OUTPUT_FORMAT_NAMES)
            options["output_format"] = value
            index += 2
            continue
        if arg == "--max-turns":
            if value is None or not value.isdigit() or int(value) < 1:
                return argv, options, "--max-turns must be a positive whole number"
            options["max_turns"] = int(value)
            index += 2
            continue
        remaining.append(arg)
        index += 1
    for name, flag in (("auto_approve", "--auto-approve"), ("output_format", "--output-format"), ("max_turns", "--max-turns")):
        if options[name] and options["print_prompt"] is None:
            return argv, options, f"{flag} is only for --print runs"
    return remaining, options, None


def textual_available() -> bool:
    try:
        import textual  # noqa: F401
    except ImportError:
        return False
    return True
