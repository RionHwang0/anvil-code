"""CLI presentation helpers for Anvil Code."""
from __future__ import annotations



ANSI_RESET = "\033[0m"
ANSI_BLUE = "\033[38;5;27m"
ANSI_BLUE_BOLD = "\033[1;38;5;27m"
ANSI_BLUE_BG = "\033[48;5;27;38;5;231m"
ANSI_MUTED = "\033[38;5;245m"
ANSI_GREEN = "\033[38;5;41m"
ANSI_YELLOW = "\033[38;5;220m"
ANSI_CYAN = "\033[38;5;45m"
ANSI_RED = "\033[38;5;203m"


def blue(text: str) -> str:
    return f"{ANSI_BLUE}{text}{ANSI_RESET}"


def blue_bold(text: str) -> str:
    return f"{ANSI_BLUE_BOLD}{text}{ANSI_RESET}"


def blue_badge(text: str) -> str:
    return f"{ANSI_BLUE_BG} {text} {ANSI_RESET}"


def muted(text: str) -> str:
    return f"{ANSI_MUTED}{text}{ANSI_RESET}"


def green(text: str) -> str:
    return f"{ANSI_GREEN}{text}{ANSI_RESET}"


def yellow(text: str) -> str:
    return f"{ANSI_YELLOW}{text}{ANSI_RESET}"


def cyan(text: str) -> str:
    return f"{ANSI_CYAN}{text}{ANSI_RESET}"


def red(text: str) -> str:
    return f"{ANSI_RED}{text}{ANSI_RESET}"


COMMAND_GROUPS: list[tuple[str, list[str]]] = [
    ("Session", [
        "/help",
        "/shortcuts",
        "/?",
        "/version",
        "/doctor",
        "/model",
        "/memory",
        "/context",
        "/qa-eval",
        "/model-smoke",
        "/status",
        "/cwd",
        "/compact-now",
        "/prune-media-now",
        "/clear",
        "/sessions [filter]",
        "/attach <image-path>",
        "/images",
        "/detach <image-id|all>",
        "/exit",
        "/quit",
    ]),
    ("Built-ins", [
        "/init [instructions]",
        "/review [focus]",
    ]),
    ("Worktree", [
        "/dirs",
    ]),
    ("Snapshots", [
        "/diffs",
    ]),
    ("Tools", [
        "/tools",
        "/tasks",
        "/task <task-id>",
        "/kill <task-id>",
    ]),
    ("Permissions", [
        "/permissions",
        "/permission-always",
    ]),
    ("Config", [
        "/provider [model]",
        "/instructions",
    ]),
    ("Extensions", [
        "/commands",
        "/agents",
    ]),
]


def format_cli_missing_named_item(subject: str, name: str, available_names) -> str:
    available = ", ".join(sorted(str(item) for item in available_names)) or "(없음)"
    return f"{subject} 찾을 수 없습니다: {name}. 사용 가능: {available}"


def format_cli_unknown_slash_command(command: str) -> str:
    return (
        f"알 수 없는 slash command: /{command}\n"
        "사용 가능한 명령은 /help 또는 /help <검색어> 로 확인하세요."
    )


def format_cli_provider_retry(attempt: int, max_attempts: int, sleep_seconds: int) -> str:
    return f"[provider 재시도 {attempt}/{max_attempts}: {sleep_seconds}s 후 재시도]"


def format_cli_compaction_started() -> str:
    return "[컨텍스트 압축 중... 대화 요약 생성]"


def format_cli_compaction_completed(message_count: int) -> str:
    return f"완료 ({message_count}개 메시지 → 1개로 압축)"


def format_cli_compaction_failed(error: object) -> str:
    return f"압축 실패: {error}"


def format_cli_context_overflow_retry() -> str:
    return "[컨텍스트 초과 감지: 압축 후 재시도]"


def format_cli_manual_compaction_completed(message_count: int) -> str:
    return f"수동 컨텍스트 압축 완료: {message_count}개 메시지"


def format_cli_manual_prune_completed(prune_payload: dict[str, object]) -> str:
    return (
        "수동 provider pruning 완료: "
        f"media_blocks={prune_payload.get('pruned_blocks', 0)}, "
        f"messages={prune_payload.get('pruned_messages', 0)}, "
        f"text_messages={prune_payload.get('pruned_text_messages', 0)}, "
        f"text_chars={prune_payload.get('pruned_text_chars', 0)}"
    )


def format_cli_auto_continue_notice() -> str:
    return "[출력이 길어 자동으로 이어서 생성합니다]"


def format_cli_dependency_missing(package_name: str, install_command: str) -> str:
    return "\n".join([
        f"Error: {package_name} 패키지가 필요합니다.",
        f"  {install_command}",
    ])


def format_cli_env_missing(env_name: str, guidance: str) -> str:
    return "\n".join([
        f"Error: {env_name} 환경변수가 필요합니다.",
        f"  {guidance}",
    ])


def format_cli_error(error: object) -> str:
    message = str(error)
    return message if message.startswith("Error: ") else f"Error: {message}"


def format_cli_permission_noninteractive_denied() -> str:
    return "비대화형 실행에서는 ask 권한 요청을 승인할 수 없습니다."


def format_cli_permission_request(kind: str, subject: str, pattern: str) -> str:
    return f"권한 요청: {kind} '{subject}' (rule: {pattern})"


def format_cli_permission_preview_label() -> str:
    return "변경 미리보기:"


def format_cli_permission_prompt() -> str:
    return "허용하시겠습니까? [y] once / [a] always / [n] deny: "


def format_cli_permission_policy_denied(kind: str, subject: str, pattern: str) -> str:
    return f"권한 정책에 의해 차단되었습니다: {kind} {subject} (rule: {pattern})"


def format_cli_permission_request_denied(kind: str, subject: str) -> str:
    return f"권한 요청이 거부되었습니다: {kind} {subject}"


def format_cli_help(
    extension_dir: str,
    query: str = "",
    command_groups: list[tuple[str, list[str]]] | None = None,
) -> str:
    raw_query = query.strip()
    needle = raw_query.lower()
    title_suffix = f" matching '{raw_query}'" if raw_query else ""
    lines = [f"Anvil Code commands{title_suffix}", ""]
    matched = False
    for title, commands in (command_groups or COMMAND_GROUPS):
        filtered = [
            command for command in commands
            if not needle or needle in command.lower() or needle in title.lower()
        ]
        if not filtered:
            continue
        matched = True
        lines.append(f"{title}:")
        lines.append("  " + "  ".join(filtered))
    if needle and not matched:
        lines.append(f"No slash commands matched: {raw_query}")
    lines.extend([
        "",
        f"Workspace extensions: {extension_dir}/{{command,commands}}/**/*.md become slash commands.",
        "Tip: use /help <text> to filter this list.",
    ])
    return "\n".join(lines)


def format_cli_args_help(app_name: str, default_model: str, extension_dir: str) -> str:
    return "\n".join([
        f"{app_name}",
        "",
        "Usage:",
        "  anvil",
        "  anvil -p \"<prompt>\"            answer one prompt and exit (\"-\" reads stdin; add --json)",
        "  anvil -c | --continue           continue the latest session of this folder",
        "  anvil --resume <session-id>     continue a saved session",
        "  anvil --permission-mode <default|acceptEdits|autoApprove|plan>   autoApprove: never ask for approval",
        "      (to keep it: \"permissions\": {\"defaultMode\": \"autoApprove\"} in config.jsonc; shift+tab changes it on screen)",
        "  anvil -p \"...\" --auto-approve   approve every action that would ask (unattended runs)",
        "  anvil -p \"...\" --output-format stream-json   one JSON event per line as the run proceeds",
        "  anvil -p \"...\" --max-turns <n>   stop after n model steps",
        "  anvil --help",
        "  anvil --version",
        "  anvil --agents",
        "  anvil --shortcuts",
        "  anvil --commands [filter]",
        "  anvil --cwd",
        "  anvil --dirs",
        "  anvil --instructions",
        "  anvil --model-info",
        "  anvil --provider [model]",
        "  anvil --status",
        "  anvil --tools",
        "  anvil --sessions [filter]",
        "  anvil --permissions [id]",
        "  anvil --doctor",
        "  anvil --self-check",
        "  anvil --model-smoke [--model <name>] [--base-url <url>] [--timeout <s>] [--api-key-prompt | --api-key-stdin]",
        "  anvil <command> --json",
        "",
        "Options:",
        "  --help            show this help and exit",
        "  --version         show product identity and exit",
        "  --agents          list configured agents and exit",
        "  --shortcuts       show common slash commands and exit",
        "  --commands        show slash command catalog and exit",
        "  --cwd             show working directories and exit",
        "  --dirs            show additional working directories and exit",
        "  --instructions    show configured prompt instructions and exit",
        "  --model-info      show active model and endpoint and exit",
        "  --provider        show provider/runtime limits and exit",
        "  --status          show startup status and exit",
        "  --tools           show registered tools and exit",
        "  --sessions        list saved sessions and exit",
        "  --permissions     inspect active permission policy and exit",
        "  --doctor          check runtime readiness and exit",
        "  --self-check      verify local naming, model, directory, and secret hygiene",
        "  --model-smoke     verify the current model with a tiny live request",
        "  --model <name>    override the configured model for non-interactive checks",
        "  --base-url <url>  override OPENAI_BASE_URL for non-interactive checks",
        "  --timeout <sec>   set model smoke request timeout in seconds",
        "  --api-key-prompt  read OPENAI_API_KEY with hidden terminal input",
        "  --api-key-stdin   read OPENAI_API_KEY from the first stdin line",
        "  --json            print non-interactive results as JSON",
        "",
        "Exit codes:",
        "  0  success",
        "  1  readiness/model check failed",
        "  2  invalid command-line option",
        "",
        f"Default model: {default_model}",
        f"Workspace extensions: {extension_dir}/",
        "",
        "Inside the REPL, type /help for slash commands.",
    ])


def format_cli_version(app_name: str, default_model: str, extension_dir: str) -> str:
    return "\n".join([
        app_name,
        f"default model: {default_model}",
        f"extension dir: {extension_dir}",
    ])


def format_cli_unknown_args(app_name: str, args: list[str], default_model: str, extension_dir: str) -> str:
    unknown = " ".join(args)
    return "\n".join([
        f"Error: unknown option(s): {unknown}",
        "",
        format_cli_args_help(app_name, default_model, extension_dir),
    ])


def format_cli_shortcuts(basic: bool = False) -> str:
    if basic:
        return "\n".join([
            "Anvil Code quick commands",
            "",
            "  /status      show session, model, cwd, tokens",
            "  /cwd         show current and extra working directories",
            "  /version     show product identity",
            "  /model       show active model and endpoint",
        "  /attach      attach an image for GLM-OCR before the next request",
        "  /images      show images waiting for the next request",
        "  /detach      remove an attached image before sending",
        "  /doctor      check runtime readiness",
            "  /model-smoke verify the current model with a tiny live request",
            "  /help        show slash commands",
            "  /clear       reset the current conversation",
            "  /sessions    list saved sessions",
            "  /exit        quit",
            "  /quit        quit",
            "",
            "Tip: type a normal request without a slash to ask the agent.",
        ])
    return "\n".join([
        "Anvil Code quick commands",
        "",
        "  /status      show session, model, cwd, tokens, permissions",
        "  /cwd         show current and extra working directories",
        "  /version     show product identity",
        "  /model       show active model and endpoint",
        "  /attach      attach an image for GLM-OCR before the next request",
        "  /images      show images waiting for the next request",
        "  /detach      remove an attached image before sending",
        "  /compact-now compact the current conversation immediately",
        "  /prune-media-now prune large media/text blocks before retry",
        "  /doctor      check runtime readiness",
        "  /model-smoke verify the current model with a tiny live request",
        "  /init        create or refresh project instructions",
        "  /review      inspect current workspace changes",
        "  /help        show all slash commands",
        "  /clear       reset the current conversation",
        "  /sessions    list saved sessions",
        "  /tools       inspect enabled tools",
        "  /permissions inspect active permission policy",
        "  /diffs       show file changes captured by snapshots",
        "  /exit        quit",
        "  /quit        quit",
        "",
        "Tip: type a normal request without a slash to ask the agent.",
    ])


def format_cli_doctor(app_name: str, checks: list[tuple[str, bool, str]]) -> str:
    lines = [f"{app_name} doctor", ""]
    for label, ok, detail in checks:
        state = "ok" if ok else "warn"
        suffix = f" - {detail}" if detail else ""
        lines.append(f"  [{state}] {label}{suffix}")
    return "\n".join(lines)


def format_cli_model_smoke(app_name: str, model: str, ok: bool, detail: str) -> str:
    state = "ok" if ok else "warn"
    return "\n".join([
        f"{app_name} model smoke",
        "",
        f"  [ok] model - {model}",
        f"  [{state}] response - {detail}",
    ])


def format_cli_model_current(app_name: str, model: str, base_url: str | None = None) -> str:
    return "\n".join([
        f"{app_name} model",
        "",
        f"  model: {model}",
        f"  base url: {base_url or 'OpenAI default'}",
        "  smoke: /model-smoke",
    ])


def format_cli_cwd(cwd: str, additional_dirs: list[str] | None = None) -> str:
    lines = [
        "working directories",
        f"  cwd: {cwd}",
    ]
    if additional_dirs:
        lines.append("  extra:")
        lines.extend(f"    {directory}" for directory in additional_dirs)
    else:
        lines.append("  extra: none")
    return "\n".join(lines)


def format_cli_session_ids(session_ids: list[str], session_filter: str = "") -> str:
    needle = session_filter.strip().lower()
    sessions = sorted(str(session_id) for session_id in session_ids)
    if needle:
        sessions = [session_id for session_id in sessions if needle in session_id.lower()]
    if sessions:
        return "\n".join(sessions)
    if needle:
        return f"저장된 세션 없음 (filter: {session_filter.strip()})"
    return "저장된 세션 없음"


def format_cli_thinking(app_name: str, model: str, elapsed_seconds: float = 0.0) -> str:
    return f"{blue_badge('THINKING')} {blue_bold(app_name)} {muted('model')} {model} {muted('elapsed')} {elapsed_seconds:.1f}s"


def format_cli_first_token(elapsed_seconds: float) -> str:
    return f"{cyan('╭─')} {blue_badge('STREAM')} first token after {elapsed_seconds:.1f}s"


def format_cli_completed(elapsed_seconds: float) -> str:
    return f"{cyan('╰─')} {blue_badge('DONE')} completed in {elapsed_seconds:.1f}s"


def format_cli_tool_plan(tool_count: int, elapsed_seconds: float = 0.0) -> str:
    noun = "tool call" if tool_count == 1 else "tool calls"
    return f"{blue_badge('TOOLS')} running {green(str(tool_count))} {noun}  {muted('elapsed')} {elapsed_seconds:.1f}s"


def format_assistant_stream_prefix(app_name: str) -> str:
    return f"\n{cyan('│')} {blue_bold(app_name)} "


def format_tool_run_header(tool_name: str, preview: str = "") -> str:
    suffix = f": {preview}" if preview else ""
    return f"{blue('▶')} {blue_bold(tool_name)}{muted(suffix)}"


def format_tool_error_line(error_text: str) -> str:
    return f"  {red('failed')} {error_text}"


def format_tool_truncation_notice(line_count: int) -> str:
    return muted(f"... ({line_count} lines)")


def format_tool_result_preview(lines: list[str], max_lines: int = 8) -> str:
    visible = list(lines[:max_lines])
    if len(lines) > max_lines:
        visible.append(format_tool_truncation_notice(len(lines)))
    return "\n".join(f"  {muted('│')} {line}" for line in visible)


def format_cli_status(
    app_name: str,
    session_id: str,
    model: str,
    cwd: str,
    message_count: int,
    prompt_tokens: int,
    context_window: int,
    threshold: int,
    additional_dirs: list[str],
    permission_overlay: dict | None,
) -> str:
    lines = [
        f"{app_name} status",
        f"session: {session_id}",
        f"model: {model}",
        f"cwd: {cwd}",
        f"messages: {message_count}",
        format_token_status(prompt_tokens, context_window, threshold, color=False),
        f"session permissions: {'active' if permission_overlay else 'none'}",
    ]
    if additional_dirs:
        lines.append(f"extra dirs: {', '.join(additional_dirs)}")
    return "\n".join(lines)


def format_additional_dirs(dirs: object) -> str:
    if isinstance(dirs, list) and dirs:
        return "\n".join(["추가 작업 디렉토리:", *[f"  {directory}" for directory in dirs]])
    return "등록된 추가 디렉토리 없음. 설정 파일의 additionalWorkingDirectories 에 추가하세요."


def format_token_status(
    prompt_tokens: int,
    context_window: int,
    threshold: int,
    color: bool = True,
) -> str:
    pct = round((prompt_tokens / context_window) * 100) if context_window else 0
    text = f"[tokens: {prompt_tokens:,} / {context_window:,} ({pct}%) | compact at: {threshold:,}]"
    if not color:
        return text
    color_code = "\033[31m" if pct >= 80 else "\033[33m" if pct >= 60 else "\033[90m"
    return f"{color_code}{text}\033[0m"
