"""Shell analysis helpers for Anvil Code Bash tooling."""
from __future__ import annotations

import os
import re
import shlex
import glob
from pathlib import Path

from anvil_code.path_utils import expand_path


BASH_PATH_OPTIONS_BY_COMMAND: dict[str, set[str]] = {
    "*": {
        "--config",
        "--directory",
        "--file",
        "--files-from",
        "--input",
        "--output",
        "--output-dir",
        "--path",
        "--root",
        "--workdir",
    },
    "awk": {"-f"},
    "curl": {"-b", "--cookie", "-c", "--cookie-jar", "-K", "--config", "-o", "--output", "--output-dir"},
    "git": {"-C", "--git-dir", "--work-tree"},
    "grep": {"-f", "--file"},
    "rg": {"--files-from", "--glob-from", "--ignore-file"},
    "sed": {"-f", "--file"},
    "tar": {"-C", "--directory", "-f", "--file"},
}
BASH_POSITIONAL_PATH_COMMANDS = {
    "awk",
    "cat",
    "cd",
    "chmod",
    "chown",
    "cp",
    "grep",
    "head",
    "less",
    "ln",
    "ls",
    "mkdir",
    "mv",
    "node",
    "npm",
    "npx",
    "rg",
    "python",
    "python3",
    "pytest",
    "sed",
    "tail",
    "test",
    "touch",
    "ts-node",
    "wc",
}
ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
BASH_REDIRECT_TOKENS = {">", ">>", "<", "<>", ">|", "2>", "2>>", "&>", "&>>"}
BASH_COMMAND_SEPARATORS = {";", "&&", "||", "|", "&"}
BASH_COMMAND_WRAPPERS = {"builtin", "command", "env", "exec", "nohup", "time"}
BASH_WRAPPER_OPTIONS_WITH_VALUES = {
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "time": {"-f", "--format", "-o", "--output"},
}
ZSH_DANGEROUS_COMMANDS = {
    "zmodload", "emulate", "sysopen", "sysread", "syswrite", "sysseek",
    "zpty", "ztcp", "zsocket", "zf_rm", "zf_mv", "zf_ln", "zf_chmod",
    "zf_chown", "zf_mkdir", "zf_rmdir", "zf_chgrp",
}
DANGEROUS_BASH_PATTERNS = [
    (re.compile(r">\s*/dev/(s?da|nvme|hd)[a-z0-9]"), "디스크 장치에 직접 쓰기"),
    (re.compile(r"rm\s+-[a-z]*r[a-z]*f[a-z]*\s+/(?!\w)"), "rm -rf /"),
    (re.compile(r"mkfs|dd\s+.*of=/dev/"), "파티션 포맷 또는 디스크 덮어쓰기"),
    (re.compile(r":\(\)\s*\{.*:\|:&\s*\}"), "Fork Bomb"),
]


def check_bash_safety(command: str) -> str | None:
    parts = command.strip().split()
    base_cmd = parts[0].split("/")[-1] if parts else ""
    if base_cmd in ZSH_DANGEROUS_COMMANDS:
        return f"위험한 명령 차단: '{base_cmd}'은 허용되지 않습니다."
    for pattern, message in DANGEROUS_BASH_PATTERNS:
        if pattern.search(command):
            return f"위험한 명령 차단: {message}"
    return None


READ_ONLY_COMMANDS = frozenset({
    "ls", "pwd", "cat", "head", "tail", "wc", "stat", "file", "du", "df", "tree",
    "grep", "egrep", "fgrep", "rg", "which", "type", "whoami", "id", "uname", "date",
    "hostname", "echo", "printf", "true", "false", "test", "[", "basename", "dirname",
    "realpath", "readlink", "sort", "uniq", "cut", "tr", "nl", "diff", "cmp", "comm",
    "column", "jq", "env", "printenv", "ps", "uptime", "cd", "md5sum", "sha1sum",
    "sha256sum", "shasum", "md5", "strings", "hexdump", "xxd", "seq", "sleep",
})
READ_ONLY_GIT_SUBCOMMANDS = frozenset({
    "status", "diff", "log", "show", "blame", "branch", "remote", "tag", "describe",
    "rev-parse", "rev-list", "ls-files", "ls-tree", "shortlog", "config",
    "cat-file", "grep", "reflog", "merge-base", "name-rev", "whatchanged",
})
# Arguments that turn an otherwise read-only git subcommand into a change.
GIT_CHANGING_ARGUMENTS = {
    "branch": {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy", "--set-upstream-to", "-u", "--unset-upstream", "--edit-description", "-f", "--force"},
    "remote": {"add", "remove", "rm", "rename", "set-url", "set-head", "set-branches", "prune", "update"},
    "tag": {"-d", "--delete", "-a", "-s", "-f", "--force", "-m"},
    "config": {"--add", "--unset", "--unset-all", "--replace-all", "--rename-section", "--remove-section", "-e", "--edit", "--global", "--system"},
    "reflog": {"expire", "delete"},
}
READ_ONLY_VERSION_FLAGS = frozenset({"--version", "-V", "-v", "--help", "-h"})
FIND_CHANGING_ARGUMENTS = frozenset({
    "-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls",
})
READ_ONLY_REDIRECT_TARGETS = frozenset({"/dev/null", "&1", "&2"})  # "2>&1" lexes as 2, >&, 1


def _simple_command_is_read_only(parts: list[str]) -> bool:
    while parts and "=" in parts[0] and not parts[0].startswith(("-", "/", ".")):
        parts = parts[1:]  # leading VAR=value assignments
    if not parts:
        return True
    name = parts[0].split("/")[-1]
    arguments = parts[1:]
    if name == "git":
        # Skip global options such as -C <dir> and --no-pager.
        index = 0
        while index < len(arguments) and arguments[index].startswith("-"):
            index += 2 if arguments[index] in {"-C", "-c", "--git-dir", "--work-tree"} else 1
        if index >= len(arguments):
            return True
        subcommand = arguments[index]
        rest = arguments[index + 1:]
        if subcommand == "stash":
            return bool(rest) and rest[0] in {"list", "show"}
        if subcommand not in READ_ONLY_GIT_SUBCOMMANDS:
            return False
        if subcommand == "branch" and any(not item.startswith("-") for item in rest):
            return False  # "git branch <name>" creates a branch
        if subcommand == "tag" and any(not item.startswith("-") for item in rest) and "-l" not in rest and "--list" not in rest:
            return False
        if subcommand == "config" and len([item for item in rest if not item.startswith("-")]) >= 2:
            return False  # "git config key value" writes
        blocked = GIT_CHANGING_ARGUMENTS.get(subcommand, set())
        return not any(item in blocked for item in rest)
    if name == "find":
        return not any(item in FIND_CHANGING_ARGUMENTS for item in arguments)
    if name == "env":
        return not arguments  # "env VAR=x command" runs a command
    if name == "printenv":
        return not any("=" in item for item in arguments)
    if name in READ_ONLY_COMMANDS:
        if name in {"sort", "uniq", "tree", "column"} and any(item in {"-o", "--output"} or item.startswith("--output=") for item in arguments):
            return False
        return True
    if arguments and all(item in READ_ONLY_VERSION_FLAGS for item in arguments):
        return True  # e.g. "python --version"
    return False


def bash_command_is_read_only(command: str) -> bool:
    """True only when every part of the command line just inspects state.

    Used to skip the approval prompt for harmless commands. Anything this
    cannot fully understand (substitutions, redirects to files, unknown
    commands) is treated as not read-only and goes through approval.
    """
    from anvil_code.platform_shell import current_shell

    if current_shell().kind == "powershell":
        return False  # these rules read bash syntax only; PowerShell commands always ask

    text = command.strip()
    if not text or len(text) > 2_000:
        return False
    if "`" in text or "$(" in text or "<(" in text or ">(" in text or "\n" in text:
        return False
    try:
        tokens = bash_lex_tokens(text)
    except ValueError:
        return False
    current: list[str] = []
    commands: list[list[str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in BASH_COMMAND_SEPARATORS:
            if token == "&":
                return False  # background jobs are not plain inspection
            commands.append(current)
            current = []
        elif token != "<" and (token in BASH_REDIRECT_TOKENS or (">" in token and not token.strip("<>&|0123456789"))):
            target = tokens[index + 1] if index + 1 < len(tokens) else ""
            if target not in READ_ONLY_REDIRECT_TARGETS and target not in {"1", "2"}:
                return False
            index += 1
        elif token == "<" or (token.startswith("<") and not token.strip("<")):
            index += 1  # reading from a file
        elif token in {"(", ")", "{", "}", "!"} or token.startswith(("(", "{")):
            return False
        else:
            current.append(token)
        index += 1
    commands.append(current)
    if not any(commands):
        return False
    return all(_simple_command_is_read_only(list(parts)) for parts in commands if parts)


# Commands whose first argument selects what they do: the rule keeps it.
SUBCOMMAND_TOOLS = frozenset({
    "git", "npm", "pnpm", "yarn", "npx", "docker", "podman", "cargo", "go", "kubectl",
    "pip", "pip3", "uv", "poetry", "gradle", "mvn", "dotnet", "bundle", "make",
})
# Never offered as a standing rule: each use is confirmed.
NO_PREFIX_RULE_COMMANDS = frozenset({
    "rm", "sudo", "su", "dd", "mkfs", "chmod", "chown", "kill", "pkill", "killall",
    "shutdown", "reboot", "curl", "wget", "ssh", "scp", "rsync", "eval", "exec", "sh", "bash", "zsh",
    "mv", "truncate", "xargs", "docker", "podman", "kubectl",
})
NO_PREFIX_RULE_SUBCOMMANDS = frozenset({
    ("git", "push"), ("git", "commit"), ("git", "merge"), ("git", "pull"), ("git", "stash"), ("git", "reset"), ("git", "clean"), ("git", "checkout"), ("git", "restore"),
    ("git", "rebase"), ("git", "branch"), ("git", "tag"), ("git", "config"), ("git", "rm"),
    ("docker", "rm"), ("docker", "rmi"), ("docker", "system"), ("kubectl", "delete"), ("kubectl", "apply"),
    ("npm", "publish"), ("cargo", "publish"), ("pip", "uninstall"),
})


def strip_workspace_cd(command: str, cwd: str | None = None) -> str:
    """Drop a leading ``cd <dir> &&`` when the directory is inside the workspace.

    Models often write ``cd /path/to/project && pytest``. For approval rules
    that is the same as running ``pytest`` here; a cd to anywhere else is kept
    and makes the command line compound.
    """
    text = command.strip()
    try:
        tokens = bash_lex_tokens(text)
    except ValueError:
        return text
    if len(tokens) < 4 or tokens[0] != "cd" or tokens[2] != "&&":
        return text
    base = os.path.realpath(cwd or os.getcwd())
    target = os.path.realpath(os.path.join(base, os.path.expanduser(tokens[1])))
    if target != base and not target.startswith(base + os.sep):
        return text
    marker = text.find("&&")
    return text[marker + 2:].strip() if marker >= 0 else text


def bash_command_is_simple(command: str) -> bool:
    """One command with plain arguments: no chaining, redirection or substitution."""
    text = command.strip()
    if not text or "`" in text or "$(" in text or "<(" in text or ">(" in text or "\n" in text:
        return False
    try:
        tokens = bash_lex_tokens(text)
    except ValueError:
        return False
    for token in tokens:
        if token in BASH_COMMAND_SEPARATORS or token in BASH_REDIRECT_TOKENS:
            return False
        if token and not token.strip("<>&|;(){}0123456789"):
            if any(char in token for char in "<>&|;(){}"):
                return False
    return bool(tokens)


def bash_prefix_rule(command: str) -> str | None:
    """A standing-approval rule for commands like this one, e.g. ``pytest *``.

    Returned only for a single plain command that is not on the confirm-each-
    time list. The rule covers the tool (and its subcommand), not its arguments.
    """
    command = strip_workspace_cd(command)
    if not bash_command_is_simple(command):
        return None
    try:
        parts = bash_lex_tokens(command.strip())
    except ValueError:
        return None
    while parts and "=" in parts[0] and not parts[0].startswith(("-", "/", ".")):
        parts = parts[1:]
    if not parts:
        return None
    name = parts[0].split("/")[-1]
    if name in NO_PREFIX_RULE_COMMANDS or name in BASH_COMMAND_WRAPPERS:
        return None
    prefix = [parts[0]]
    if name in {"python", "python3"} and len(parts) >= 3 and parts[1] == "-m":
        prefix = parts[:3]  # python -m pytest
    elif name in SUBCOMMAND_TOOLS and len(parts) >= 2 and not parts[1].startswith("-"):
        if (name, parts[1]) in NO_PREFIX_RULE_SUBCOMMANDS:
            return None
        prefix = parts[:2]
        if name in {"npm", "pnpm", "yarn"} and parts[1] == "run" and len(parts) >= 3:
            prefix = parts[:3]  # npm run test
    elif name in {"python", "python3", "node", "ruby", "perl", "php"}:
        return None  # "python *" would allow running any script
    return shlex.join(prefix) + " *"


def bash_prefix_rule_matches(rule: str, command: str) -> bool:
    """Whether a stored ``prefix *`` rule covers this command."""
    command = strip_workspace_cd(command)
    if not rule.endswith(" *") or not bash_command_is_simple(command):
        return False
    try:
        wanted = shlex.split(rule[:-2])
        actual = bash_lex_tokens(command.strip())
    except ValueError:
        return False
    while actual and "=" in actual[0] and not actual[0].startswith(("-", "/", ".")):
        actual = actual[1:]
    return bool(wanted) and actual[: len(wanted)] == wanted


def bash_shell_construct_warnings(command: str) -> list[str]:
    warnings: list[str] = []
    try:
        tokens = bash_lex_tokens(command)
    except ValueError as e:
        warnings.append(f"shell tokenization failed; path extraction skipped: {e}")
        tokens = []
    if bash_cd_chain_detected(tokens):
        warnings.append("cd command chain detected; prefer the Bash tool workdir parameter for clearer permissions")
    if "$(" in command or "`" in command:
        warnings.append("command substitution detected; path extraction may be incomplete")
    if re.search(r"(^|[^<])<\s*\(", command) or re.search(r">\s*\(", command):
        warnings.append("process substitution detected; nested path extraction is best-effort")
    if re.search(r"(^|[;&|])\s*\(", command):
        warnings.append("subshell/group command detected; path extraction may be incomplete")
    if re.search(r"\b(for|while|until|case|if)\b", command):
        warnings.append("compound shell syntax detected; path extraction may be incomplete")
    if "<<" in command:
        warnings.append("heredoc/herestring detected; embedded paths are not extracted")
    return warnings


def bash_cd_chain_detected(tokens: list[str]) -> bool:
    command_name = ""
    seen_cd = False
    for token in tokens:
        if token in BASH_COMMAND_SEPARATORS:
            if seen_cd:
                command_name = ""
            continue
        if not command_name:
            command_name = bash_base_command(token)
            if command_name == "cd":
                seen_cd = True
            elif seen_cd:
                return True
    return False


def bash_lex_tokens(command: str) -> list[str]:
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    raw_tokens = list(lexer)
    tokens: list[str] = []
    idx = 0
    while idx < len(raw_tokens):
        token = raw_tokens[idx]
        next_token = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else ""
        if re.fullmatch(r"\d+", token) and next_token in {">", ">>", "<", "<>"}:
            tokens.append(token + next_token)
            idx += 2
            continue
        tokens.append(token)
        idx += 1
    return tokens


def bash_command_wrappers(command: str) -> list[str]:
    try:
        tokens = bash_lex_tokens(command)
    except ValueError:
        return []
    wrappers: list[str] = []
    expect_wrapper_value = False
    current_wrapper = ""
    command_name = ""
    for token in tokens:
        if token in BASH_COMMAND_SEPARATORS:
            expect_wrapper_value = False
            current_wrapper = ""
            command_name = ""
            continue
        if bash_assignment_path_values(token):
            continue
        if expect_wrapper_value:
            expect_wrapper_value = False
            continue
        if not command_name:
            command_name = bash_base_command(token)
            if command_name in BASH_COMMAND_WRAPPERS:
                current_wrapper = command_name
                if command_name not in wrappers:
                    wrappers.append(command_name)
            continue
        if current_wrapper:
            if token == "--":
                continue
            if token.startswith("-"):
                if token in BASH_WRAPPER_OPTIONS_WITH_VALUES.get(current_wrapper, set()):
                    expect_wrapper_value = True
                continue
            command_name = bash_base_command(token)
            if command_name in BASH_COMMAND_WRAPPERS:
                current_wrapper = command_name
                if command_name not in wrappers:
                    wrappers.append(command_name)
            else:
                current_wrapper = ""
    return wrappers


def bash_shell_analysis_summary(
    path_candidates: list[str],
    shell_warnings: list[str],
    command_wrappers: list[str] | None = None,
    permission_subjects: list[str] | None = None,
) -> dict[str, object]:
    return {
        "path_candidate_count": len(path_candidates),
        "warning_count": len(shell_warnings),
        "wrapper_count": len(command_wrappers or []),
        "command_wrappers": list(command_wrappers or []),
        "permission_subject_count": len(permission_subjects or []),
        "permission_subjects": list(permission_subjects or []),
        "confidence": "partial" if shell_warnings else "complete",
    }


def bash_permission_subjects(command: str) -> list[str]:
    """Return human-readable command-shape subjects for Bash permission diagnostics."""
    try:
        tokens = bash_lex_tokens(command)
    except ValueError:
        return [command.strip()] if command.strip() else []
    command_parts: list[str] = []
    for token in tokens:
        if token in BASH_COMMAND_SEPARATORS:
            break
        if bash_assignment_path_values(token):
            continue
        command_parts.append(token)
    if not command_parts:
        return [command.strip()] if command.strip() else []
    subjects: list[str] = []
    for idx in range(1, len(command_parts) + 1):
        subjects.append(shlex.join(command_parts[:idx]))
    if len(command_parts) > 1:
        for idx in range(1, len(command_parts)):
            subjects.append(shlex.join(command_parts[:idx]) + " *")
        for idx in range(1, len(command_parts)):
            remaining_argc = len(command_parts) - idx
            prefix = shlex.join(command_parts[:idx])
            subjects.append(f"{prefix} argc={remaining_argc}")
            subjects.append(f"{prefix} argc>={remaining_argc}")
            subjects.append(f"{prefix} argc<={remaining_argc}")
    full = command.strip()
    if full and full not in subjects:
        subjects.insert(0, full)
    return list(dict.fromkeys(subjects))


def bash_analysis_context(command: str, workdir: str) -> dict[str, object]:
    path_candidates = bash_path_candidates(command, workdir)
    shell_warnings = bash_shell_construct_warnings(command)
    command_wrappers = bash_command_wrappers(command)
    permission_subjects = bash_permission_subjects(command)
    return {
        "path_candidates": path_candidates,
        "shell_warnings": shell_warnings,
        "command_wrappers": command_wrappers,
        "permission_subjects": permission_subjects,
        "shell_analysis": bash_shell_analysis_summary(
            path_candidates,
            shell_warnings,
            command_wrappers,
            permission_subjects,
        ),
    }


def bash_started_payload(
    command: str,
    workdir: str,
    timeout: float,
    pid: int,
    path_candidates: list[str],
    shell_warnings: list[str],
    shell_analysis: dict[str, object],
    command_wrappers: list[str] | None = None,
) -> dict[str, object]:
    return {
        "command_preview": command[:200],
        "workdir": workdir,
        "timeout": timeout,
        "pid": pid,
        "path_candidates": path_candidates,
        "shell_warnings": shell_warnings,
        "shell_analysis": shell_analysis,
        "command_wrappers": command_wrappers or [],
    }


def bash_completed_payload(
    command: str,
    workdir: str,
    timeout: float,
    pid: int,
    returncode: int | None,
    duration_ms: int,
    stdout: str | None,
    stderr: str | None,
    truncated: bool,
) -> dict[str, object]:
    return {
        "command_preview": command[:200],
        "workdir": workdir,
        "timeout": timeout,
        "pid": pid,
        "returncode": returncode,
        "duration_ms": duration_ms,
        "stdout_chars": len(stdout or ""),
        "stderr_chars": len(stderr or ""),
        "truncated": truncated,
    }


def bash_failed_payload(
    command: str,
    workdir: str,
    timeout: float,
    pid: int | None,
    duration_ms: int,
    error: str,
    stdout: str | None = None,
    stderr: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "command_preview": command[:200],
        "workdir": workdir,
        "timeout": timeout,
        "pid": pid,
        "duration_ms": duration_ms,
        "error": error,
    }
    if stdout is not None:
        payload["stdout_chars"] = len(stdout or "")
    if stderr is not None:
        payload["stderr_chars"] = len(stderr or "")
    return payload


def bash_output_text(stdout: str | None, stderr: str | None) -> str:
    output = stdout or ""
    if stderr:
        output += f"\nSTDERR:\n{stderr}"
    # Color and cursor codes are noise to the model and cost tokens.
    return ANSI_ESCAPE_RE.sub("", output).strip() if "\x1b" in output else output.strip()


def format_bash_tool_result(output: str, returncode: int | None) -> str:
    if returncode:
        output += f"\n\nExit code: {returncode}"
    return output or "(출력 없음)"


def bash_job_record(
    pid: int,
    process: object,
    session_id: str | None,
    command: str,
    workdir: str,
    timeout: float,
    started_at: float,
    started_iso: str,
) -> dict[str, object]:
    return {
        "pid": int(pid),
        "process": process,
        "session_id": session_id,
        "command_preview": command[:200],
        "workdir": workdir,
        "timeout": timeout,
        "started_at": started_at,
        "started_iso": started_iso,
    }


def bash_abort_requested_payload(
    pid: int,
    reason: str,
    command_preview: object,
    workdir: object,
) -> dict[str, object]:
    return {
        "pid": pid,
        "reason": reason,
        "command_preview": command_preview,
        "workdir": workdir,
    }


def bash_output_truncated_payload(
    command: str,
    workdir: str,
    pid: int | None,
    truncation: dict[str, object],
) -> dict[str, object]:
    return {
        "command_preview": command[:200],
        "workdir": workdir,
        "pid": pid,
        **truncation,
    }


def bash_abort_result_message(status: str, pid: int, error: object = None) -> str:
    if status == "missing":
        return f"실행 중인 Bash 작업을 찾을 수 없습니다: {pid}"
    if status == "exited":
        return f"이미 종료된 Bash 작업입니다: {pid}"
    if status == "requested":
        return f"Bash 작업 중단 요청: {pid}"
    if status == "failed":
        return f"Bash 작업 중단 실패: {error}"
    return f"Bash 작업 중단 상태를 알 수 없습니다: {status}"


def bash_base_command(token: str) -> str:
    return Path(token).name


def bash_assignment_path_values(token: str) -> list[str]:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", token):
        return []
    _name, value = token.split("=", 1)
    if not value:
        return []
    if os.pathsep in value and "://" not in value:
        return [part for part in value.split(os.pathsep) if part]
    return [value]


def bash_path_option_specs(command_name: str) -> set[str]:
    specs = set(BASH_PATH_OPTIONS_BY_COMMAND.get("*", set()))
    specs.update(BASH_PATH_OPTIONS_BY_COMMAND.get(command_name, set()))
    return specs


def bash_option_value_candidate(
    token: str,
    command_name: str,
) -> tuple[bool, str | None]:
    specs = bash_path_option_specs(command_name)
    if token in specs:
        return True, None
    if "=" in token:
        option, value = token.split("=", 1)
        if option in specs:
            return False, value
    for option in sorted((item for item in specs if re.fullmatch(r"-[A-Za-z]", item)), key=len, reverse=True):
        if token.startswith(option) and len(token) > len(option):
            return False, token[len(option):]
    if command_name == "tar":
        bundled_with_value = re.fullmatch(r"-[A-Za-z]*f(.+)", token)
        if bundled_with_value:
            return False, bundled_with_value.group(1)
    if command_name == "tar" and re.fullmatch(r"-[A-Za-z]*f", token):
        return True, None
    return False, None


def looks_like_bash_path_token(token: str) -> bool:
    if not token or token.startswith("-") or token.startswith("$"):
        return False
    if "://" in token:
        return False
    return token.startswith(("/", "./", "../", "~")) or "/" in token


def expand_bash_brace_paths(token: str) -> list[str]:
    match = re.search(r"\{([^{}]+)\}", token)
    if not match:
        return [token]
    choices = match.group(1).split(",")
    if len(choices) < 2 or any(not choice for choice in choices):
        return [token]
    prefix = token[:match.start()]
    suffix = token[match.end():]
    return [prefix + choice + suffix for choice in choices]


def expand_bash_glob_paths(token: str, workdir: str, allow_bare: bool = False) -> list[str]:
    if not token or token.startswith("$") or "://" in token:
        return [token]
    if not any(ch in token for ch in "*?["):
        return [token]
    if not looks_like_bash_path_token(token) and not allow_bare:
        return [token]
    pattern = str(Path(expand_path(token, workdir)))
    matches = sorted(glob.glob(pattern))
    return matches


def normalize_bash_path_candidate(
    token: str,
    workdir: str,
    allow_bare: bool = False,
    allow_bare_parent: bool = False,
) -> str | None:
    token = token.strip()
    while token and token[0] in "<>":
        token = token[1:]
    if not token or token in BASH_REDIRECT_TOKENS or token.startswith("$"):
        return None
    looks_like_path = looks_like_bash_path_token(token)
    if not looks_like_path and not allow_bare:
        return None
    candidate = Path(expand_path(token, workdir))
    try:
        if looks_like_path:
            if candidate.exists() or candidate.parent.exists():
                return str(candidate)
        elif allow_bare:
            if candidate.exists() or (allow_bare_parent and candidate.parent.exists()):
                return str(candidate)
    except Exception:
        return None
    return None


def normalize_bash_path_candidates(
    token: str,
    workdir: str,
    allow_bare: bool = False,
    allow_bare_parent: bool = False,
) -> list[str]:
    candidates: list[str] = []
    for expanded in expand_bash_brace_paths(token):
        for globbed in expand_bash_glob_paths(expanded, workdir, allow_bare=allow_bare):
            normalized = normalize_bash_path_candidate(
                globbed,
                workdir,
                allow_bare=allow_bare,
                allow_bare_parent=allow_bare_parent,
            )
            if normalized and normalized not in candidates:
                candidates.append(normalized)
    return candidates


def bash_process_substitution_path_candidates(tokens: list[str], workdir: str) -> list[str]:
    candidates: list[str] = []
    idx = 0
    while idx < len(tokens):
        if tokens[idx] not in {"<(", ">("}:
            idx += 1
            continue
        depth = 1
        inner: list[str] = []
        idx += 1
        while idx < len(tokens) and depth > 0:
            token = tokens[idx]
            if token in {"<(", ">("}:
                depth += 1
                inner.append(token)
            elif token == ")":
                depth -= 1
                if depth > 0:
                    inner.append(token)
            else:
                inner.append(token)
            idx += 1
        if inner:
            try:
                nested_command = shlex.join(inner)
            except Exception:
                nested_command = " ".join(inner)
            for candidate in bash_path_candidates(nested_command, workdir):
                if candidate not in candidates:
                    candidates.append(candidate)
    return candidates


def bash_tokens_without_process_substitution(tokens: list[str]) -> list[str]:
    filtered: list[str] = []
    idx = 0
    while idx < len(tokens):
        if tokens[idx] not in {"<(", ">("}:
            filtered.append(tokens[idx])
            idx += 1
            continue
        depth = 1
        idx += 1
        while idx < len(tokens) and depth > 0:
            token = tokens[idx]
            if token in {"<(", ">("}:
                depth += 1
            elif token == ")":
                depth -= 1
            idx += 1
    return filtered


def bash_path_candidates(command: str, workdir: str) -> list[str]:
    try:
        tokens = bash_lex_tokens(command)
    except ValueError:
        return []
    candidates: list[str] = bash_process_substitution_path_candidates(tokens, workdir)
    tokens = bash_tokens_without_process_substitution(tokens)
    expect_path = False
    current_command = ""
    after_double_dash = False
    wrapper_command = ""
    wrapper_option_expects_value = False
    for token in tokens:
        if token in BASH_COMMAND_SEPARATORS:
            current_command = ""
            after_double_dash = False
            expect_path = False
            wrapper_command = ""
            wrapper_option_expects_value = False
            continue
        assignment_values = bash_assignment_path_values(token)
        if assignment_values:
            for assignment_value in assignment_values:
                normalized = normalize_bash_path_candidate(assignment_value, workdir)
                if normalized and normalized not in candidates:
                    candidates.append(normalized)
            continue
        if not current_command:
            current_command = bash_base_command(token)
            if current_command in BASH_COMMAND_WRAPPERS:
                wrapper_command = current_command
            continue
        if wrapper_command:
            if wrapper_option_expects_value:
                wrapper_option_expects_value = False
                continue
            if not after_double_dash and token == "--":
                after_double_dash = True
                continue
            if not after_double_dash and token.startswith("-"):
                if token in BASH_WRAPPER_OPTIONS_WITH_VALUES.get(wrapper_command, set()):
                    wrapper_option_expects_value = True
                continue
            current_command = bash_base_command(token)
            wrapper_command = current_command if current_command in BASH_COMMAND_WRAPPERS else ""
            after_double_dash = False
            continue
        if token == "--":
            after_double_dash = True
            continue
        candidate_token = token
        allow_bare_candidate = current_command in BASH_POSITIONAL_PATH_COMMANDS
        allow_bare_parent = False
        if expect_path:
            expect_path = False
            allow_bare_candidate = True
            allow_bare_parent = True
        elif not after_double_dash and token in BASH_REDIRECT_TOKENS:
            expect_path = True
            continue
        elif not after_double_dash and any(token.startswith(prefix) for prefix in (">", ">>", "<", "2>", "2>>", "&>", "&>>")):
            candidate_token = re.sub(r"^(?:2>>|2>|&>>|&>|>>|>|<|<>)", "", token)
            allow_bare_candidate = True
            allow_bare_parent = True
        elif not after_double_dash:
            option_expects_path, option_value = bash_option_value_candidate(token, current_command)
            if option_expects_path:
                expect_path = True
                continue
            if option_value is not None:
                candidate_token = option_value
                allow_bare_candidate = True
                allow_bare_parent = True
        normalized_paths = normalize_bash_path_candidates(
            candidate_token,
            workdir,
            allow_bare=allow_bare_candidate,
            allow_bare_parent=allow_bare_parent,
        )
        for normalized in normalized_paths:
            if normalized not in candidates:
                candidates.append(normalized)
    return candidates
