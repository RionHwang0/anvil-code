"""System prompt assembly for the main session and child agents."""
from __future__ import annotations

import os
import platform
import re
import subprocess
from datetime import date
from pathlib import Path

from anvil_code.builtin_tools import INTERACTIVE_TOOL_NAMES
from anvil_code.config_format import (
    format_config_instruction_lines,
)
from anvil_code.frontmatter import (
    agent_tool_names,
)
from anvil_code.platform_shell import (
    current_shell,
)
from anvil_code.prompt_sections import (
    format_agent_prompt_section,
    format_agent_system_prompt,
    format_config_instruction_prompt_section,
    format_command_prompt_section,
    format_project_instruction_section,
    format_root_system_prompt,
    format_qa_eval_prompt_section,
    project_instruction_candidates,
)
from anvil_code.app import (
    path_rules,
    runtime_env,
    config_store,
    extension_store,
    provider_calls,
    tool_table,
)


# ── 시스템 프롬프트 ───────────────────────────────────────────────────────────


def _read_project_instruction_sections(directory: str) -> list[str]:
    sections = []
    for filename, path in project_instruction_candidates(
        path_rules.instruction_search_dirs_from_cwd(directory),
        path_rules.PROJECT_INSTRUCTION_FILENAMES,
    ):
        try:
            content = path.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if content:
            sections.append(format_project_instruction_section(filename, path, content))
    return sections


def _build_agent_system_prompt(agent: extension_store.AnvilCodeDefinition, model: str = runtime_env.MODEL) -> str:
    cwd = os.getcwd()
    tool_names = [
        name for name in agent_tool_names(agent)
        if name != "Task" and name not in INTERACTIVE_TOOL_NAMES and name in tool_table.TOOL_MAP
    ]
    return format_agent_system_prompt(
        app_name=runtime_env.APP_NAME,
        agent=agent,
        model=model,
        cwd=cwd,
        today=date.today().isoformat(),
        project_instruction_sections=_read_project_instruction_sections(cwd),
        available_tool_names=tool_names,
    )


def _format_command_prompt_section(commands: dict[str, extension_store.CoreCommand]) -> str:
    return format_command_prompt_section(commands, runtime_env.APP_NAME, runtime_env.WORKSPACE_EXTENSION_DIR)


def _format_agent_prompt_section(agents: dict[str, extension_store.AnvilCodeDefinition]) -> str:
    return format_agent_prompt_section(
        agents,
        runtime_env.APP_NAME,
        runtime_env.WORKSPACE_EXTENSION_DIR,
        extension_store._agent_model,
        agent_tool_names,
    )


def format_config_instruction_section() -> str:
    return format_config_instruction_prompt_section(
        format_config_instruction_lines(config_store.load_config().get("instructions"), prefix=" - ")
    )


def _git_output(cwd: str, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=cwd, capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    # Leading spaces matter in "git status --short" (" M file").
    return result.stdout.strip("\n") if result.returncode == 0 else ""


def refuses_temperature(error: Exception) -> bool:
    """True when a model server turned a request down because of its temperature value."""
    text = str(error).lower()
    return "temperature" in text and any(word in text for word in ("unsupported", "not support", "invalid", "only the default"))


def make_qa_judge(model_name: str = ""):
    """A judge for qa-eval: one prompt in, the model's reply text out."""
    judge_model = model_name or runtime_env.ACTIVE_MODEL
    options = config_store.configured_request_options()
    options["temperature"] = 0
    messages_head = [{"role": "system", "content": "당신은 질의응답 서비스의 답변을 채점하는 꼼꼼한 평가자입니다. "
                                                   "주어진 자료만 근거로 판정하고, 요청한 JSON 형식으로만 답합니다."}]

    def judge(prompt: str) -> str:
        while True:
            sent = dict(options)  # several judgings run at once: what this request carried decides whether to ask again
            try:
                response = provider_calls.chat_completion_create(
                    quiet=True, model=judge_model, messages=[*messages_head, {"role": "user", "content": prompt}],
                    **sent)
            except Exception as error:
                # Some models take only their own temperature. Judging goes on without the fixed one, and says so.
                if "temperature" not in sent or not refuses_temperature(error):
                    raise
                options.pop("temperature", None)
                judge.free_temperature = True
                continue
            return str(response.choices[0].message.content or "")

    judge.model = judge_model  # recorded with each evaluation, so a change of judge is visible later
    judge.free_temperature = False
    return judge


def qa_judge_connection(model_name: str = "") -> dict:
    """Where the judging model lives, for a scorer that runs outside this program (ragas)."""
    judge_model = model_name or runtime_env.ACTIVE_MODEL
    profile = runtime_env.model_profile(judge_model) or {}
    return {
        "model": judge_model,
        "base_url": profile.get("base_url") or runtime_env.BASE_URL or "",
        "api_key": profile.get("api_key") or runtime_env.effective_api_key(runtime_env.API_KEY) or "",
        "options": config_store.configured_request_options(),
    }


make_qa_judge.connection = qa_judge_connection


def _format_git_prompt_section(cwd: str) -> str:
    """The repository's state when the session started, so existing work is recognized."""
    branch = _git_output(cwd, "rev-parse", "--abbrev-ref", "HEAD")
    if not branch:
        return ""
    status_lines = _git_output(cwd, "status", "--short").splitlines()
    commits = _git_output(cwd, "log", "--oneline", "-5")
    shown = status_lines[:30]
    status = "\n".join(shown) if shown else "(clean)"
    if len(status_lines) > len(shown):
        status += f"\n... and {len(status_lines) - len(shown)} more"
    return (
        "\n# Git state at session start\n"
        "This is a snapshot from when the session began; it does not update. "
        "Files listed as changed here were already modified before you started: they may be the user's work in progress.\n"
        f"Current branch: {branch}\n"
        f"Status:\n{status}\n"
        f"Recent commits:\n{commits or '(no commits yet)'}\n"
    )


MEMORY_FILE_NAME = "MEMORY.md"
MEMORY_PROMPT_MAX_CHARS = 8_000


def project_memory_path(cwd: str | None = None) -> Path:
    """Notes that persist across sessions, one file per project folder."""
    project = str(Path(cwd or os.getcwd()).resolve())
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", project).strip("-")[-120:] or "root"
    return runtime_env.SESSION_DIR.parent / "memory" / slug / MEMORY_FILE_NAME


def read_project_memory(cwd: str | None = None) -> str:
    try:
        return project_memory_path(cwd).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _format_memory_prompt_section() -> str:
    path = project_memory_path()
    notes = read_project_memory()
    if len(notes) > MEMORY_PROMPT_MAX_CHARS:
        notes = notes[:MEMORY_PROMPT_MAX_CHARS] + "\n... (truncated; Read the file for the rest)"
    return f"""
# Memory
You have a notes file for this project that persists across sessions: {path}
 - Save what would change how you work in a later session: an approach the user corrected, a preference they stated, a project constraint or convention that the code does not show, where something external lives.
 - Do not save what the code or git history already records, the state of the current task, or anything that only matters to this conversation.
 - To save, add a short dated line to that file with Write (new file) or Read then Edit (existing file). Keep it brief and remove notes that turn out to be wrong.
 - These notes describe what was true when written. If a note names a file or command, check that it still exists before relying on it.

Current notes:
{notes or "(none yet)"}
"""


def build_system_prompt(additional_dirs: list[str] = None, model: str = runtime_env.MODEL) -> str:
    if additional_dirs is None:
        additional_dirs = []
    cwd = os.getcwd()
    is_git = os.path.exists(os.path.join(cwd, ".git"))
    git_block = _format_git_prompt_section(cwd) if is_git else ""
    shell = current_shell().label if os.name == "nt" else os.environ.get("SHELL", "bash").split("/")[-1]
    os_info = f"{platform.system()} {platform.release()}"
    tool_names = ", ".join(t["name"] for t in tool_table._TOOLS)
    commands = extension_store.load_core_commands()
    agents = extension_store.load_anvil_codes()

    # ANVIL_CODE.md / ASSISTANT.md / AGENTS.md 수집
    md_sections = []
    for d in [cwd] + additional_dirs:
        md_sections.extend(_read_project_instruction_sections(d))
    command_block = _format_command_prompt_section(commands)
    agent_block = _format_agent_prompt_section(agents)
    instruction_block = format_config_instruction_section()
    memory_block = _format_memory_prompt_section()

    return format_root_system_prompt(
        app_name=runtime_env.APP_NAME,
        cwd=cwd,
        additional_dirs=additional_dirs,
        is_git=is_git,
        os_info=os_info,
        shell=shell,
        model=model,
        tool_names=tool_names,
        extension_dir=runtime_env.WORKSPACE_EXTENSION_DIR,
        today=date.today().isoformat(),
        project_instruction_sections=md_sections,
        command_block=command_block,
        agent_block=agent_block,
        instruction_block=instruction_block,
        memory_block=memory_block,
        git_block=git_block,
        qa_eval_block=format_qa_eval_prompt_section(runtime_env.qa_eval_command()),
    )
