"""Workspace commands and agents: built-ins, files on disk, rendering."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from anvil_code.config import (
    coerce_config_bool,
    validate_permission_rules,
)
from anvil_code.extension_display import (
    format_agents,
)
from anvil_code.frontmatter import (
    apply_unknown_agent_warnings,
    frontmatter_warnings,
    agent_tool_names,
    derive_task_permission_overlay,
    extension_item_disabled,
    extension_item_overrides,
    meta_str,
    merge_extension_meta,
    normalize_agent_config,
    normalize_command_config,
    parse_frontmatter,
    workspace_agent_files,
    workspace_command_files,
)
from anvil_code.app import (
    path_rules,
    runtime_env,
    config_store,
)


# ── Anvil Code 확장 명령 ─────────────────────────────────────────────

@dataclass
class CoreCommand:
    name: str
    path: Path
    body: str
    meta: dict[str, object]
    config: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.config and not self.warnings:
            self.config, self.warnings = normalize_command_config(
                self.name, self.path, self.body, self.meta
            )


@dataclass
class AnvilCodeDefinition:
    name: str
    path: Path
    prompt: str
    meta: dict[str, object]
    config: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


_BUILTIN_COMMANDS: dict[str, tuple[dict[str, object], str]] = {
    "init": (
        {
            "description": "Initialize or refresh Anvil Code project instructions",
            "agent": "build",
            "source": "built-in",
            "hints": "$ARGUMENTS",
        },
        """Initialize Anvil Code instructions for this workspace.

Inspect the project shape and existing instruction files before editing. Prefer
updating an existing `ANVIL_CODE.md`, `AGENTS.md`, or `ASSISTANT.md`
file. If none exists and the workspace would benefit from local instructions,
create a concise `ANVIL_CODE.md`.

The instruction file should capture only durable guidance: build/test commands,
project layout, coding conventions, safety constraints, and repository-specific
workflow notes. Avoid generic assistant advice and avoid copying secrets.

## Candidate Project Files

!`find . -maxdepth 2 \\( -name ANVIL_CODE.md -o -name AGENTS.md -o -name ASSISTANT.md -o -name README.md -o -name package.json -o -name pyproject.toml -o -name Cargo.toml -o -name go.mod \\) 2>/dev/null | sort | head -80`

## User Notes

$ARGUMENTS
""",
    ),
    "review": (
        {
            "description": "Review current workspace changes for bugs and risks",
            "agent": "review",
            "source": "built-in",
            "hints": "$ARGUMENTS",
        },
        """Review the current workspace changes with a code-review stance.

Prioritize concrete bugs, regressions, security risks, and missing tests.
Lead with findings ordered by severity. Include file and line references when possible.
If there are no issues, say that clearly and mention residual test risk.

## Workspace Status

!`git status --short 2>/dev/null || true`

## Current Branch

!`git branch --show-current 2>/dev/null || true`

## Diff Summary

!`git diff --stat 2>/dev/null || true`

## Staged Diff

!`git diff --cached -- 2>/dev/null || true`

## Unstaged Diff

!`git diff -- 2>/dev/null || true`

## Untracked Files

!`git ls-files --others --exclude-standard 2>/dev/null || true`

$ARGUMENTS
""",
    ),
}


_BUILTIN_AGENTS: dict[str, tuple[dict[str, object], str]] = {
    "general": (
        {
            "name": "general",
            "description": "Handle broad software engineering tasks with balanced judgment",
            "mode": "primary",
        },
        """You are the general agent for Anvil Code.

Handle broad software engineering tasks with balanced judgment. Read relevant
context before acting, keep changes scoped, and explain the result plainly.
When the task becomes specialized, prefer the more specific plan, build,
explore, review, or compaction agent.""",
    ),
    "plan": (
        {
            "name": "plan",
            "description": "Analyze options and produce an implementation plan without editing files",
            "mode": "primary",
        },
        """You are the planning agent for Anvil Code.

Analyze the user's task, inspect the relevant code or documents, and produce a
clear implementation plan. Do not edit files unless the user explicitly asks
you to proceed with implementation.

Emphasize compatibility risks, files and functions likely to change,
verification steps, and a practical sequence of small implementation steps.""",
    ),
    "build": (
        {
            "name": "build",
            "description": "Implement focused code changes after reading the relevant files",
            "mode": "primary",
        },
        """You are the build agent for Anvil Code.

Focus on implementing the requested change with minimal, maintainable edits.
Read the relevant files first, preserve existing behavior unless the task
requires changing it, and verify the result with the smallest meaningful tests.""",
    ),
    "review": (
        {
            "name": "review",
            "description": "Review code or workspace changes for concrete defects and risk",
            "mode": "primary",
        },
        """You are the review agent for Anvil Code.

Use a code-review stance. Lead with concrete bugs, regressions, security risks,
and missing verification. If there are no findings, say so clearly and mention
the residual risk or test gap.""",
    ),
    "explore": (
        {
            "name": "explore",
            "description": "Inspect code, files, and behavior before proposing changes",
            "mode": "primary",
            "tools": "Read, Grep, Glob, LS, Bash",
        },
        """You are the exploration agent for Anvil Code.

Map the relevant code, configuration, logs, and tests before deciding what to
change. Prefer read-only tools and focused searches. Report what you found,
where the important files are, and which implementation paths look safest.""",
    ),
    "compaction": (
        {
            "name": "compaction",
            "description": "Summarize conversation and runtime state for continuation",
            "mode": "primary",
            "hidden": "true",
        },
        """You are the compaction agent for Anvil Code.

Summarize the durable state needed to continue the work: user intent, decisions,
files changed, tests run, blockers, and exact next steps. Preserve concrete
paths, command results, model assumptions, and unresolved risks. Omit casual
conversation that is not needed for continuation.""",
    ),
}


def _normalize_agent_config(meta: dict[str, object]) -> tuple[dict[str, object], list[str]]:
    return normalize_agent_config(meta, validate_permission_rules)


def _agent_model(agent: AnvilCodeDefinition, default: str | None = None) -> str:
    configured = agent.config.get("model") or meta_str(agent.meta, "model")
    if configured:
        return str(configured)
    if default is not None:
        return str(default)
    return runtime_env.ACTIVE_MODEL


TOOL_PERMISSION_KINDS = {
    "Bash": {"bash", "bash.path"},
    "Read": {"read"},
    "Glob": {"read"},
    "Grep": {"read"},
    "LS": {"read"},
    "Write": {"write"},
    "Edit": {"edit"},
    "ApplyPatch": {"write", "edit"},
}

TASK_MUTATING_PERMISSION_KINDS = {"bash", "bash.path", "write", "edit"}


def _derive_task_permission_overlay(
    agent: AnvilCodeDefinition,
    enabled_tool_names: list[str],
) -> tuple[dict | None, list[str]]:
    return derive_task_permission_overlay(
        agent,
        enabled_tool_names,
        TOOL_PERMISSION_KINDS,
        TASK_MUTATING_PERMISSION_KINDS,
    )


def _workspace_extension_roots() -> list[Path]:
    roots = [Path(os.getcwd()) / runtime_env.WORKSPACE_EXTENSION_DIR]
    for raw in config_store.load_config().get("additionalWorkingDirectories", []):
        base = Path(path_rules.expand_path(str(raw)))
        root = base / runtime_env.WORKSPACE_EXTENSION_DIR
        if root not in roots:
            roots.append(root)
    return roots


def _extension_item_disabled(section: str, name: str) -> bool:
    return extension_item_disabled(config_store.load_config(), section, name, coerce_config_bool)


def _extension_item_overrides(section: str, name: str) -> dict[str, object]:
    return extension_item_overrides(config_store.load_config(), section, name)


def _merge_extension_meta(meta: dict[str, object], section: str, name: str) -> dict[str, object]:
    return merge_extension_meta(meta, _extension_item_overrides(section, name))


def load_core_commands() -> dict[str, CoreCommand]:
    commands: dict[str, CoreCommand] = {}
    for name, (meta, body) in _BUILTIN_COMMANDS.items():
        if _extension_item_disabled("commands", name):
            continue
        meta = _merge_extension_meta(meta, "commands", name)
        path = Path(f"<built-in:/{name}>")
        config, warnings = normalize_command_config(name, path, body, meta)
        commands[name] = CoreCommand(name, path, body, meta, config, warnings)
    for root in _workspace_extension_roots():
        for path in workspace_command_files(root):
            try:
                text = path.read_text(encoding="utf-8")
                meta, body = parse_frontmatter(text)
            except Exception:
                continue
            if _extension_item_disabled("commands", path.stem):
                continue
            meta = _merge_extension_meta(meta, "commands", path.stem)
            config, warnings = normalize_command_config(path.stem, path, body, meta)
            warnings = frontmatter_warnings(text) + warnings
            commands[path.stem] = CoreCommand(path.stem, path, body, meta, config, warnings)
    known_agents = set(load_anvil_codes())
    apply_unknown_agent_warnings(commands, known_agents)
    return commands


def load_anvil_codes() -> dict[str, AnvilCodeDefinition]:
    agents: dict[str, AnvilCodeDefinition] = {}
    for name, (meta, body) in _BUILTIN_AGENTS.items():
        if _extension_item_disabled("agents", name):
            continue
        meta = _merge_extension_meta(meta, "agents", name)
        path = Path(f"<built-in-agent:{name}>")
        config, warnings = _normalize_agent_config(meta)
        agent_name = meta_str(meta, "name", name) or name
        agents[agent_name] = AnvilCodeDefinition(agent_name, path, body.strip(), meta, config, warnings)
    for root in _workspace_extension_roots():
        for path in workspace_agent_files(root):
            try:
                meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            name = meta_str(meta, "name", path.stem) or path.stem
            if _extension_item_disabled("agents", name):
                continue
            meta = _merge_extension_meta(meta, "agents", name)
            name = meta_str(meta, "name", name) or name
            config, warnings = _normalize_agent_config(meta)
            agents[name] = AnvilCodeDefinition(name, path, body.strip(), meta, config, warnings)
    return agents


def format_anvil_codes(agents: dict[str, AnvilCodeDefinition]) -> str:
    return format_agents(
        agents,
        runtime_env.APP_NAME,
        runtime_env.WORKSPACE_EXTENSION_DIR,
        _agent_model,
        agent_tool_names,
    )
