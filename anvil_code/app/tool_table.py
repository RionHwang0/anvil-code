"""The tool registry: built-in definitions and the tools switched off in settings."""
from __future__ import annotations


from anvil_code.builtin_tools import INTERACTIVE_TOOL_NAMES, builtin_tool_definitions
from anvil_code.frontmatter import (
    agent_tool_names,
)
from anvil_code.tool_registry import (
    apply_tool_definition_overrides,
    build_openai_tool_schema,
    configured_disabled_tool_names,
    define_tool,
    filter_openai_tools_for_model,
    format_tools as package_format_tools,
    openai_tool_schemas_for_agent,
    tool_schema_name,
    validate_tool_registry,
)
from anvil_code.app import (
    shell_tool,
    file_tools,
    config_store,
    extension_store,
    tool_impls,
)


# ── 도구 정의 (concurrent_safe: True = 병렬 실행 가능) ───────────────────────


# The Task tool runs a whole agent loop, and that loop needs this table. The child
# agent module loads after the loop and puts its runner here.
TASK_TOOL_RUNNER: list = []


def run_task_tool(inp: dict) -> str:
    return TASK_TOOL_RUNNER[0](inp)


def build_builtin_tools() -> list[dict]:
    fn_map = {
        "tool_bash": shell_tool.tool_bash,
        "tool_read": file_tools.tool_read,
        "tool_write": file_tools.tool_write,
        "tool_edit": file_tools.tool_edit,
        "tool_apply_patch": file_tools.tool_apply_patch,
        "tool_glob": file_tools.tool_glob,
        "tool_grep": file_tools.tool_grep,
        "tool_ls": file_tools.tool_ls,
        "tool_task": run_task_tool,
        "tool_task_output": tool_impls.tool_task_output,
        "tool_task_stop": tool_impls.tool_task_stop,
        "tool_todo_write": tool_impls.tool_todo_write,
        "tool_ask_user_question": tool_impls.tool_ask_user_question,
        "tool_exit_plan_mode": tool_impls.tool_exit_plan_mode,
    }
    specs = builtin_tool_definitions()
    return [
        define_tool(
            name=str(spec["name"]),
            concurrent_safe=bool(spec["concurrent_safe"]),
            description=str(spec["description"]),
            fn=fn_map[str(spec["fn_name"])],
            parameters=spec["parameters"],
        )
        for spec in specs
    ]


TOOL_LOAD_WARNINGS: list[str] = []


def build_tools() -> tuple[list[dict], list[str]]:
    config = config_store.load_config()
    tools, warnings = apply_tool_definition_overrides(build_builtin_tools(), config)
    validate_tool_registry(tools)
    return tools, warnings


def reload_tool_registry() -> list[str]:
    global _TOOLS, TOOL_MAP, OPENAI_TOOLS, TOOL_LOAD_WARNINGS
    _TOOLS, TOOL_LOAD_WARNINGS = build_tools()
    TOOL_MAP = {t["name"]: t for t in _TOOLS}
    OPENAI_TOOLS = [build_openai_tool_schema(t) for t in _TOOLS]
    return list(TOOL_LOAD_WARNINGS)


_TOOLS, TOOL_LOAD_WARNINGS = build_tools()
validate_tool_registry(_TOOLS)

TOOL_MAP = {t["name"]: t for t in _TOOLS}

OPENAI_TOOLS = [build_openai_tool_schema(t) for t in _TOOLS]


def disabled_tools_from_config(config: dict | None = None) -> set[str]:
    return configured_disabled_tool_names(config_store.load_config() if config is None else config)


def openai_tools_for_model(
    model: str,
    tools: list[dict] | None = None,
) -> tuple[list[dict], list[str]]:
    schemas = list(OPENAI_TOOLS if tools is None else tools)
    global_disabled = disabled_tools_from_config()
    return filter_openai_tools_for_model(model, schemas, global_disabled)


def _openai_tools_for_agent(agent: extension_store.AnvilCodeDefinition) -> tuple[list[dict], list[str]]:
    allowed, warnings = openai_tool_schemas_for_agent(agent_tool_names(agent), TOOL_MAP)
    # Sub-agents do not talk to the user or own the main session's plan.
    allowed = [tool for tool in allowed if tool_schema_name(tool) not in INTERACTIVE_TOOL_NAMES]
    model_filtered, model_warnings = openai_tools_for_model(extension_store._agent_model(agent), allowed)
    return model_filtered, warnings + model_warnings


def format_tools(tools: list[dict] | None = None) -> str:
    tools = tools or _TOOLS
    disabled = disabled_tools_from_config()
    return package_format_tools(tools, disabled, TOOL_LOAD_WARNINGS)
