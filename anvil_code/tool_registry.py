"""Tool registry helpers: definitions, schemas for the model, tools switched off in settings."""
from __future__ import annotations

import copy
from typing import Any, Callable


def define_tool(
    name: str,
    concurrent_safe: bool,
    description: str,
    fn: Callable[[dict], str],
    parameters: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "concurrent_safe": concurrent_safe,
        "description": description,
        "fn": fn,
        "parameters": parameters,
    }


def build_openai_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        },
    }


def tool_schema_name(tool_schema: dict) -> str:
    function = tool_schema.get("function")
    return str(function.get("name") or "") if isinstance(function, dict) else ""


def configured_disabled_tool_names(config: dict | None) -> set[str]:
    if not isinstance(config, dict):
        return set()
    policies = config.get("tools", {})
    if not isinstance(policies, dict):
        return set()
    disabled = set()
    for name, policy in policies.items():
        name_str = str(name).strip()
        if not name_str:
            continue
        if policy is False:
            disabled.add(name_str)
        elif isinstance(policy, dict):
            if policy.get("disabled") is True or policy.get("enabled") is False:
                disabled.add(name_str)
    return disabled


def apply_tool_definition_overrides(
    tools: list[dict[str, Any]],
    config: dict | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(config, dict):
        return list(tools), []
    policies = config.get("tools", {})
    if not isinstance(policies, dict):
        return list(tools), []

    tool_names = {str(tool.get("name") or "") for tool in tools}
    overridden: list[dict[str, Any]] = []
    warnings: list[str] = []
    for tool in tools:
        name = str(tool.get("name") or "")
        updated = copy.deepcopy(tool)
        policy = policies.get(name)
        if not isinstance(policy, dict):
            overridden.append(updated)
            continue

        if "description" in policy:
            description = policy.get("description")
            if isinstance(description, str) and description.strip():
                updated["description"] = description
            else:
                warnings.append(f"tools.{name}.description must be a non-empty string; ignored")

        for key in ("concurrentSafe", "concurrent_safe"):
            if key not in policy:
                continue
            value = policy.get(key)
            if isinstance(value, bool):
                updated["concurrent_safe"] = value
            else:
                warnings.append(f"tools.{name}.{key} must be boolean; ignored")
            break

        if "parameters" in policy:
            parameters = policy.get("parameters")
            if isinstance(parameters, dict):
                try:
                    validate_tool_parameters_schema(name, parameters)
                except ValueError as exc:
                    warnings.append(f"tools.{name}.parameters invalid: {exc}; ignored")
                else:
                    updated["parameters"] = copy.deepcopy(parameters)
            else:
                warnings.append(f"tools.{name}.parameters must be an object schema; ignored")

        overridden.append(updated)

    for name, policy in policies.items():
        name_str = str(name).strip()
        if name_str and name_str not in tool_names and isinstance(policy, dict):
            override_keys = {"description", "concurrentSafe", "concurrent_safe", "parameters"}
            if any(key in policy for key in override_keys):
                warnings.append(f"tools.{name_str}: override target is not registered; ignored")
    return overridden, warnings


def filter_openai_tools_for_model(
    model: str,
    schemas: list[dict],
    global_disabled: set[str],
) -> tuple[list[dict], list[str]]:
    filtered = list(schemas)
    warnings = []
    if global_disabled:
        available = {tool_schema_name(tool) for tool in filtered}
        filtered = [tool for tool in filtered if tool_schema_name(tool) not in global_disabled]
        applied = sorted(global_disabled & available)
        missing = sorted(global_disabled - available)
        if applied:
            warnings.append(f"tools: disabled by config: {', '.join(applied)}")
        if missing:
            warnings.append(f"tools: disabled names not registered: {', '.join(missing)}")
    return filtered, warnings


def openai_tool_schemas_for_agent(
    declared_tools: list[str],
    tool_map: dict[str, dict],
    disallowed: set[str] | None = None,
) -> tuple[list[dict], list[str]]:
    disallowed = set(disallowed or {"Task"})
    allowed: list[dict] = []
    warnings: list[str] = []
    for name in declared_tools:
        if name in disallowed:
            warnings.append(f"tools: {name} is not allowed in child Task sessions; skipped")
            continue
        tool = tool_map.get(name)
        if not tool:
            warnings.append(f"tools: unknown tool {name!r}; skipped")
            continue
        allowed.append(build_openai_tool_schema(tool))
    return allowed, warnings


def format_tools(
    tools: list[dict],
    disabled_names: set[str] | None = None,
    load_warnings: list[str] | None = None,
) -> str:
    disabled_names = set(disabled_names or set())
    load_warnings = list(load_warnings or [])
    lines = [f"등록된 도구: {len(tools)}개"]
    if load_warnings:
        lines.append("tool load warnings:")
        lines.extend(f"  - {warning}" for warning in load_warnings)
    for tool in tools:
        params = tool.get("parameters") or {}
        required = params.get("required") if isinstance(params, dict) else None
        required_text = ", ".join(required) if isinstance(required, list) and required else "-"
        description = str(tool.get("description") or "").strip().splitlines()[0]
        safe = "parallel" if tool.get("concurrent_safe") else "serial"
        name = str(tool.get("name") or "")
        disabled_text = " disabled" if name in disabled_names else ""
        lines.append(f"  {name} [{safe}{disabled_text}] required: {required_text}")
        if description:
            lines.append(f"    {description}")
    return "\n".join(lines)


def validate_tool_parameters_schema(name: str, parameters: Any) -> None:
    if not isinstance(parameters, dict):
        raise ValueError(f"tool '{name}' has invalid parameters schema")
    if parameters.get("type") != "object":
        raise ValueError(f"tool '{name}' parameters.type must be object")
    properties = parameters.get("properties", {})
    if not isinstance(properties, dict):
        raise ValueError(f"tool '{name}' parameters.properties must be an object")
    required = parameters.get("required", [])
    if required is None:
        required = []
    if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
        raise ValueError(f"tool '{name}' parameters.required must be a string list")
    missing = [item for item in required if item not in properties]
    if missing:
        raise ValueError(f"tool '{name}' requires unknown parameters: {', '.join(missing)}")


def validate_tool_registry(tools: list[dict[str, Any]]) -> None:
    seen = set()
    for tool in tools:
        name = tool.get("name")
        if not name or not isinstance(name, str):
            raise ValueError("tool registry contains an unnamed tool")
        if name in seen:
            raise ValueError(f"duplicate tool registered: {name}")
        seen.add(name)
        if not isinstance(tool.get("description"), str) or not tool.get("description", "").strip():
            raise ValueError(f"tool '{name}' has no description")
        if not callable(tool.get("fn")):
            raise ValueError(f"tool '{name}' has no callable fn")
        if not isinstance(tool.get("concurrent_safe"), bool):
            raise ValueError(f"tool '{name}' concurrent_safe must be boolean")
        validate_tool_parameters_schema(name, tool.get("parameters"))
