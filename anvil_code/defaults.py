"""Default runtime configuration and schema rules for Anvil Code."""
from __future__ import annotations

from collections.abc import Mapping


CONFIG_ALLOWED_KEYS = {
    "$schema",
    "additionalWorkingDirectories",
    "agent",
    "agents",
    "availableModels",
    "bash",
    "commands",
    "compaction",
    "diagnostics",
    "events",
    "imageInput",
    "instructions",
    "model",
    "permission",
    "permissions",
    "prompt",
    "provider",
    "retention",
    "ocr",
    "snapshots",
    "task",
    "toolOutput",
    "toolExecution",
    "tools",
}

CONFIG_ALLOWED_NESTED_KEYS = {
    "agents": None,
    "bash": {"defaultTimeout", "foregroundBudgetSeconds"},
    "commands": None,
    "compaction": {
        "tailTurns",
        "tailMaxTokens",
        "autoContinue",
        "maxAutoContinues",
        "toolResultMaxChars",
        "summaryMaxTokens",
    },
    "diagnostics": {"afterEdit"},
    "events": {"enabled"},
    "imageInput": {"maxBytes"},
    "instructions": None,
    "ocr": {"enabled", "model", "baseUrl", "base_url", "apiKeyEnv", "apiKey", "timeoutSeconds", "maxConcurrency", "prompt"},
    "permission": None,
    "retention": {"days"},
    "provider": {
        "compactOnOverflow",
        "initialDelaySeconds",
        "maxAttempts",
        "streamMaxAttempts",
        "maxDelaySeconds",
        "defaultContextWindow",
        "contextWindows",
        "connectTimeoutSeconds",
        "firstTokenTimeoutSeconds",
        "streamIdleTimeoutSeconds",
        "requestTimeoutSeconds",
        "requestOptions",
        "reservedOutputTokens",
        "autoCompactBuffer",
        "overflowTextMaxChars",
    },
    "snapshots": {"enabled"},
    "task": {"maxTokens"},
    "toolExecution": {"timeoutSeconds", "stallSeconds"},
    "toolOutput": {"maxChars", "readMaxChars"},
    "tools": None,
}

CONFIG_INT_RULES: list[tuple[list[str], int]] = [
    (["compaction", "tailTurns"], 0),
    (["compaction", "tailMaxTokens"], 0),
    (["compaction", "maxAutoContinues"], 0),
    (["compaction", "toolResultMaxChars"], 0),
    (["compaction", "summaryMaxTokens"], 0),
    (["toolOutput", "maxChars"], 1),
    (["toolOutput", "readMaxChars"], 1),
    (["toolExecution", "timeoutSeconds"], 1),
    (["toolExecution", "stallSeconds"], 1),
    (["imageInput", "maxBytes"], 1),
    (["ocr", "timeoutSeconds"], 1),
    (["ocr", "maxConcurrency"], 1),
    (["bash", "defaultTimeout"], 1),
    (["task", "maxTokens"], 1),
    (["retention", "days"], 0),
    (["provider", "maxAttempts"], 1),
    (["provider", "streamMaxAttempts"], 1),
    (["provider", "initialDelaySeconds"], 0),
    (["provider", "maxDelaySeconds"], 0),
    (["provider", "defaultContextWindow"], 1),
    (["provider", "connectTimeoutSeconds"], 1),
    (["provider", "firstTokenTimeoutSeconds"], 1),
    (["provider", "streamIdleTimeoutSeconds"], 1),
    (["provider", "requestTimeoutSeconds"], 1),
    (["provider", "reservedOutputTokens"], 0),
    (["provider", "autoCompactBuffer"], 0),
    (["provider", "overflowTextMaxChars"], 0),
]

CONFIG_BOOL_RULES: list[list[str]] = [
    ["events", "enabled"],
    ["snapshots", "enabled"],
    ["compaction", "autoContinue"],
    ["ocr", "enabled"],
    ["provider", "compactOnOverflow"],
]

CONFIG_ENUM_RULES: list[tuple[list[str], tuple[str, ...]]] = [
    (["diagnostics", "afterEdit"], ("auto", "off")),
]


def default_config(
    *,
    model: str,
    max_tool_output_chars: int,
    default_bash_timeout: int,
    environ: Mapping[str, str],
) -> dict:
    return {
        "model": model,
        "additionalWorkingDirectories": [],
        "compaction": {
            "tailTurns": 2,
            "tailMaxTokens": 40_000,
            "autoContinue": True,
            "maxAutoContinues": 1,
            "toolResultMaxChars": 4_000,
            # 0 = as much as the summary model's window allows.
            "summaryMaxTokens": 0,
        },
        "toolOutput": {
            "maxChars": max_tool_output_chars,
            # Most that one Read returns; the rest is reached with offset.
            "readMaxChars": 60_000,
        },
        "toolExecution": {
            "timeoutSeconds": 120,
            "stallSeconds": 30,
        },
        "bash": {
            "defaultTimeout": default_bash_timeout,
            # How long a test run or build is waited on before it continues in the background.
            "foregroundBudgetSeconds": 20,
        },
        "commands": {},
        "agents": {},
        "instructions": [],
        "events": {
            "enabled": True,
        },
        "snapshots": {
            "enabled": True,
        },
        "diagnostics": {
            "afterEdit": "auto",
        },
        "imageInput": {
            "maxBytes": 20 * 1024 * 1024,
        },
        "ocr": {
            "enabled": True,
            "model": environ.get("OCR_MODEL") or environ.get("GLM_OCR_MODEL", "glm-ocr"),
            "baseUrl": environ.get("OCR_BASE_URL") or environ.get("GLM_OCR_BASE_URL", ""),
            "apiKeyEnv": "OCR_API_KEY",
            "timeoutSeconds": 60,
            "maxConcurrency": 3,
        },
        "tools": {},
        "permissions": {
            "bash": {"*": "allow"},
            "bash.path": {"*": "allow"},
            "read": {".env": "ask", ".env.*": "ask", "*": "allow"},
            "write": {"*": "allow"},
            "edit": {"*": "allow"},
            "externalPaths": "allow",
        },
        "retention": {
            # 0 keeps everything. A number removes, at start, saved sessions with their event logs and
            # snapshots, and background output, once they are older than that many days.
            "days": 0,
        },
        "task": {
            # Room for a sub-agent's report; 2,000 cut findings short.
            "maxTokens": 8_000,
        },
        "provider": {
            "maxAttempts": 3,
            "streamMaxAttempts": 3,
            "initialDelaySeconds": 1,
            "maxDelaySeconds": 8,
            "compactOnOverflow": True,
            # A request that stays silent is abandoned and retried instead of
            # waiting indefinitely: no first data within firstTokenTimeoutSeconds,
            # or a gap longer than streamIdleTimeoutSeconds once data is flowing.
            "connectTimeoutSeconds": 15,
            "firstTokenTimeoutSeconds": 180,
            "streamIdleTimeoutSeconds": 90,
            # Upper bound for requests that do not stream (summaries).
            "requestTimeoutSeconds": 600,
            # In-house models serve a 240k-token window.
            "defaultContextWindow": 240_000,
            "contextWindows": {},
            "reservedOutputTokens": 16_000,
            "autoCompactBuffer": 24_000,
            # Sent with every main-conversation request, for example
            # {"temperature": 0.2, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}
            "requestOptions": {},
            "overflowTextMaxChars": 12_000,
        },
    }
