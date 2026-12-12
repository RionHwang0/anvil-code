# Anvil Code Workspace Extensions

Anvil Code loads workspace-specific behavior from this directory without
changing `assistant.py`.
Configuration is loaded from `config.jsonc` and `config.json` in this directory,
in that order.

Built-in editing tools include `Write`, `Edit`, and `ApplyPatch`. `ApplyPatch`
accepts unified diff text, checks it with `git apply --check`, snapshots target
files, and then applies it. Use `/tools` to list registered tools, their
execution mode, and required parameters.
`Bash` supports per-call `workdir` and `timeout`; process lifecycle events record
PID, duration, return code, and output sizes. When output is
truncated, the full output is written to a temp file and recorded in session
events. Paths in a Bash command that fall outside the workspace are checked with
`permissions.externalPaths`.
`Read` is for UTF-8 text and reports common binary/media signatures such as PNG,
JPEG, GIF, PDF, and archives instead of trying to decode them as text. When
project instruction files apply to the requested path, `Read` appends their
paths in an `<instruction_context>` block.
`Edit` preserves existing CRLF/LF line endings and UTF-8 BOM markers, and
LF-authored multiline replacements can still match CRLF files.
After `Write`, `Edit`, and `ApplyPatch`, lightweight diagnostics run for Python
and JSON/JSONC files by default. Set `diagnostics.afterEdit` to `off` in
`config.jsonc` to disable these non-blocking checks.

## Tool Selection

By default, every registered tool is available to `qwen-3.6-35b` and other models.
Use `tools` in `config.jsonc` to disable registered tools globally without
removing them from the registry:

```jsonc
{
  "tools": {
    "Bash": false,
    "Write": { "disabled": true }
  }
}
```

## Commands

Put reusable commands in `command/**/*.md` or `commands/**/*.md` and run them in the REPL with:

```text
/command-name optional arguments
```

`/init` is available as a built-in command to initialize or refresh
`ANVIL_CODE.md` project instructions. `/review` is available as a
built-in command for code-review style inspection of current workspace changes.
Workspace `command/init.md` or `command/review.md` files override the built-ins.

Command files support a small frontmatter block:

```md
---
description: Short help text
model: qwen-3.6-35b
agent: review
subtask: true
background: false
hints: "$ARGUMENTS", "$1"
source: workspace-command
---

Prompt body. Use $ARGUMENTS for the full argument string, or $1, $2, ... for
quoted positional arguments.
Use !`shell command` to include command output.
```

When `agent` is set, Anvil Code wraps the rendered command with that
agent's prompt before sending it to the model. Command `model` metadata takes
precedence over the agent model. `hints` are shown in `/commands` and the system
prompt; placeholders used in the body are auto-added. `subtask: true` marks the
command as scoped work. When both `agent` and `subtask: true` are set, the
command runs through a child Task session and stores the parent/child session
links for later inspection. Add `background: true` to start that child session
asynchronously.
`source` defaults to the command file path when omitted. `/commands` shows a
warning when a command references an unknown agent.

## Agents

Put reusable agent personas in `agent/**/*.md` or `agents/**/*.md`. Agents are
used by the `Task` tool and by commands whose frontmatter names an `agent`.

Built-in `general`, `plan`, `build`, `review`, `explore`, and `compaction`
agents are always available. `compaction` is hidden from `/agents` by default.
Workspace files with the same names override the built-ins.

Agent files use the same frontmatter format:

```md
---
name: build
description: Implement focused code changes
mode: primary
model: qwen-3.6-35b
color: blue
steps: 6
temperature: 0.2
top_p: 0.9
hidden: false
permissions: {"read": {"*": "allow"}, "edit": {"*": "ask"}}
tools: Read, Grep
---

Agent-specific instructions.
```

Supported agent metadata is intentionally small and stable: `mode`
(`primary`, `subagent`, or `all`), `model`, `color`, `steps`, `temperature`, `top_p`,
`hidden`, a JSON object `permissions` overlay, and a comma-separated `tools`
list for child `Task` sessions. Permission overlays are
merged ahead of the workspace policy for tool calls made during
agent-routed command turns. Hidden agents can still be called by exact name, but
they are omitted from `/agents` and the system prompt summary.

The `Task` tool can also run one of these agents in a child session. The child
session receives no tools unless the target agent declares a `tools`
list. Set `background: true` on a `Task` call to start the child session
and return its `/resume <child-session>` handle immediately. `Task` itself is never
passed into a child session, and permission overlays still apply to child tool
calls. Mutating child tools such as `Bash`, `Write`, `Edit`, and `ApplyPatch`
default to derived `deny` permissions unless the agent explicitly grants the
matching permission kind.

## Project Instructions

Anvil Code also reads these files when present:

- `ANVIL_CODE.md`
- `ASSISTANT.md`
- `AGENTS.md`

## Runtime State

- Sessions: `~/.anvil-code/sessions/*.json`
- Session index: `~/.anvil-code/sessions/session-index.json`
  with parent/child metadata, busy/idle state, and snapshot/revert counts
- Events: `~/.anvil-code/events/*.jsonl`
- Snapshots: `~/.anvil-code/snapshots/<session>/`

Nothing is removed unless `retention.days` is set (default `0`, keep
everything). With a number, sessions that have not been touched for that many
days are removed when a session starts, together with their event log and
snapshots; background command output of that age goes too.

## Environment

Anvil Code defaults to `qwen-3.6-35b`. Keep real API keys out of tracked
files: placeholder values such as `sk-your-api-key-here` and
`internal-key-or-any-string` are ignored by the `.env` loader, so live model
calls require an actual `OPENAI_API_KEY` supplied through your shell environment
or a private local `.env.local`. The default `.gitignore` excludes every `.env*` file except documented example templates.

Use `python assistant.py --version` or `bin/anvil --version`
to print the product identity, default model, and extension directory. Use
`/version` in the REPL prints the same product identity. Use `/doctor` to check
local readiness. Use `python assistant.py --self-check` to
verify local naming, model defaults, workspace extension directory, and secret
hygiene.
Use `/model` in the REPL to inspect the active model and endpoint. Use
`/model-smoke`, `python assistant.py --model-smoke`, or
`python assistant.py --model-smoke --api-key-prompt` after providing a real API
key to send a tiny request to the current model, defaulting to `qwen-3.6-35b`,
without invoking tools. Automation can use `--api-key-stdin`.
Use `/cwd` to show the current working directory and any configured additional
working directories.
Use `/sessions <filter>` to narrow saved session ids by substring, and `/resume`
to continue one.
Use `/exit` or `/quit` to leave the REPL.
The REPL shows the full command surface in `/help`.
Add `--model qwen-3.6-35b` to non-interactive checks to verify that model even
when local config points somewhere else.
Add `--base-url <url>` to test an OpenAI-compatible endpoint without editing
local env files.
Add `--timeout <seconds>` to bound model-smoke network waits.

Non-interactive checks return exit code `0` on success, `1` for readiness or
model-check failures, and `2` for invalid CLI options.
Add `--json` to non-interactive commands when automation needs structured
output; the JSON includes fields such as `command`, `ok`, `exit_code`, and
`model`. Invalid CLI usage also returns a JSON error payload when `--json` is
present.
Use `python scripts/verify_anvil_code.py` for the offline verification
bundle, or add `--live` to include the hidden-prompt acceptance check against
the real model. Run `python -m pytest -q` directly for the regression suite.

Use `/sessions [filter]` to inspect saved sessions with parent/child metadata,
background Task job status, and stale job markers. Useful filters include `busy`,
`idle`, `task-jobs`, `task:running`, `task:completed`, and `stale`. Use `/diffs`
to inspect the files changed in this session (`/diffs --full` adds recent diff
previews) and `/rewind` to restore earlier file states. Snapshot backups record
SHA-256 and size metadata.

Use `/permissions` to inspect the active `allow`/`ask`/`deny` policy. Permission
rules live in `config.jsonc` under the `permissions` key; `permission` is
accepted as a compatibility alias and merged into `permissions`.
`always` approvals are
persisted in `~/.anvil-code/permissions.json`; path-based approvals are
matched against normalized path variants. `/permissions` also shows the
workspace roots used to label path permission events as workspace or external.
Set `permissions.externalPaths` to `ask` or `deny` to tighten read/write/edit
and Bash path-argument access outside those roots while keeping the default
`allow` compatibility mode.
Bash permission patterns support shell-token prefixes such as
`"git status *": "allow"` or `"python3 -m unittest *": "ask"`.
Use `/permission-always` to list persisted approvals. Write/Edit/ApplyPatch
permission prompts and `permission.asked` events include a truncated diff preview
when a pending file change is available. Use `/provider [model]`
to inspect the active model, retry policy, context limits, and whether API/base
URL settings are present without printing secrets. Use
`provider.contextWindows` to override context windows by model-name substring
and `provider.defaultContextWindow` for unknown models, which also adjusts the
auto-compaction threshold. Use `provider.reservedOutputTokens` and
`provider.autoCompactBuffer` to tune the token reserve subtracted from the
context window before auto-compaction triggers.
`provider.overflowTextMaxChars` limits very large text message content during
context-overflow recovery before the compact-and-retry pass; set it to `0` to
disable text pruning.

Defaults assume the in-house 240k-token window: `provider.defaultContextWindow`
240000, `provider.reservedOutputTokens` 16000, `provider.autoCompactBuffer`
24000, so the conversation is compacted at about 200k tokens. The local token
estimate counts Korean text at one token per character and is scaled by the
prompt token counts the server reports. When compaction runs, the older part is
summarized (tool output is passed to the summarizer whole when it fits), the
most recent `compaction.tailMaxTokens` (40000) of work is kept verbatim, and the
user's current request is restated beside the summary.

`provider.requestOptions` is sent with every main-conversation request. Allowed
keys: `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`,
`presence_penalty`, `frequency_penalty`, `seed`, `stop`, `reasoning_effort`,
`extra_body`. Example:

```json
{"provider": {"requestOptions": {"temperature": 0.2,
  "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}}}
```

A model request that goes silent is abandoned and retried instead of waiting
indefinitely. `provider.firstTokenTimeoutSeconds` (180) is how long the first
data may take, `provider.streamIdleTimeoutSeconds` (90) the longest gap once
data is flowing, `provider.connectTimeoutSeconds` (15) the connection limit and
`provider.requestTimeoutSeconds` (600) the limit for requests that do not
stream. Each silent attempt is retried up to `provider.maxAttempts` /
`provider.streamMaxAttempts` (3) and shown on screen; Esc interrupts at once in
every phase. Raise `firstTokenTimeoutSeconds` if the server is slow to start
answering very large prompts.

`bash.foregroundBudgetSeconds` (20) is how long a test run or build is waited on
before it continues in the background.

By default, reading `.env` and `.env.*` files requires an interactive `ask`
approval before the general read allow rule is applied.

Config string values support environment placeholders such as `${VAR}` and
`${VAR:-default}` before schema-lite validation runs.
The `$schema` metadata key is preserved for editor compatibility and does not
produce an unknown-key warning.
Use `compaction.tailTurns` to choose how many recent user turns are preserved
after auto-compaction. `compaction.tailMaxTokens` applies a conservative token
budget to that preserved tail; set it to `0` to disable tail-budget trimming.
`compaction.toolResultMaxChars` limits older tool output included in the summary
prompt before full compaction; set it to `0` to disable that pruning.
`compaction.summaryMaxTokens` applies a conservative token budget to the older
conversation blocks that feed the summary prompt, keeping newer source blocks
first; set it to `0` to disable source-budget pruning.
When an already compacted conversation is compacted again, the prior summary is
carried into the next summary prompt instead of being treated as an ordinary
recent user turn.
Auto-compaction uses the `compaction` agent prompt and metadata for summary
generation. Override `.anvil-code/agent/compaction.md` to customize the
summary model or compaction instructions.
If the provider ends a response with `finish_reason=length`, `compaction.autoContinue`
adds a short continuation prompt and requests one follow-up by default. Tune the
limit with `compaction.maxAutoContinues`.
Use `instructions` for config-level guidance. String entries and object
`content` fields are inserted into the system prompt; object `path` entries are
shown as hints and are not automatically read. `instructions` entries are
appended across global and workspace config layers instead of replacing earlier
entries. Use `/instructions` to inspect the normalized configured instructions.

## Regression Tests

Run the complete Anvil Code regression suite with:

```text
python3 -m pytest -q
```
