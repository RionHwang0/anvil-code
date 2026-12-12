# Anvil Code Runtime Architecture

`assistant.py` is only the entry script: it calls `anvil_code.app.cli_main.main`.
The program itself is in two layers under `anvil_code/`.

## Application modules (`anvil_code/app/`)

These hold the running state (paths, clients, the tool table, sessions) and the
behaviour built on it. They load in this order and a module imports only the
ones above it; there are no references upward. The one place that needs the
reverse direction is the Task tool (it runs the loop, and the loop needs the
tool table): `subagent.py` puts its runner into `tool_table.TASK_TOOL_RUNNER`.

| Module | Responsibility |
| --- | --- |
| `runtime_env.py` | Env files, models and their servers, API clients, runtime paths |
| `config_store.py` | Loading, merging and validating the settings files; reading single settings |
| `session_store.py` | Saved sessions, session index, background task records, event log |
| `path_rules.py` | Path expansion, workspace-scope checks, project instruction files for a path |
| `extension_store.py` | Workspace commands and agents |
| `snapshot_store.py` | File snapshots before edits, diffs, restoring earlier file states |
| `provider_calls.py` | Model requests: retries, stall detection, error classification |
| `compaction_run.py` | Context window sizing, token estimates, compaction |
| `permission_gate.py` | Permission rules, stored approvals, the approval check |
| `file_tools.py` | Read, Write, Edit, ApplyPatch, Glob, Grep, LS; the read-before-edit rule |
| `shell_tool.py` | Bash: running commands, live output, stopping, moving long runs to the background |
| `tool_impls.py` | The remaining built-in tools: background output and stop, todo list, questions, plan approval |
| `tool_table.py` | Tool registry and the tools switched off in settings |
| `prompt_build.py` | System prompt assembly |
| `tool_runner.py` | Running tool calls: argument checks, parallel groups |
| `chat_loop.py` | The agent loop: `ChatTurn`, one method per step of a round |
| `subagent.py` | Child agents: the Task tool |
| `cli_info.py` | Non-interactive commands (`--status`, `--doctor`, ...) |
| `print_mode.py` | `anvil -p`: one unattended run, its event stream and result |
| `screen_session.py` | The interactive session behind the screen: slash commands, screen actions |
| `cli_main.py` | Argument handling, starting a session |

Tests replace state on the module that owns it, for example
`patch.object(app.session_store, "SESSION_DIR", ...)`.

## Helper modules (`anvil_code/*.py`, `anvil_code/tools/`)

Functions without running state of their own; the application modules call them.


| Area | Module | Responsibility |
| --- | --- | --- |
| Provider policy | `provider.py` | Retry settings, context windows, status formatting |
| Stream parsing | `provider_stream.py` | OpenAI-compatible chunks, usage, reasoning, partial state |
| Cancellation | `runtime_control.py` | Cancellation tokens and process-tree termination |
| Runtime settings | `runtime_settings.py`, `cli_args.py` | Paths, model precedence, side-effect-free CLI parsing |
| Diagnostics | `runtime_logging.py` | Bounded file logging for background and cleanup failures |
| Turn control | `turn_control.py` | Steering and interruption at safe turn boundaries |
| Tool support | `tool_execution.py`, `tools/` | Argument checks, result texts, command analysis, permission matching |
| Long tasks | `task_manager.py` | Background process lifecycle and recovery |
| Terminal UI | `tui.py` (launcher, settings), `tui_app.py` (the screen class: layout, status line, keys) with its parts `tui_transcript.py`, `tui_prompt.py`, `tui_permission.py`, `tui_pickers.py`, `tui_turns.py`, drawing helpers `tui_render.py`, `tui_widgets.py`, `tui_format.py`, `tui_theme.py`, `transcript.py` | The single Textual interface: pinned prompt, approval prompt, menus, bounded display state |
| Permission modes | `repl_modes.py` | Default, accept edits, plan (read-only) |
| Persistence | `session_index.py`, `session_log.py` | Atomic state and bounded log reads |
| Image context | `image_input.py`, `ocr_client.py` | Attachments and bounded parallel OCR |

## Runtime Invariants

1. Compact before a provider request when estimated context crosses the limit.
2. Every model tool call receives exactly one tool result, including failures.
3. Timeouts cancel cooperative work and terminate managed process groups.
4. A stream failure preserves visible partial output and never replays completed
   tool actions.
5. The tool loop has no fixed round limit; a limit set on purpose (`--max-turns`,
   agent definition, `agent.maxToolRounds`) produces a visible terminal result.
6. UI transcript state and mounted widgets remain bounded during long sessions.
7. User-controlled scrolling is not overridden by new output.
8. Session state writes are atomic; tail readers do not load whole JSONL files.
9. OCR concurrency is bounded and results retain attachment order.
10. Best-effort cleanup failures are recorded in the bounded runtime log instead
    of being silently discarded.

## Runtime Diagnostics

The active process writes a rotating log to
`~/.anvil-code/logs/anvil-code.log`. Each file is capped at 2 MiB and
two backups are retained. The log is intended for provider, cancellation,
background task, session persistence, and permission persistence failures; it
must never contain API keys or full prompt bodies.

## Verification

Tests are grouped by feature. The function-style files:

| File | Covers |
| --- | --- |
| `test_agent_loop.py` | Tool-call checking, repeated calls, limits, steering and interrupts |
| `test_provider_stream.py` | Stalls, retries, broken-off answers while reading the model reply |
| `test_compaction.py` | Token estimates and compaction |
| `test_file_tools.py` | Read, Write, Edit, Grep, documents, rewinding changes |
| `test_shell_tool.py` | Inspection commands, standing-rule prefixes, running and background commands |
| `test_permission_rules.py` | Asking, standing rules, denial wording |
| `test_interactive_tools.py` | Todo list, questions, plan approval |
| `test_subagents.py` | Child agents started by the Task tool |
| `test_print_mode.py` | Options, print mode, stream-json, resuming |
| `test_model_settings.py` | Model choices and switching with `/model` |
| `test_system_prompt.py` | What the system prompt carries |
| `test_screen_parts.py` | Terminal modes, event buffer, theme, transcript bounds, clipboard |

The older class-style files (`test_provider.py`, `test_filesystem.py`, `test_cli.py`,
`test_tool_runtime.py`, `test_sessions.py`, `test_permissions.py`, `test_config.py`,
`test_edit_diagnostics.py`, `test_bash_tools.py`, `test_extensions.py`, `test_core.py`) cover
the same features through the helper modules; they import what they use by name.
`conftest.py` provides the shared `runtime` and `workspace` fixtures and keeps tests
away from the real home folder; `helpers.py` holds `pushd`. `test_retention.py`
covers removing old sessions.

- `tests/test_tui_interaction.py` covers modes, approvals, history, and menus.
- `tests/test_tui_stress.py` runs 100 consecutive turns with bounded transcript
  and widget limits.
- `scripts/verify_anvil_code.py` checks packaging, product identity,
  command surfaces, and accidental secret/name leakage.
