"""The interactive session behind the Textual screen: slash commands and screen actions."""
from __future__ import annotations

import json
import os
import time
import math
from pathlib import Path

from anvil_code.compaction import (
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
)
from anvil_code.cli_ui import (
    format_cli_doctor,
    format_cli_cwd,
    format_cli_dependency_missing,
    format_cli_unknown_slash_command,
    format_cli_version,
    format_cli_help,
    format_cli_model_smoke,
    format_cli_model_current,
    format_cli_manual_compaction_completed,
    format_cli_manual_prune_completed,
    format_cli_shortcuts,
    format_cli_status,
)
from anvil_code.image_input import (
    ImageAttachment,
    format_attachment_list,
)
from anvil_code.provider import (
    provider_pruned_payload,
)
from anvil_code.runtime_logging import logger
from anvil_code.tui import AnvilCodeTuiConfig, run_anvil_code_tui
from anvil_code.tools.permissions import (
    merge_permission_overlay,
)
from anvil_code.app import (
    shell_tool,
    file_tools,
    config_store,
    runtime_env,
    session_store,
    snapshot_store,
    provider_calls,
    permission_gate,
    compaction_run,
    tool_impls,
    tool_table,
    prompt_build,
    tool_runner,
    chat_loop,
    cli_info,
)


class ScreenSession:
    """The interactive session behind the screen: its state, slash commands and screen actions.

    Its steps are methods and the values they share are attributes.
    """

    def __init__(
        self,
        runtime_model: str,
        additional_dirs: list[str],
        tool_warnings: list[str],
        system_prompt: str,
        messages: list,
        session_id: str,
        context_window: int,
        threshold: int,
    ) -> None:
        self.runtime_model = runtime_model
        self.additional_dirs = additional_dirs
        self.tool_warnings = tool_warnings
        self.system_prompt = system_prompt
        self.messages = messages
        self.session_id = session_id
        self.context_window = context_window
        self.threshold = threshold

    def run(self) -> int:
        self.pending_images: list[ImageAttachment] = []
        self.recent_activity: list[dict] | None = None
        self.file_listing: dict[str, object] = {"root": None, "at": 0.0, "files": []}
        try:
            return run_anvil_code_tui(AnvilCodeTuiConfig(
                app_name=runtime_env.TUI_APP_NAME,
                runtime_model=self.runtime_model,
                additional_dirs=self.additional_dirs,
                tool_warnings=self.tool_warnings,
                system_prompt=self.system_prompt,
                messages=self.messages,
                session_id=self.session_id,
                context_window=self.context_window,
                threshold=self.threshold,
                stall_seconds=config_store.configured_int(["toolExecution", "stallSeconds"], 30),
                chat=lambda chat_messages, prompt, model, active_session_id, event_sink=None, turn_control=None, interactive_turn_id=None: chat_loop._chat(
                    chat_messages,
                    prompt,
                    model,
                    active_session_id,
                    quiet=True,
                    event_sink=event_sink,
                    permission_overlay=merge_permission_overlay(
                        # Interactive sessions confirm file changes and any shell
                        # command that is not plain inspection.
                        {"write": {"*": "ask"}, "edit": {"*": "ask"}, "bash": {"*": "ask"}},
                        permission_gate.get_session_permission_overlay(active_session_id),
                    ),
                    turn_control=turn_control,
                    interactive_turn_id=interactive_turn_id,
                ),
                save_session=session_store.save_session,
                estimate_tokens=lambda current: compaction_run.calibrated_tokens(self.runtime_model, estimate_messages_tokens(current)),
                status_text=lambda: format_cli_status(
                    runtime_env.APP_NAME,
                    self.session_id,
                    self.runtime_model,
                    os.getcwd(),
                    len(self.messages),
                    estimate_messages_tokens(self.messages),
                    self.context_window,
                    self.threshold,
                    self.additional_dirs,
                    permission_gate.get_session_permission_overlay(self.session_id),
                ),
                doctor_text=lambda: format_cli_doctor(runtime_env.APP_NAME, cli_info.cli_doctor_checks(self.runtime_model)),
                command_text=self.textual_command_text,
                ui_action=self.textual_ui_action,
                side_question=self.answer_side_question,
                prepare_user_message=lambda user_text, progress=None, cancel=None: session_store.prepare_user_message_with_images(
                    user_text,
                    self.pending_images,
                    self.session_id,
                    progress_callback=progress,
                    should_cancel=cancel,
                ),
                format_error=runtime_env.format_repl_error,
                permission_requester_context=permission_gate.permission_requester_context,
                interrupt_tools=shell_tool.abort_session_bash_jobs,
                pending_task_notices=lambda: runtime_env.TASK_REGISTRY.pending_notifications(self.session_id),
                take_task_notices=self.take_task_notices,
            ))
        except RuntimeError:
            print(format_cli_dependency_missing("textual", "pip install -r requirements.txt"))
            return 1

    def textual_command_text(self, raw: str) -> dict[str, object]:
        command, _, arg = raw.partition(" ")
        arg = arg.strip()

        def payload_text(payload: dict) -> str:
            return str(
                payload.get("text")
                or payload.get("commands")
                or payload.get("status")
                or ""
            ).strip()

        try:
            if command == "/attach":
                if not arg:
                    return {"text": "usage: /attach <image-path>"}
                return {"text": session_store.attach_image_for_prompt(self.pending_images, arg, self.session_id)}
            if command == "/images":
                return {"text": format_attachment_list(self.pending_images)}
            if command == "/detach":
                return {"text": session_store.detach_image_for_prompt(self.pending_images, arg)}
            if command in ("/help",):
                return {"text": format_cli_help(runtime_env.WORKSPACE_EXTENSION_DIR, arg)}
            if command in ("/shortcuts", "/?"):
                return {"text": format_cli_shortcuts()}
            if command == "/version":
                return {"text": format_cli_version(runtime_env.APP_NAME, self.runtime_model, runtime_env.WORKSPACE_EXTENSION_DIR)}
            if command == "/doctor":
                return {"text": format_cli_doctor(runtime_env.APP_NAME, cli_info.cli_doctor_checks(self.runtime_model))}
            if command == "/context":
                return {"text": format_context_usage(self.messages, self.runtime_model, self.context_window, self.threshold)}
            if command == "/qa-eval":
                from anvil_code.qa_eval.cli import guide_text

                return {"text": guide_text(runtime_env.qa_eval_command())}
            if command == "/memory":
                notes = prompt_build.read_project_memory()
                return {"text": f"memory file: {prompt_build.project_memory_path()}\n\n{notes or '(no notes yet)'}"}
            if command == "/model":
                text = format_cli_model_current(runtime_env.APP_NAME, self.runtime_model, runtime_env.model_base_url(self.runtime_model))
                choices = config_store.configured_model_choices()
                if choices:
                    text += "\n  choices:"
                    for name in choices:
                        own = (runtime_env.model_profile(name) or {}).get("base_url")
                        text += f"\n    {name}" + (f"  ({own})" if own else "")
                    text += "\n  switch: /model <name>"
                return {"text": text}
            if command == "/status":
                return {"text": format_cli_status(
                    runtime_env.APP_NAME,
                    self.session_id,
                    self.runtime_model,
                    os.getcwd(),
                    len(self.messages),
                    estimate_messages_tokens(self.messages),
                    self.context_window,
                    self.threshold,
                    self.additional_dirs,
                    permission_gate.get_session_permission_overlay(self.session_id),
                )}
            if command == "/cwd":
                return {"text": format_cli_cwd(os.getcwd(), self.additional_dirs)}
            if command == "/dirs":
                return {"text": payload_text(cli_info.cli_dirs_payload(self.additional_dirs))}
            if command == "/commands":
                return {"text": payload_text(cli_info.cli_commands_payload(arg))}
            if command == "/tools":
                return {"text": payload_text(cli_info.cli_tools_payload())}
            if command == "/tasks":
                return {"text": tool_impls.format_managed_tasks()}
            if command == "/task":
                return {"text": tool_impls.format_managed_task(arg)}
            if command == "/kill":
                return {"text": tool_impls.kill_managed_task(arg)}
            if command == "/permissions":
                return {"text": payload_text(cli_info.cli_permissions_payload(self.session_id))}
            if command == "/permission-always":
                return {"text": permission_gate.format_permission_always()}
            if command == "/provider":
                return {"text": payload_text(cli_info.cli_provider_payload(arg or None))}
            if command == "/instructions":
                return {"text": payload_text(cli_info.cli_instructions_payload())}
            if command == "/agents":
                return {"text": payload_text(cli_info.cli_agents_payload())}
            if command == "/sessions":
                return {"text": payload_text(cli_info.cli_sessions_payload(arg))}
            if command == "/diffs":
                return {"text": snapshot_store.format_session_diffs(self.session_id, bool(arg and arg != "--summary"))}
            if command == "/model-smoke":
                try:
                    response = provider_calls.run_model_smoke(self.runtime_model, session_id=self.session_id)
                    return {"text": format_cli_model_smoke(runtime_env.APP_NAME, self.runtime_model, True, response)}
                except Exception as exc:
                    return {"text": format_cli_model_smoke(
                        runtime_env.APP_NAME,
                        self.runtime_model,
                        False,
                        runtime_env.format_repl_error(exc),
                    )}
            if command == "/compact-now":
                compacted = compaction_run.compact_conversation(self.messages, self.system_prompt, model=self.runtime_model, session_id=self.session_id)
                self.messages[:] = compacted
                session_store.save_session(self.session_id, self.messages)
                return {"text": format_cli_manual_compaction_completed(len(self.messages))}
            if command == "/prune-media-now":
                prune_payload = compaction_run.prune_media_blocks_for_overflow(self.messages)
                if prune_payload["pruned_blocks"]:
                    session_store.log_event(self.session_id, "provider.media_pruned", provider_pruned_payload("manual", prune_payload))
                if prune_payload["pruned_text_messages"]:
                    session_store.log_event(self.session_id, "provider.text_pruned", provider_pruned_payload("manual", prune_payload))
                session_store.save_session(self.session_id, self.messages)
                return {"text": format_cli_manual_prune_completed(prune_payload)}
            return {"text": format_cli_unknown_slash_command(command.lstrip("/"))}
        except Exception as exc:
            return {"text": runtime_env.format_repl_error(exc)}

    def take_task_notices(self) -> str:
        """Finished background work, as the message that starts a turn while nobody is typing."""
        notices = runtime_env.TASK_REGISTRY.drain_notifications(self.session_id)
        if not notices:
            return ""
        text = "\n\n".join(notices)
        if self.session_id:
            session_store.log_event(self.session_id, "task.notifications", {
                "count": len(notices),
                "preview": text[:1000],
                "idle": True,
            })
        return f"{chat_loop.TASK_NOTIFICATION_LEAD}\n\n{text}"

    def textual_ui_action(self, action: str, payload: dict) -> dict:
        if action == "execute_bash":
            return self.run_shell_shortcut(payload)
        if action == "snapshot":
            return self.screen_snapshot()
        if action == "files":
            return self.list_files(payload)
        if action == "sessions":
            return {"sessions": [{"id": item, "preview": str((session_store.load_session(item) or [{}])[-1].get("content", ""))[:160]}
                                 for item in session_store.list_sessions() if item != self.session_id]}
        if action == "resume":
            return self.resume_session(payload)
        if action == "set_model":
            return self.set_model(payload)
        if action == "models":
            # The list set in OPENAI_MODELS is the menu; the server is only asked when there is none.
            return self.list_models()
        if action == "rewind_files":
            return rewind_session_files(self.session_id, str(payload.get("since") or ""))
        if action == "diffs":
            return {"diffs": snapshot_store.session_diff_entries(self.session_id)}
        if action == "kill_task":
            ok, text = runtime_env.TASK_REGISTRY.kill(str(payload.get("id", "")), "Stopped from UI")
            return {"ok": ok, "text": text}
        if action == "tasks":
            return {"tasks": runtime_env.TASK_REGISTRY.list(), "text": tool_impls.format_managed_tasks()}
        if action == "command":
            return self.textual_command_text(str(payload.get("command", "/help")))
        raise ValueError("Unknown UI action")

    def answer_side_question(self, messages: list, model: str, cancelled) -> str:
        # One standalone request with no tools, no main session events and no retries.
        if cancelled.is_set():
            return ""
        client = runtime_env.openai_client(model).with_options(max_retries=0)
        with client.chat.completions.create(
            model=model, messages=messages, stream=True, timeout=45.0,
        ) as stream:
            parts = []
            for chunk in stream:
                if cancelled.is_set():
                    return ""
                if chunk.choices:
                    parts.append(chunk.choices[0].delta.content or "")
            return "".join(parts).strip()

    def run_shell_shortcut(self, payload):
        """A shell command typed with ! in the input box."""
        command = str(payload.get("command", "")).strip()
        if not command:
            raise ValueError("Shell command is empty")
        _, result = tool_runner.execute_tool(
            {"id": f"ui-bash-{time.time_ns()}", "name": "Bash",
             "args": json.dumps({"command": command})},
            session_id=self.session_id,
            turn_id=payload.get("turn_id"),
            event_sink=payload.get("event_sink"),
        )
        return {"text": result}

    def screen_snapshot(self):
        """What the screen shows around the conversation: tasks, todos, recent activity."""
        if self.recent_activity is None:
            self.recent_activity = []
            candidates = []
            for item in session_store.list_sessions():
                if item == self.session_id:
                    continue
                try:
                    candidates.append(((runtime_env.SESSION_DIR / f"{item}.json").stat().st_mtime, item))
                except OSError:
                    continue
            for modified, item in sorted(candidates, reverse=True)[:3]:
                first_prompt = next((message.get("content", "") for message in session_store.load_session(item) or []
                                     if message.get("role") == "user"), "")
                if isinstance(first_prompt, str) and first_prompt.strip():
                    self.recent_activity.append({"id": item, "first_prompt": first_prompt[:160],
                                            "modified_ms": int(modified * 1000)})
        return {"model": self.runtime_model, "session_id": self.session_id, "cwd": os.getcwd(),
                "context_window": self.context_window, "tokens": estimate_messages_tokens(self.messages),
                "message_count": len(self.messages), "additional_dirs": self.additional_dirs,
                "tasks": runtime_env.TASK_REGISTRY.list(), "tools": cli_info.cli_tools_payload(),
                "warnings": list(self.tool_warnings),
                "command_help": self.textual_command_text("/help")["text"],
                "recent_activity": self.recent_activity}

    def list_files(self, payload):
        """Files offered by the @ menu, cached for a few seconds."""
        needle = str(payload.get("query", "")).lower()
        root = Path.cwd()
        now = time.monotonic()
        # Typing in the @ menu asks several times a second: walk the tree
        # once and reuse the listing for a few seconds.
        if self.file_listing["root"] != root or now - self.file_listing["at"] > 5.0:
            ignored = {".git", "node_modules", ".venv", ".venv-build", "__pycache__", ".anvil-code"}
            listed: list[str] = []
            for directory, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = [name for name in dirs if name not in ignored and not os.path.islink(os.path.join(directory, name))]
                base = os.path.relpath(directory, root)
                for name in files:
                    listed.append(name if base == "." else os.path.join(base, name))
                if len(listed) >= 50_000:
                    break
            self.file_listing.update({"root": root, "at": now, "files": listed})
        matches = [path for path in self.file_listing["files"] if needle in path.lower()]
        # File-name matches come before matches elsewhere in the path.
        matches.sort(key=lambda path: (needle not in os.path.basename(path).lower(), len(path), path))
        return {"files": matches[:100]}

    def resume_session(self, payload):
        """Switch to a saved session."""
        target = str(payload.get("id", ""))
        if target not in session_store.list_sessions():
            raise ValueError("Unknown session")
        loaded = session_store.load_session(target)
        if loaded is None:
            raise ValueError("Session could not be loaded")
        session_store.save_session(self.session_id, self.messages)
        self.messages[:] = loaded
        self.session_id = target
        self.recent_activity = None
        return {"session_id": self.session_id, "messages": self.messages}

    def set_model(self, payload):
        """Switch the model: later requests, child agents and the instructions follow it."""
        model = str(payload.get("model", "")).strip()
        if not model or len(model) > 200 or any(ord(c) < 32 for c in model):
            raise ValueError("Invalid model name")
        self.runtime_model = model
        runtime_env.set_active_model(model)
        # The instructions name the model and carry its hints: rebuild them for the new one.
        previous_prompt = self.system_prompt
        self.system_prompt = prompt_build.build_system_prompt(self.additional_dirs, model)
        if self.messages and self.messages[0].get("role") == "system" and self.messages[0].get("content") == previous_prompt:
            self.messages[0]["content"] = self.system_prompt
        self.context_window = compaction_run.get_context_window_size(model)
        self.threshold = compaction_run.get_auto_compact_threshold(model)
        saved = config_store.remember_model_choice(model)
        # Next start: --model and OPENAI_MODEL come before the saved choice.
        overridden_by = "OPENAI_MODEL" if saved and os.environ.get("OPENAI_MODEL") not in (None, "", model) else ""
        return {"model": self.runtime_model, "context_window": self.context_window, "threshold": self.threshold,
                "saved": saved, "overridden_by": overridden_by, "system_prompt": self.system_prompt}

    def list_models(self):
        """The models /model offers."""
        names: list[str] = config_store.configured_model_choices()
        if not names:
            try:
                listing = runtime_env.openai_client().with_options(timeout=10.0).models.list()
                names = sorted({str(item.id) for item in listing.data if getattr(item, "id", None)})
            except Exception:
                logger.debug("Listing the server's models failed", exc_info=True)
        if self.runtime_model not in names:
            names.insert(0, self.runtime_model)
        servers = {name: url for name in names if (url := (runtime_env.model_profile(name) or {}).get("base_url"))}
        return {"models": names, "current": self.runtime_model, "servers": servers}


def run_textual_repl(
    runtime_model: str,
    additional_dirs: list[str],
    tool_warnings: list[str],
    system_prompt: str,
    messages: list,
    session_id: str,
    context_window: int,
    threshold: int,
) -> int:
    return ScreenSession(runtime_model, additional_dirs, tool_warnings, system_prompt, messages, session_id, context_window, threshold).run()


def format_context_usage(messages: list, model: str, context_window: int, threshold: int) -> str:
    """Where the context window is going, by kind of content."""
    try:
        tools, _warnings = tool_table.openai_tools_for_model(model)
        tool_tokens = estimate_text_tokens(json.dumps(tools, ensure_ascii=False, default=str)) if tools else 0
    except Exception:
        tool_tokens = 0
    buckets = {"system": 0, "user": 0, "assistant": 0, "tool": 0}
    summary_tokens = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        tokens = estimate_message_tokens(message)
        if compaction_run.is_compaction_summary_message(message):
            summary_tokens += tokens
            continue
        role = str(message.get("role") or "")
        buckets[role if role in buckets else "user"] += tokens
    ratio = compaction_run.token_calibration(model)
    rows = [
        ("System instructions", buckets["system"]),
        ("Tool definitions", tool_tokens),
        ("Summary of earlier conversation", summary_tokens),
        ("Your messages", buckets["user"]),
        ("Assistant messages", buckets["assistant"]),
        ("Tool results", buckets["tool"]),
    ]
    rows = [(label, int(math.ceil(tokens * ratio))) for label, tokens in rows]
    used = sum(tokens for _label, tokens in rows)
    window = max(1, int(context_window))
    lines = [
        f"Context: about {used:,} of {window:,} tokens ({used * 100 // window}%) · model {model}",
        f"Compaction starts at about {int(threshold):,} tokens; {max(0, int(threshold) - used):,} to go.",
        "",
    ]
    width = max(len(label) for label, _tokens in rows)
    for label, tokens in rows:
        if not tokens:
            continue
        bar = "█" * max(1, round(tokens * 30 / window)) if tokens else ""
        lines.append(f"  {label.ljust(width)}  {tokens:>9,}  {tokens * 100 / window:5.1f}%  {bar}")
    lines.append(f"  {'Free'.ljust(width)}  {max(0, window - used):>9,}  {max(0, window - used) * 100 / window:5.1f}%")
    if abs(ratio - 1.0) > 0.01:
        lines.append("")
        lines.append(f"Estimates are scaled by {ratio:.2f} from the token counts the server has reported.")
    return "\n".join(lines)


def rewind_session_files(session_id: str, since: str = "") -> dict[str, object]:
    """Undo this session's file changes made at or after ``since`` (ISO time), newest first."""
    restored = 0
    failed: list[str] = []
    for event in reversed(snapshot_store._active_snapshot_events(session_id)):
        if since and str(event.get("ts") or "") < since:
            continue
        ok, message = snapshot_store.revert_snapshot_event(session_id, event)
        if ok:
            restored += 1
            target = str(event.get("target") or event.get("path") or "")
            if target:
                # The file now differs from what the model last read.
                file_tools.note_file_seen(session_id, target)
        else:
            failed.append(message)
    return {"restored": restored, "failed": failed}
