"""The session behind the screen: every action the screen can ask for, and the slash commands."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from anvil_code import app


@pytest.fixture
def session(workspace):
    """Start the session without a screen; hand back what the screen would hold."""
    captured = {}

    def fake_screen(config):
        captured["config"] = config
        return 0

    before = app.runtime_env.ACTIVE_MODEL
    system_prompt = app.prompt_build.build_system_prompt([], "model-a")
    messages = [{"role": "system", "content": system_prompt}]
    app.runtime_env.set_active_model("model-a")
    with patch.object(app.screen_session, "run_anvil_code_tui", side_effect=fake_screen):
        code = app.screen_session.run_textual_repl("model-a", [], ["a warning"], system_prompt, messages, "screen-session", 240_000, 200_000)
    assert code == 0
    yield captured["config"], messages, workspace
    app.runtime_env.set_active_model(before)


def command(config, text):
    return config.ui_action("command", {"command": text})["text"]


def test_snapshot_describes_the_session(session):
    config, messages, workspace = session
    app.session_store.save_session("earlier", [{"role": "system", "content": "s"}, {"role": "user", "content": "first question"}])

    snapshot = config.ui_action("snapshot", {})

    assert snapshot["model"] == "model-a" and snapshot["session_id"] == "screen-session"
    assert snapshot["message_count"] == len(messages) and snapshot["tokens"] > 0
    assert snapshot["warnings"] == ["a warning"]
    assert "/help" in snapshot["command_help"]
    assert snapshot["recent_activity"] == [
        {"id": "earlier", "first_prompt": "first question", "modified_ms": snapshot["recent_activity"][0]["modified_ms"]},
    ]


def test_file_menu_lists_matches_with_file_names_first(session):
    config, _messages, workspace = session
    (workspace / "notes").mkdir()
    (workspace / "notes" / "plan.md").write_text("x", encoding="utf-8")
    (workspace / "plan_notes.txt").write_text("x", encoding="utf-8")
    (workspace / ".git").mkdir()
    (workspace / ".git" / "plan").write_text("x", encoding="utf-8")

    files = config.ui_action("files", {"query": "PLAN"})["files"]

    assert files[0] in ("plan_notes.txt", str(app.screen_session.Path("notes") / "plan.md"))
    assert set(files) == {"plan_notes.txt", str(app.screen_session.Path("notes") / "plan.md")}
    assert config.ui_action("files", {"query": "no-such-file"})["files"] == []


def test_sessions_are_listed_and_resumed(session):
    config, messages, _workspace = session
    saved = [{"role": "system", "content": "s"}, {"role": "user", "content": "old"}, {"role": "assistant", "content": "old answer"}]
    app.session_store.save_session("older", saved)

    listed = config.ui_action("sessions", {})["sessions"]
    assert {"id": "older", "preview": "old answer"} in listed
    assert all(item["id"] != "screen-session" for item in listed)

    result = config.ui_action("resume", {"id": "older"})
    assert result["session_id"] == "older" and messages == saved
    # The session that was open is saved before switching.
    assert app.session_store.load_session("screen-session") is not None
    assert config.ui_action("snapshot", {})["session_id"] == "older"

    with pytest.raises(ValueError, match="Unknown session"):
        config.ui_action("resume", {"id": "missing"})


def test_model_list_comes_from_the_environment_or_the_server(session):
    config, _messages, _workspace = session
    with patch.object(app.config_store, "configured_model_choices", return_value=["model-a", "model-b"]):
        assert config.ui_action("models", {}) == {"models": ["model-a", "model-b"], "current": "model-a", "servers": {}}
    # Nothing configured and the server cannot be asked: the current model is still offered.
    with patch.object(app.config_store, "configured_model_choices", return_value=[]), \
         patch.object(app.runtime_env, "openai_client", side_effect=RuntimeError("no server")):
        assert config.ui_action("models", {})["models"] == ["model-a"]


def test_invalid_model_names_are_refused(session):
    config, _messages, _workspace = session
    for bad in ("", "x" * 201, "bad\nname"):
        with pytest.raises(ValueError, match="Invalid model name"):
            config.ui_action("set_model", {"model": bad})


def test_shell_shortcut_runs_the_command(session):
    config, _messages, _workspace = session
    with pytest.raises(ValueError, match="empty"):
        config.ui_action("execute_bash", {"command": "  "})
    with patch.object(app.tool_runner, "execute_tool", return_value=("ui-1", "hello")) as execute:
        assert config.ui_action("execute_bash", {"command": "echo hello"}) == {"text": "hello"}
    call = execute.call_args
    assert call.args[0]["name"] == "Bash" and "echo hello" in call.args[0]["args"]
    assert call.kwargs["session_id"] == "screen-session"


def test_task_diff_and_rewind_actions(session):
    config, _messages, _workspace = session
    assert config.ui_action("tasks", {})["tasks"] == app.runtime_env.TASK_REGISTRY.list()
    stopped = config.ui_action("kill_task", {"id": "no-such-task"})
    assert stopped["ok"] is False and stopped["text"]
    assert config.ui_action("diffs", {}) == {"diffs": []}
    assert isinstance(config.ui_action("rewind_files", {"since": ""}), dict)
    with pytest.raises(ValueError, match="Unknown UI action"):
        config.ui_action("no-such-action", {})


def test_slash_commands_answer_with_text(session):
    config, _messages, workspace = session
    assert "model-a" in command(config, "/status")
    assert "model-a" in command(config, "/version")
    assert "/model" in command(config, "/help")
    assert command(config, "/shortcuts")
    assert str(workspace) in command(config, "/cwd")
    assert "Bash" in command(config, "/tools")
    assert command(config, "/context")
    assert command(config, "/tasks")
    assert command(config, "/permissions")
    assert command(config, "/agents")
    assert command(config, "/commands")
    assert command(config, "/sessions")
    assert command(config, "/diffs")
    assert command(config, "/memory").startswith("memory file:")
    assert command(config, "/attach") == "usage: /attach <image-path>"
    assert command(config, "/images")


def test_unknown_slash_command_names_it_once(session):
    config, _messages, _workspace = session
    text = command(config, "/no-such-command")
    assert "/no-such-command" in text and "//no-such-command" not in text


def test_a_failing_command_reports_the_error_instead_of_raising(session):
    config, _messages, _workspace = session
    with patch.object(app.cli_info, "cli_tools_payload", side_effect=RuntimeError("boom")):
        assert "boom" in command(config, "/tools")
