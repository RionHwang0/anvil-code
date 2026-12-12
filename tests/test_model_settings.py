"""Which model runs: choices from the environment and settings, switching with /model."""
from __future__ import annotations

import json
from unittest.mock import patch
import pytest
from anvil_code import app
import os
from anvil_code.runtime_settings import RuntimePaths, resolve_runtime_model

os.environ.setdefault("OPENAI_API_KEY", "test-key")


def test_wrong_model_error_says_what_to_check():
    class NotFound(Exception):
        status_code = 404

    text = app.runtime_env.format_repl_error(NotFound("Error code: 404"))
    assert "OPENAI_MODEL" in text and "OPENAI_BASE_URL" in text
    assert app.runtime_env.format_repl_error("plain failure") == "Error: plain failure"


def test_runtime_settings_have_explicit_precedence(tmp_path):
    paths = RuntimePaths.from_home(".anvil-code-test", tmp_path)
    assert paths.sessions == tmp_path / ".anvil-code-test" / "sessions"
    assert paths.permissions.name == "permissions.json"
    assert resolve_runtime_model({"model": "config"}, "default", environ={}) == "config"
    # As in Claude Code: the environment comes before the settings file, --model before both.
    assert resolve_runtime_model({"model": "config"}, "default", environ={"OPENAI_MODEL": "env"}) == "env"
    assert resolve_runtime_model({"model": "config"}, "default", cli_override="cli", environ={"OPENAI_MODEL": "env"}) == "cli"
    assert resolve_runtime_model(
        {"model": "config"},
        "default",
        environ={"ANVIL_CODE_MODEL_OVERRIDE": "environment"},
    ) == "environment"
    assert resolve_runtime_model(
        {"model": "config"},
        "default",
        cli_override="cli",
        environ={"ANVIL_CODE_MODEL_OVERRIDE": "environment"},
    ) == "cli"


def test_model_choices_come_from_the_environment_in_order():
    env = {"OPENAI_MODELS": " qwen-3.6-35b, gemma-4 ;qwen-3.6-35b,\n'coder-32b' ,"}
    assert app.config_store.configured_model_choices(env) == ["qwen-3.6-35b", "gemma-4", "coder-32b"]
    assert app.config_store.configured_model_choices({}) == []


def test_model_choices_fall_back_to_the_settings_file(monkeypatch):
    monkeypatch.delenv("OPENAI_MODELS", raising=False)
    with patch.object(app.config_store, "load_config", return_value={"availableModels": ["a", "b", "a"]}):
        assert app.config_store.configured_model_choices() == ["a", "b"]
    monkeypatch.setenv("OPENAI_MODELS", "x,y")
    with patch.object(app.config_store, "load_config", return_value={"availableModels": ["a", "b"]}):
        assert app.config_store.configured_model_choices() == ["x", "y"]


def test_model_choice_is_saved_to_the_user_settings_file(tmp_path):

    path = tmp_path / "config.jsonc"
    path.write_text('{"compaction": {"tailTurns": 3}}', encoding="utf-8")
    with patch.object(app.config_store, "config_candidates", return_value=[path]):
        assert app.config_store.remember_model_choice("gemma-4") is True
    assert json.loads(path.read_text(encoding="utf-8")) == {"compaction": {"tailTurns": 3}, "model": "gemma-4"}
    with patch.object(app.config_store, "config_candidates", return_value=[]):
        assert app.config_store.remember_model_choice("gemma-4") is False


def test_numbered_models_carry_their_own_server_and_key(monkeypatch):
    env = {
        "OPENAI_MODEL_2": "gemma-4",
        "OPENAI_MODEL_2_BASE_URL": "http://second/v1",
        "OPENAI_MODEL_2_API_KEY": "second-key",
        "OPENAI_MODEL_1": "qwen-3.6-35b",
        "OPENAI_MODEL_10": "coder-32b",
        "OPENAI_MODEL_10_API_KEY": "sk-your-api-key-here",  # a template value is not a key
        "OPENAI_MODELS": "gemma-4, extra",
    }
    profiles = app.runtime_env.configured_model_profiles(env)
    assert [profile["name"] for profile in profiles] == ["qwen-3.6-35b", "gemma-4", "coder-32b", "extra"]
    assert profiles[1]["base_url"] == "http://second/v1" and profiles[1]["api_key"] == "second-key"
    assert profiles[0]["base_url"] == "" and profiles[2]["api_key"] == ""
    assert app.config_store.configured_model_choices(env) == ["qwen-3.6-35b", "gemma-4", "coder-32b", "extra"]

    for key in list(os.environ):
        if key.startswith("OPENAI_MODEL"):
            monkeypatch.delenv(key)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    made = []
    shared = object()
    with patch.object(app.runtime_env, "client", shared), patch.object(app.runtime_env, "_MODEL_CLIENTS", {}), \
         patch.object(app.runtime_env, "BASE_URL", "http://shared/v1"), \
         patch.object(app.runtime_env, "new_openai_client", side_effect=lambda key, base_url=None: made.append((key, base_url)) or object()):
        assert app.runtime_env.openai_client("qwen-3.6-35b") is shared
        assert app.runtime_env.openai_client("extra") is shared
        assert app.runtime_env.openai_client("not-listed") is shared
        own = app.runtime_env.openai_client("gemma-4")
        assert own is not shared and app.runtime_env.openai_client("gemma-4") is own
        assert app.runtime_env.model_base_url("gemma-4") == "http://second/v1"
        assert app.runtime_env.model_base_url("qwen-3.6-35b") == "http://shared/v1"
    assert made == [("second-key", "http://second/v1")]


@pytest.fixture
def runtime(tmp_path):
    base = tmp_path / "runtime"
    patches = [
        patch.object(app.runtime_env, "SESSION_DIR", base / "sessions"),
        patch.object(app.runtime_env, "EVENT_DIR", base / "events"),
        patch.object(app.runtime_env, "SNAPSHOT_DIR", base / "snapshots"),
        patch.object(app.runtime_env, "CONFIG_PATH", base / "config.jsonc"),
        patch.object(app.runtime_env, "PERMISSION_STORE_PATH", base / "permissions.json"),
        patch.object(app.config_store, "config_candidates", return_value=[]),
        patch.object(app.config_store, "_workspace_config_candidates", return_value=[]),
    ]
    for item in patches:
        item.start()
    before = app.runtime_env.ACTIVE_MODEL
    yield tmp_path
    app.runtime_env.set_active_model(before)
    for item in reversed(patches):
        item.stop()


def start_session(first_model):
    """Start the screen runtime without a screen and hand back what the screen would hold."""
    captured = {}

    def fake_tui(config):
        captured["config"] = config
        return 0

    system_prompt = app.prompt_build.build_system_prompt([], first_model)
    messages = [{"role": "system", "content": system_prompt}]
    app.runtime_env.set_active_model(first_model)
    with patch.object(app.screen_session, "run_anvil_code_tui", side_effect=fake_tui):
        app.screen_session.run_textual_repl(first_model, [], [], system_prompt, messages, "switch-session", 240_000, 200_000)
    return captured["config"], messages


def test_model_switch_updates_instructions_and_followers(runtime):
    config, messages = start_session("model-a")
    assert " - Model: model-a" in messages[0]["content"]

    result = config.ui_action("set_model", {"model": "model-b"})

    assert result["model"] == "model-b"
    # The instructions the model reads name the new model, in the live conversation too.
    assert " - Model: model-b" in result["system_prompt"]
    assert " - Model: model-b" in messages[0]["content"]
    assert "model-a" not in messages[0]["content"]
    # Built-in child agents and the summary writer follow the session's model.
    agents = app.extension_store.load_anvil_codes()
    assert app.extension_store._agent_model(agents["general"]) == "model-b"
    assert app.extension_store._agent_model(agents["explore"]) == "model-b"
    assert app.compaction_run.compaction_agent_summary_settings("model-b")[1] == "model-b"


def test_built_in_agents_do_not_pin_the_start_up_model(runtime):
    app.runtime_env.set_active_model("model-a")
    agents = app.extension_store.load_anvil_codes()
    for name in ("general", "plan", "build", "review", "explore", "compaction"):
        assert app.extension_store._agent_model(agents[name]) == "model-a"
    app.runtime_env.set_active_model("model-c")
    assert app.extension_store._agent_model(app.extension_store.load_anvil_codes()["review"]) == "model-c"


def test_an_agent_with_its_own_model_keeps_it(runtime):
    app.runtime_env.set_active_model("model-a")
    agent = app.extension_store.load_anvil_codes()["general"]
    pinned = app.extension_store.AnvilCodeDefinition(agent.name, agent.path, agent.prompt, {**agent.meta, "model": "special"}, {**agent.config, "model": "special"})
    assert app.extension_store._agent_model(pinned) == "special"
