"""Shared test setup."""
import os

import pytest

# The application reads the project's .env when it is first imported. Tests
# must never depend on that file, whichever test module happens to load first.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_MODEL", "qwen-3.6-35b")
os.environ.setdefault("ANVIL_CODE_SKIP_PROJECT_ENV", "1")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "edit_guard: keep the read-before-edit check on (most tests call Edit/Write directly without reading first)",
    )


@pytest.fixture(autouse=True)
def _relax_edit_guard(request, monkeypatch):
    """Tool-level tests exercise Edit and Write on files they just created.

    The read-before-edit rule is covered by tests marked ``edit_guard``; it is
    switched off elsewhere so those tests keep targeting one behavior each.
    """
    if request.node.get_closest_marker("edit_guard"):
        yield
        return
    import assistant  # noqa: F401
    from anvil_code import app

    monkeypatch.setattr(app.file_tools, "stale_edit_reason", lambda *_args, **_kwargs: None)
    yield

@pytest.fixture(autouse=True)
def _no_cleanup_of_real_records(monkeypatch):
    """Starting a session removes old records in the background; tests must never do that to the real home folder."""
    from anvil_code import app

    monkeypatch.setattr(app.session_store, "remove_old_records_in_background", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(app.runtime_env, "TASK_LOG_DIR", app.runtime_env.TASK_LOG_DIR.parent / "tasks-not-used-in-tests")
    yield


@pytest.fixture
def runtime(tmp_path):
    """Sessions, events, snapshots, settings and stored approvals live under tmp_path; no settings files are read."""
    from unittest.mock import patch

    from anvil_code import app

    base = tmp_path / "runtime"
    patches = [
        patch.object(app.runtime_env, "SESSION_DIR", base / "sessions"),
        patch.object(app.runtime_env, "EVENT_DIR", base / "events"),
        patch.object(app.runtime_env, "SNAPSHOT_DIR", base / "snapshots"),
        patch.object(app.runtime_env, "TASK_LOG_DIR", base / "tasks"),
        patch.object(app.runtime_env, "CONFIG_PATH", base / "config.jsonc"),
        patch.object(app.runtime_env, "PERMISSION_STORE_PATH", base / "permissions.json"),
        patch.object(app.config_store, "config_candidates", return_value=[]),
        patch.object(app.config_store, "_workspace_config_candidates", return_value=[]),
    ]
    for item in patches:
        item.start()
    app.permission_gate.PERMISSION_ALWAYS.clear()
    yield tmp_path
    app.permission_gate.PERMISSION_ALWAYS.clear()
    for item in reversed(patches):
        item.stop()


@pytest.fixture
def workspace(runtime, monkeypatch):
    """The isolated runtime plus an empty working folder that is the current directory."""
    work = runtime / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


# Tests whose own fixtures are POSIX-only: expected strings with "/" separators, bash command lines
# built from backslash paths. The features run on Windows; these checks of them do not.
POSIX_FIXTURE_TESTS = {
    "test_bash_path_arguments_respect_external_path_policy",
    "test_bash_path_candidates_follow_common_command_wrappers",
    "test_bash_path_candidates_include_path_valued_options",
    "test_bash_path_candidates_split_shell_punctuation_without_spaces",
    "test_workspace_agents_are_loaded_recursively_from_agent_dirs",
    "test_snapshot_store_reports_copy_and_git_restore_sources",
    "test_bash_check_previews_permissions_and_path_scope_without_running",
    "test_permission_handoff_helpers",
    "test_permission_overlay_can_restrict_tool_execution",
    "test_permission_rule_helpers",
}


def pytest_collection_modifyitems(config, items):
    if os.name != "nt":
        return
    skip = pytest.mark.skip(reason="the test's own fixtures are POSIX-only")
    for item in items:
        if item.name in POSIX_FIXTURE_TESTS:
            item.add_marker(skip)
