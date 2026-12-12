"""Permission decisions: asking, standing rules, and what a denial tells the model."""
from __future__ import annotations

import pytest
from anvil_code import app
from anvil_code.tools.bash_analysis import bash_prefix_rule, bash_prefix_rule_matches
from anvil_code.tools.common import PermissionDeniedText, tool_error


@pytest.fixture
def workspace_with_file(workspace):
    (workspace / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return workspace


def test_blanket_shell_ask_skips_inspection_but_asks_for_changes(runtime):
    asked = []

    def requester(kind, subject, pattern, preview=None):
        asked.append(subject)
        return False, "denied"

    overlay = {"bash": {"*": "ask"}}
    with app.permission_gate.permission_requester_context(requester):
        assert app.permission_gate.check_permission("bash", "git status", None, overlay) is None
        assert app.permission_gate.check_permission("bash", "rm -rf build", None, overlay) is not None
    assert asked == ["rm -rf build"]


def test_exact_always_stores_the_exact_command(runtime):
    with app.permission_gate.permission_requester_context(lambda *args: (True, "always")):
        app.permission_gate.check_permission("bash", "rm -rf build", None, {"bash": {"*": "ask"}})
    assert ("bash", "rm -rf build") in app.permission_gate.PERMISSION_ALWAYS
    asked = []
    with app.permission_gate.permission_requester_context(lambda *args: (asked.append(args[1]) or (False, "denied"))):
        assert app.permission_gate.check_permission("bash", "rm -rf build", None, {"bash": {"*": "ask"}}) is None
        assert app.permission_gate.check_permission("bash", "rm -rf src", None, {"bash": {"*": "ask"}}) is not None
    assert asked == ["rm -rf src"]


def test_cd_into_the_workspace_does_not_defeat_a_standing_rule(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    inside = f"cd {runtime} && pytest -q"
    assert bash_prefix_rule(inside) == "pytest *"
    assert bash_prefix_rule_matches("pytest *", inside)
    assert bash_prefix_rule_matches("pytest *", "cd tests && pytest -q") is True
    # A cd to somewhere else, or more chaining, is still a compound command line.
    assert bash_prefix_rule("cd /etc && pytest -q") is None
    assert not bash_prefix_rule_matches("pytest *", "cd /etc && pytest -q")
    assert not bash_prefix_rule_matches("pytest *", f"cd {runtime} && pytest -q && rm -rf build")


def test_denial_tells_the_model_not_to_work_around_it():
    denied = tool_error(PermissionDeniedText("권한 요청이 거부되었습니다: bash rm -rf build"))
    failed = tool_error("파일을 찾을 수 없습니다: x")
    assert "우회해서" in denied and "바로잡으세요" not in denied
    assert "바로잡으세요" in failed and "우회" not in failed
    assert "2-3가지" not in denied + failed


def test_declined_shell_command_carries_the_denial_wording(workspace_with_file):
    with app.permission_gate.permission_requester_context(lambda *args: (False, "denied")):
        token = app.permission_gate.PERMISSION_OVERLAY.set({"bash": {"*": "ask"}})
        try:
            result = app.shell_tool.tool_bash({"command": "rm -rf build"})
        finally:
            app.permission_gate.PERMISSION_OVERLAY.reset(token)
    assert result.startswith("<tool_error>") and "우회하지" in result and "다음 지시를 기다립니다" in result
