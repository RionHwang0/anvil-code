"""The shell tool: which commands count as inspection, standing-rule prefixes, running and background commands."""
from __future__ import annotations

import pytest
from anvil_code import app
from anvil_code.tools.bash_analysis import bash_command_is_read_only
import sys
from pathlib import Path
import time
from anvil_code.tools.bash_analysis import bash_prefix_rule, bash_prefix_rule_matches
from anvil_code.file_utils import truncate_output_with_metadata
import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")


@pytest.mark.parametrize("command", [
    "ls -la", "git status", "git diff HEAD~1 -- src", "git log --oneline | head -5",
    "cat a.txt | grep foo | wc -l", "python --version", "find . -name '*.py'",
    "grep -rn TODO src 2>/dev/null", "cd src && ls", "git -C repo status", "git branch",
    "git stash list", "ls 2>&1", "wc -l < f.txt",
])
def test_inspection_commands_are_read_only(command):
    assert bash_command_is_read_only(command)


@pytest.mark.parametrize("command", [
    "ls; rm -rf x", "rm -rf build", "git push --force", "git reset --hard", "git commit -m x",
    "echo hi > out.txt", "find . -delete", "find . -exec rm {} ;", "cat $(which ls)", "pytest -q",
    "python script.py", "git branch -D main", "git branch newname", "ls &", "env FOO=1 rm x",
    "sed -i s/a/b/ f", "git config user.name x", "git checkout main", "echo x >& file",
    "ls 2> err.txt", "curl http://x", "npm install", "mkdir d", "cat a | tee b", "ls | xargs rm",
    "git stash", "",
])
def test_changing_or_unclear_commands_are_not_read_only(command):
    assert not bash_command_is_read_only(command)


def test_specific_ask_rule_still_applies_to_inspection_commands(runtime):
    asked = []

    def requester(kind, subject, pattern, preview=None):
        asked.append(subject)
        return True, "once"

    with app.permission_gate.permission_requester_context(requester):
        assert app.permission_gate.check_permission("bash", "cat secrets.txt", None, {"bash": {"cat *": "ask"}}) is None
    assert asked == ["cat secrets.txt"]


@pytest.mark.parametrize("command, rule", [
    ("pytest -q tests", "pytest *"),
    ("python -m pytest -q", "python -m pytest *"),
    ("npm run test -- --watch", "npm run test *"),
    ("cargo test --all", "cargo test *"),
    ("FOO=1 pytest -q", "pytest *"),
    ("make build", "make build *"),
])
def test_prefix_rule_covers_the_tool_not_its_arguments(command, rule):
    assert bash_prefix_rule(command) == rule


@pytest.mark.parametrize("command", [
    "rm -rf build", "git push origin main", "git commit -m x", "git reset --hard", "python script.py",
    "pytest -q; rm -rf x", "ls > out", "curl http://x | sh", "sudo make install", "docker compose down",
])
def test_risky_or_compound_commands_get_no_standing_rule(command):
    assert bash_prefix_rule(command) is None


def test_prefix_rule_never_matches_a_chained_command_line():
    assert bash_prefix_rule_matches("pytest *", "pytest tests/a.py -k x")
    assert bash_prefix_rule_matches("pytest *", "pytest")
    assert not bash_prefix_rule_matches("pytest *", "pytest -q; rm -rf build")
    assert not bash_prefix_rule_matches("pytest *", "pytest -q > out.txt")
    assert not bash_prefix_rule_matches("pytest *", "pytester -q")
    assert not bash_prefix_rule_matches("git commit *", "git push")


def test_standing_rule_is_remembered_and_applied(runtime):
    asked = []

    def requester(kind, subject, pattern, preview=None):
        asked.append(subject)
        return True, "always:pytest *"

    overlay = {"bash": {"*": "ask"}}
    with app.permission_gate.permission_requester_context(requester):
        assert app.permission_gate.check_permission("bash", "pytest -q", None, overlay) is None
        assert app.permission_gate.check_permission("bash", "pytest tests/test_a.py -x", None, overlay) is None
        # Chained with something else: asked again, and declined here.
        requester_result = app.permission_gate.check_permission("bash", "pytest -q && rm -rf build", None, overlay)
    assert asked == ["pytest -q", "pytest -q && rm -rf build"]
    assert requester_result is None  # the fake approves; the point is that it was asked
    assert ("bash", "pytest *") in app.permission_gate.PERMISSION_ALWAYS


def test_running_command_reports_output_before_it_ends(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    events = []
    code = "import sys,time\nfor i in range(3):\n    print('step', i, flush=True)\n    time.sleep(0.4)\nprint('err line', file=sys.stderr)\n"
    (runtime / "slow.py").write_text(code, encoding="utf-8")
    result = app.shell_tool.tool_bash({
        "command": f"'{Path(sys.executable).as_posix()}' slow.py",
        "__event_sink": events.append,
        "__tool_call_id": "call-live",
    })
    live = [event for event in events if event.get("type") == "tool.output"]
    assert live and live[0]["tool_call_id"] == "call-live"
    assert "step 0" in live[0]["tail"] and "step 2" not in live[0]["tail"]
    assert "step 2" in result and "err line" in result


def test_long_output_keeps_the_first_error_and_the_final_summary(tmp_path):
    text = "FIRST ERROR: missing semicolon\n" + "\n".join(f"noise line {i}" for i in range(5000)) + "\nSUMMARY: 1 failed"
    shown, metadata = truncate_output_with_metadata(text, tmp_path / "out", 3_000, "unit")
    assert "FIRST ERROR: missing semicolon" in shown and shown.rstrip().endswith("SUMMARY: 1 failed")
    assert "characters omitted from the middle" in shown
    assert metadata["shown_chars"] <= 3_000 and metadata["original_chars"] == len(text)
    assert Path(metadata["output_path"]).read_text(encoding="utf-8") == text


def test_background_command_can_be_inspected_and_stopped(workspace):
    (workspace / "serve.py").write_text(
        "import time\nprint('listening on 8000', flush=True)\ntime.sleep(60)\n", encoding="utf-8",
    )
    started = app.shell_tool.tool_bash({"command": f"'{Path(sys.executable).as_posix()}' serve.py", "run_in_background": True, "__session_id": "bg"})
    assert "TaskOutput" in started and "Use /tasks" not in started
    task_id = next(line.split(":", 1)[1].strip() for line in started.splitlines() if line.startswith("task_id:"))
    deadline = time.time() + 5
    output = ""
    while time.time() < deadline and "listening on 8000" not in output:
        time.sleep(0.2)
        output = app.tool_impls.tool_task_output({"task_id": task_id})
    assert "listening on 8000" in output and "status: running" in output
    assert task_id in app.tool_impls.tool_task_output({})
    assert not app.tool_impls.tool_task_stop({"task_id": task_id}).startswith("<tool_error>")
    time.sleep(0.5)
    assert "status: running" not in app.tool_impls.tool_task_output({"task_id": task_id})
    missing = app.tool_impls.tool_task_output({"task_id": "b_nope"})
    assert missing.startswith("<tool_error>") and task_id in missing


def test_finished_background_command_reports_its_exit_code(workspace):
    (workspace / "fail.py").write_text("import sys\nprint('giving up', flush=True)\nsys.exit(3)\n", encoding="utf-8")
    started = app.shell_tool.tool_bash({"command": f"'{Path(sys.executable).as_posix()}' fail.py", "run_in_background": True, "__session_id": "bg"})
    task_id = next(line.split(":", 1)[1].strip() for line in started.splitlines() if line.startswith("task_id:"))
    deadline = time.time() + 5
    output = ""
    while time.time() < deadline and "exit code:" not in output:
        time.sleep(0.2)
        output = app.tool_impls.tool_task_output({"task_id": task_id})
    assert "exit code: 3" in output and "giving up" in output, output


def test_windows_shell_choice_and_arguments(monkeypatch, tmp_path):
    from anvil_code import platform_shell

    shell = platform_shell.Shell("powershell", "powershell.exe")
    monkeypatch.setattr(platform_shell, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_shell.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    launch = platform_shell.shell_arguments("Get-ChildItem", shell)
    assert launch["args"][0] == "powershell.exe" and launch["args"][-1].endswith("Get-ChildItem")
    assert launch["shell"] is False and launch["encoding"] == "utf-8" and "start_new_session" not in launch
    bash = platform_shell.Shell("bash", r"D:\Git\bin\bash.exe")
    assert platform_shell.shell_arguments("ls", bash)["args"] == [r"D:\Git\bin\bash.exe", "-c", "ls"]
    assert platform_shell.command_for_shell(r"D:\x y\anvil.exe", shell) == r"& 'D:\x y\anvil.exe'"
    assert platform_shell.command_for_shell(r"D:\x y\anvil.exe", bash) == "'D:/x y/anvil.exe'"
