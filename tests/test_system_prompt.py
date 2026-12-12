"""What the system prompt carries."""
from __future__ import annotations

from anvil_code import app
import subprocess


def test_system_prompt_carries_the_working_rules_and_memory(runtime, monkeypatch):
    monkeypatch.chdir(runtime)
    memory = app.prompt_build.project_memory_path()
    memory.parent.mkdir(parents=True)
    memory.write_text("- 2026-12-01: 테스트는 make test 로 실행", encoding="utf-8")
    prompt = app.prompt_build.build_system_prompt([], "qwen-3.6-35b")
    assert "# Verifying your work" in prompt
    assert "send them together in one response" in prompt
    assert "Never run destructive git commands" in prompt
    assert "find ~" not in prompt
    assert "make test 로 실행" in prompt and str(memory) in prompt


def test_git_state_is_part_of_the_system_prompt(workspace):
    def git(*args):
        subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True)

    git("init", "-q", "-b", "feature/login")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "add app")
    (workspace / "app.py").write_text("x = 2\n", encoding="utf-8")
    (workspace / "notes.txt").write_text("wip\n", encoding="utf-8")
    prompt = app.prompt_build.build_system_prompt([], "qwen-3.6-35b")
    assert "Current branch: feature/login" in prompt
    assert " M app.py" in prompt and "?? notes.txt" in prompt
    assert "add app" in prompt
    assert "may be the user's work in progress" in prompt


def test_no_git_section_outside_a_repository(workspace):
    assert "Git state at session start" not in app.prompt_build.build_system_prompt([], "qwen-3.6-35b")
