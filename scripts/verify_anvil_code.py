#!/usr/bin/env python3
"""Run deterministic offline and optional live verification for Anvil Code."""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SECRET_PATTERN = r"(?:sk-(?:proj-)?|xai-|ghp_|glpat-)[A-Za-z0-9_-]{24,}"


def run_command(
    args: list[str],
    *,
    allow_failure: bool = False,
    capture_output: bool = True,
    input_text: str | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **(env_overrides or {})}
    result = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        input=input_text,
        text=True,
        capture_output=capture_output,
        check=False,
    )
    if result.returncode and not allow_failure:
        raise SystemExit(f"verification failed ({result.returncode}): {' '.join(args)}\n{result.stderr}")
    return result


def require_json_ok(
    args: list[str],
    expected: dict[str, object] | None = None,
    *,
    contains: dict[str, list[str]] | None = None,
) -> dict[str, object]:
    result = run_command(args)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"verification failed: invalid JSON from {' '.join(args)}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"verification failed: expected JSON object from {' '.join(args)}")
    for key, value in (expected or {}).items():
        if payload.get(key) != value:
            raise SystemExit(f"verification failed: expected {key}={value!r}")
    for key, needles in (contains or {}).items():
        text = str(payload.get(key) or "")
        for needle in needles:
            if needle not in text:
                raise SystemExit(f"verification failed: expected {key} to contain {needle!r}")
    if payload.get("ok") is False:
        raise SystemExit(f"verification failed: {args} reported ok=false")
    return payload


SCAN_SKIP_DIRS = {".git", ".venv", ".venv-build", "build", "dist", "release", "__pycache__", ".pytest_cache", ".ruff_cache"}


def require_no_secrets() -> None:
    """No key-shaped text in the project files (private .env files and templates aside)."""
    pattern = re.compile(SECRET_PATTERN)
    found: list[str] = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in SCAN_SKIP_DIRS]
        for name in files:
            if name.startswith(".env") or name.endswith(".example"):
                continue
            path = Path(folder) / name
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    found.append(f"{path.relative_to(ROOT)}:{number}")
    if found:
        raise SystemExit("verification failed: key-shaped text in " + ", ".join(found[:10]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "qwen-3.6-35b"))
    args = parser.parse_args(argv)

    python_files = [str(path.relative_to(ROOT)) for path in ROOT.rglob("*.py") if ".venv" not in path.parts]
    run_command([sys.executable, "-m", "py_compile", *python_files])
    require_json_ok([sys.executable, "assistant.py", "--self-check", "--json"], {"ok": True})
    require_json_ok([sys.executable, "bin/anvil", "--version", "--json"], {"app": "Anvil Code"})
    require_no_secrets()
    if not args.skip_tests:
        run_command([sys.executable, "-m", "pytest", "-q"], capture_output=False)
    if args.live:
        api_key = getpass.getpass("OPENAI_API_KEY: ").strip()
        if not api_key:
            raise SystemExit("OPENAI_API_KEY is required for --live")
        run_command(
            [
                sys.executable,
                "assistant.py",
                "--model-smoke",
                "--model",
                args.model,
                "--api-key-stdin",
                "--json",
            ],
            capture_output=False,
            input_text=api_key + "\n",
        )
    print("Anvil Code verification completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
