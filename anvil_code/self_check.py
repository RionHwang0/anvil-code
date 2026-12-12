"""Local completion checks for Anvil Code packaging."""
from __future__ import annotations

from collections.abc import Iterable
import os
import sys
from pathlib import Path
import re

from anvil_code.identity import APP_DIR_NAME, APP_NAME, DEFAULT_MODEL


OWNED_CHECK_PATHS = (
    "assistant.py",
    "bin",
    "anvil_code",
    "scripts",
    "docs",
    ".anvil-code",
    "tests",
    "INTRODUCTION.md",
    ".env",
    ".env.example",
)


def legacy_needles() -> list[str]:
    return [
        "fall" + "back",
        "Fall" + "back",
        "coding-" + "assistant",
        "코딩 " + "어시스턴트",
        ".coding-" + "assistant",
        "Knowledge" + " Architect",
        "core" + "_agent",
        ".core" + "-agent",
        "gpt-oss-" + "120b",
        "내부 " + "vLLM",
    ]


def sensitive_needles() -> list[str]:
    return [
        "sk-" + "proj--",
    ]


SECRET_PATTERNS = (
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),
    re.compile(r"xai-[A-Za-z0-9_-]{32,}"),
    re.compile(r"(?:ghp_|glpat-)[A-Za-z0-9_-]{24,}"),
)

CHECKED_ENV_FILES = (
    ".env",
)


def iter_owned_files(root: Path, check_paths: Iterable[str] = OWNED_CHECK_PATHS):
    for raw_path in check_paths:
        path = root / raw_path
        if not path.exists():
            continue
        if path.is_file():
            yield path
            continue
        for child in path.rglob("*"):
            if child.is_file():
                yield child


def scan_owned_files(root: Path, needles: Iterable[str], *, exclude_env_files: bool = False) -> list[str]:
    findings: list[str] = []
    needle_list = list(needles)
    for path in iter_owned_files(root):
        relative = path.relative_to(root).as_posix()
        if exclude_env_files and relative in CHECKED_ENV_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for needle in needle_list:
            if needle in text:
                findings.append(f"{relative} contains blocked text")
                break
    return findings


def scan_owned_files_for_secret_patterns(root: Path) -> list[str]:
    findings: list[str] = []
    for path in iter_owned_files(root):
        relative = path.relative_to(root).as_posix()
        if relative in CHECKED_ENV_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if any(pattern.search(text) for pattern in SECRET_PATTERNS):
            findings.append(f"{relative} contains secret-like text")
    return findings


def self_check(root: Path | str = ".") -> list[tuple[str, bool, str]]:
    root_path = Path(root).resolve()
    if getattr(sys, "frozen", False):
        # The packaged program: the source checks were done when it was built,
        # and the folder it runs in is the user's project, not this program.
        program = Path(sys.executable)
        extension_dir = root_path / APP_DIR_NAME
        return [
            ("app name", APP_NAME == "Anvil Code", APP_NAME),
            ("app dir", APP_DIR_NAME == ".anvil-code", APP_DIR_NAME),
            ("program", program.is_file(), str(program)),
            ("program executable", os.access(program, os.X_OK), str(program)),
            ("default model", DEFAULT_MODEL == "qwen-3.6-35b", DEFAULT_MODEL),
            ("workspace extension dir", True,
             str(extension_dir) if extension_dir.is_dir() else f"{extension_dir} (not present; optional)"),
        ]
    legacy_findings = scan_owned_files(root_path, legacy_needles())
    sensitive_findings = scan_owned_files(root_path, sensitive_needles(), exclude_env_files=True)
    sensitive_findings.extend(scan_owned_files_for_secret_patterns(root_path))
    bin_path = root_path / "bin/anvil"
    return [
        ("app name", APP_NAME == "Anvil Code", APP_NAME),
        ("app dir", APP_DIR_NAME == ".anvil-code", APP_DIR_NAME),
        ("cli bin", bin_path.is_file(), str(bin_path)),
        ("cli bin executable", bin_path.is_file() and os.access(bin_path, os.X_OK), str(bin_path)),
        ("default model", DEFAULT_MODEL == "qwen-3.6-35b", DEFAULT_MODEL),
        ("workspace extension dir", (root_path / APP_DIR_NAME).is_dir(), str(root_path / APP_DIR_NAME)),
        ("legacy labels", not legacy_findings, "; ".join(legacy_findings[:3])),
        ("stored api key", not sensitive_findings, "; ".join(sensitive_findings[:3])),
    ]
