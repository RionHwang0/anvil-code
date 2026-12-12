"""Path normalization and workspace scope helpers for Anvil Code."""
from __future__ import annotations

import os
from pathlib import Path


def expand_path(path: str, base_dir: str | None = None) -> str:
    if base_dir is None:
        base_dir = os.getcwd()
    path = path.strip()
    if not path:
        return base_dir
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.normpath(os.path.join(base_dir, expanded))


def workspace_roots(
    cwd: str | None = None,
    additional_working_directories: list[object] | None = None,
) -> list[Path]:
    roots = [Path(cwd or os.getcwd())]
    for raw in additional_working_directories or []:
        if not str(raw).strip():
            continue
        root = Path(expand_path(str(raw), cwd or os.getcwd()))
        if root not in roots:
            roots.append(root)
    resolved_roots = []
    for root in roots:
        try:
            resolved = root.expanduser().resolve()
        except Exception:
            resolved = root.expanduser()
        if resolved not in resolved_roots:
            resolved_roots.append(resolved)
    return resolved_roots


def path_permission_scope(subject: str, roots: list[Path]) -> dict[str, object]:
    path = Path(subject)
    try:
        resolved = path.expanduser().resolve()
    except Exception:
        resolved = path.expanduser()
    for root in roots:
        try:
            resolved.relative_to(root)
            return {"scope": "workspace", "root": str(root), "external": False}
        except ValueError:
            continue
        except Exception:
            continue
    return {"scope": "external", "root": None, "external": True}


def suggest_path_under_cwd(requested_path: str, cwd: str | None = None) -> str | None:
    cwd = cwd or os.getcwd()
    cwd_parent = os.path.dirname(cwd)
    sep = os.sep
    prefix = cwd_parent + sep if cwd_parent != sep else sep

    if (
        not requested_path.startswith(prefix)
        or requested_path.startswith(cwd + sep)
        or requested_path == cwd
    ):
        return None

    rel = os.path.relpath(requested_path, cwd_parent)
    corrected = os.path.join(cwd, rel)
    return corrected if os.path.exists(corrected) else None
