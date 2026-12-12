"""Permission helper functions used by tool implementations."""
from __future__ import annotations

import fnmatch
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional


NormalizeOverlay = Callable[[Optional[dict]], dict]
PATH_PERMISSION_KINDS = {"bash.path", "read", "write", "edit"}


def permission_overlay_summary(
    overlay: dict | None,
    derived_kinds: list[str] | None = None,
    normalize: NormalizeOverlay | None = None,
) -> dict[str, object]:
    if normalize:
        normalized = normalize(overlay)
    else:
        normalized = overlay if isinstance(overlay, dict) else {}
    derived = sorted({str(kind) for kind in (derived_kinds or []) if str(kind).strip()})
    if not normalized:
        return {
            "enabled": False,
            "kinds": [],
            "rule_counts": {},
            "action_counts": {},
            "derived_kinds": derived,
        }
    rule_counts: dict[str, int] = {}
    action_counts: dict[str, dict[str, int]] = {}
    for kind, rules in normalized.items():
        if not isinstance(rules, dict):
            continue
        kind_text = str(kind)
        rule_counts[kind_text] = len(rules)
        counts: dict[str, int] = {}
        for action in rules.values():
            action_text = str(action).lower()
            counts[action_text] = counts.get(action_text, 0) + 1
        action_counts[kind_text] = counts
    return {
        "enabled": bool(rule_counts),
        "kinds": sorted(rule_counts),
        "rule_counts": rule_counts,
        "action_counts": action_counts,
        "derived_kinds": derived,
    }


def format_permission_overlay_handoff(summary: dict[str, Any]) -> str:
    if not summary.get("enabled"):
        return "none"
    rule_counts = summary.get("rule_counts")
    derived = set(str(kind) for kind in summary.get("derived_kinds", []) if str(kind).strip())
    parts = []
    if isinstance(rule_counts, dict):
        for kind in sorted(rule_counts):
            suffix = " derived" if kind in derived else ""
            count = rule_counts[kind]
            parts.append(f"{kind}({count} rule{'' if count == 1 else 's'}{suffix})")
    return ", ".join(parts) if parts else "enabled"


def format_session_permission_overlay(session_id: str | None, overlay: dict | None) -> str:
    normalized = normalize_permission_overlay(overlay)
    label = session_id or "(no session)"
    lines = [f"session permission overlay: {label}"]
    if not normalized:
        lines.append("  설정 없음")
        return "\n".join(lines)
    for kind in sorted(normalized):
        lines.append(f"  {kind}:")
        for pattern, action in normalized[kind].items():
            lines.append(f"    {pattern}: {action}")
    return "\n".join(lines)


def format_permission_always(items: list[tuple[str, str]], store_path: Path) -> str:
    lines = [f"persisted always approvals: {len(items)} ({store_path})"]
    if not items:
        lines.append("  등록된 always approval 없음")
        return "\n".join(lines)
    for idx, (kind, subject) in enumerate(items, start=1):
        lines.append(f"  {idx}. {kind}  {subject}")
    return "\n".join(lines)


def permission_always_items_from_store(data: object) -> set[tuple[str, str]]:
    raw_items = data.get("always", []) if isinstance(data, dict) else []
    items: set[tuple[str, str]] = set()
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        subject = item.get("subject")
        if isinstance(kind, str) and isinstance(subject, str):
            items.add((kind, subject))
    return items


def permission_always_store_payload(items: set[tuple[str, str]] | list[tuple[str, str]]) -> dict[str, object]:
    return {
        "always": [
            {"kind": kind, "subject": subject}
            for kind, subject in sorted(items)
        ],
    }


def permission_preview_payload(preview: str | None, max_chars: int = 8_000) -> dict:
    if not preview:
        return {}
    text = str(preview)
    if len(text) <= max_chars:
        return {
            "preview": text,
            "preview_chars": len(text),
            "preview_truncated": False,
        }
    return {
        "preview": text[:max_chars] + "\n...permission preview truncated...",
        "preview_chars": len(text),
        "preview_truncated": True,
    }


def _path_scope_payload(path_scope: dict | None) -> dict[str, object]:
    return {"path_scope": path_scope} if path_scope else {}


def permission_allowed_payload(kind: str, subject: str, mode: str, path_scope: dict | None = None) -> dict[str, object]:
    return {
        "kind": kind,
        "subject": subject,
        "mode": mode,
        **_path_scope_payload(path_scope),
    }


def permission_evaluated_payload(
    kind: str,
    subject: str,
    action: str,
    pattern: str,
    overlay: bool,
    preview_payload: dict | None = None,
    external_policy: str | None = None,
    path_scope: dict | None = None,
) -> dict[str, object]:
    return {
        "kind": kind,
        "subject": subject,
        "action": action,
        "pattern": pattern,
        "overlay": overlay,
        **({"preview_available": True} if preview_payload else {}),
        **({"external_policy": external_policy} if external_policy else {}),
        **_path_scope_payload(path_scope),
    }


def permission_denied_payload(kind: str, subject: str, pattern: str, path_scope: dict | None = None) -> dict[str, object]:
    return {
        "kind": kind,
        "subject": subject,
        "pattern": pattern,
        **_path_scope_payload(path_scope),
    }


def permission_asked_payload(
    kind: str,
    subject: str,
    pattern: str,
    preview_payload: dict | None = None,
    path_scope: dict | None = None,
) -> dict[str, object]:
    return {
        "kind": kind,
        "subject": subject,
        "pattern": pattern,
        **(preview_payload or {}),
        **_path_scope_payload(path_scope),
    }


def permission_replied_payload(kind: str, subject: str, allowed: bool, mode: str) -> dict[str, object]:
    return {
        "kind": kind,
        "subject": subject,
        "allowed": allowed,
        "mode": mode,
    }


def permission_rules_from_raw(raw: object) -> list[tuple[str, str]]:
    if isinstance(raw, dict):
        return [(str(pattern), str(action).lower()) for pattern, action in raw.items()]
    if isinstance(raw, list):
        rules = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            pattern = item.get("pattern", "*")
            action = item.get("action", "allow")
            rules.append((str(pattern), str(action).lower()))
        return rules
    return []


def normalize_permission_overlay(raw: dict | None) -> dict:
    if not isinstance(raw, dict):
        return {}
    normalized: dict[str, dict[str, str]] = {}
    for kind, rules in raw.items():
        parsed = permission_rules_from_raw(rules)
        if parsed:
            normalized[str(kind)] = {str(pattern): str(action).lower() for pattern, action in parsed}
    return normalized


def merge_permission_overlay(base: dict | None, override: dict | None) -> dict | None:
    merged = normalize_permission_overlay(base)
    for kind, rules in normalize_permission_overlay(override).items():
        merged[kind] = rules
    return merged or None


def permission_subject_candidates(kind: str, subject: str, path_permission_kinds: set[str] | None = None) -> set[str]:
    candidates = {subject}
    if kind not in (path_permission_kinds or PATH_PERMISSION_KINDS):
        return candidates
    path = Path(subject)
    try:
        candidates.add(str(path.expanduser()))
    except (OSError, RuntimeError):
        candidates.add(str(path.absolute()))
    try:
        candidates.add(str(path.expanduser().resolve()))
    except (OSError, RuntimeError):
        try:
            candidates.add(str(path.resolve()))
        except (OSError, RuntimeError):
            candidates.add(str(path.absolute()))
    return {candidate for candidate in candidates if candidate}


def permission_rules(
    permissions_config: object,
    kind: str,
    overlay: dict | None = None,
) -> list[tuple[str, str]]:
    permissions = permissions_config if isinstance(permissions_config, dict) else {}
    base_raw = permissions.get(kind, {})
    rules = permission_rules_from_raw(base_raw)
    if overlay:
        overlay_raw = overlay.get(kind)
        overlay_rules = permission_rules_from_raw(overlay_raw)
        if overlay_rules:
            return overlay_rules + rules
    return rules or [("*", "allow")]


def format_permissions(
    permissions_config: object,
    always_count: int,
    store_path: Path,
    workspace_roots: list[str],
    session_overlay_text: str = "",
) -> str:
    permissions = permissions_config if isinstance(permissions_config, dict) else {}
    if not permissions:
        return "권한 정책 없음"
    lines = ["권한 정책:", f"  persisted always approvals: {always_count} ({store_path})"]
    lines.append("  workspace roots:")
    for root in workspace_roots:
        lines.append(f"    - {root}")
    lines.append(f"  externalPaths: {permissions.get('externalPaths', 'allow')}")
    if permissions.get("defaultMode"):
        lines.append(f"  defaultMode: {permissions['defaultMode']}")
    for kind in sorted(permissions):
        if kind in {"externalPaths", "defaultMode"}:
            continue
        lines.append(f"  {kind}:")
        for pattern, action in permission_rules(permissions, str(kind)):
            lines.append(f"    {pattern}: {action}")
    if session_overlay_text:
        lines.append("")
        lines.append(session_overlay_text)
    return "\n".join(lines)


def bash_permission_match(pattern: str, command: str) -> bool:
    if fnmatch.fnmatch(command, pattern):
        return True
    if pattern.strip() == "*":
        return True
    try:
        pattern_parts = shlex.split(pattern)
        command_parts = shlex.split(command)
    except ValueError:
        return False
    if pattern_parts and pattern_parts[-1].startswith("argc"):
        argc_rule = pattern_parts[-1][len("argc"):]
        operator = "="
        expected_text = argc_rule
        for candidate_operator in (">=", "<=", "="):
            if argc_rule.startswith(candidate_operator):
                operator = candidate_operator
                expected_text = argc_rule[len(candidate_operator):]
                break
        if not expected_text.isdigit():
            return False
        expected_argc = int(expected_text)
        fixed_pattern = pattern_parts[:-1]
        if len(fixed_pattern) > len(command_parts):
            return False
        remaining_argc = len(command_parts) - len(fixed_pattern)
        if operator == "=" and remaining_argc != expected_argc:
            return False
        if operator == ">=" and remaining_argc < expected_argc:
            return False
        if operator == "<=" and remaining_argc > expected_argc:
            return False
        return all(
            fnmatch.fnmatch(command_part, pattern_part)
            for pattern_part, command_part in zip(
                fixed_pattern,
                command_parts[:len(fixed_pattern)],
                strict=True,
            )
        )
    if not pattern_parts or len(pattern_parts) > len(command_parts):
        return False
    if pattern_parts[-1] == "*":
        fixed_pattern = pattern_parts[:-1]
        fixed_command = command_parts[:len(fixed_pattern)]
    elif len(pattern_parts) == len(command_parts):
        fixed_pattern = pattern_parts
        fixed_command = command_parts
    else:
        return False
    return all(
        fnmatch.fnmatch(command_part, pattern_part)
        for pattern_part, command_part in zip(fixed_pattern, fixed_command, strict=True)
    )


def permission_match(kind: str, pattern: str, subject: str) -> bool:
    if kind == "bash":
        return bash_permission_match(pattern, subject)
    subject_path = Path(subject)
    candidates = {subject, subject_path.name}
    try:
        candidates.add(str(subject_path.resolve()))
    except (OSError, RuntimeError):
        candidates.add(str(subject_path.absolute()))
    return any(fnmatch.fnmatch(candidate, pattern) for candidate in candidates)


def evaluate_permission_from_config(
    permissions_config: object,
    kind: str,
    subject: str,
    overlay: dict | None = None,
) -> tuple[str, str]:
    active_overlay = normalize_permission_overlay(overlay) or None
    for pattern, action in permission_rules(permissions_config, kind, active_overlay):
        if permission_match(kind, pattern, subject):
            if action in {"allow", "ask", "deny"}:
                return action, pattern
    return "allow", "*"
