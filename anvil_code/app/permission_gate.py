"""Permission rules, stored approvals and the approval check itself."""
from __future__ import annotations
import re

import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar

from anvil_code.cli_ui import (
    format_cli_permission_noninteractive_denied,
    format_cli_permission_policy_denied,
    format_cli_permission_preview_label,
    format_cli_permission_prompt,
    format_cli_permission_request,
    format_cli_permission_request_denied,
)
from anvil_code.runtime_logging import logger
from anvil_code.atomic_io import atomic_write_json
from anvil_code.tools.bash_analysis import (
    bash_command_is_read_only,
    bash_prefix_rule_matches,
)
from anvil_code.tools.common import PermissionDeniedText, UserRefusedText
from anvil_code.tools.permissions import (
    PATH_PERMISSION_KINDS,
    evaluate_permission_from_config,
    permission_always_items_from_store,
    permission_always_store_payload,
    permission_allowed_payload,
    permission_asked_payload,
    permission_denied_payload,
    permission_evaluated_payload,
    format_permission_always as package_format_permission_always,
    format_permissions as package_format_permissions,
    format_session_permission_overlay as package_format_session_permission_overlay,
    normalize_permission_overlay,
    permission_preview_payload,
    permission_replied_payload,
    permission_overlay_summary as package_permission_overlay_summary,
    permission_subject_candidates,
)
from anvil_code import repl_modes
from anvil_code.app import (
    runtime_env,
    session_store,
    config_store,
    path_rules,
)


# ── 권한 평가 ─────────────────────────────────────────────────────────────────

PERMISSION_ALWAYS: set[tuple[str, str]] = set()
PERMISSION_ALWAYS_LOADED = False
_PATH_PERMISSION_KINDS = PATH_PERMISSION_KINDS
PERMISSION_OVERLAY: ContextVar[dict | None] = ContextVar("permission_overlay", default=None)
PERMISSION_REQUESTER: ContextVar[object | None] = ContextVar("permission_requester", default=None)


@contextmanager
def permission_requester_context(requester):
    token = PERMISSION_REQUESTER.set(requester)
    try:
        yield
    finally:
        PERMISSION_REQUESTER.reset(token)
_SESSION_PERMISSION_OVERLAYS: dict[str, dict] = {}


def get_session_permission_overlay(session_id: str | None) -> dict | None:
    if not session_id:
        return None
    overlay = _SESSION_PERMISSION_OVERLAYS.get(session_id)
    return normalize_permission_overlay(overlay) or None


def format_session_permission_overlay(session_id: str | None) -> str:
    overlay = get_session_permission_overlay(session_id)
    return package_format_session_permission_overlay(session_id, overlay)


def permission_overlay_summary(overlay: dict | None, derived_kinds: list[str] | None = None) -> dict[str, object]:
    return package_permission_overlay_summary(
        overlay,
        derived_kinds,
        normalize=normalize_permission_overlay,
    )


def _active_permission_overlay(session_id: str | None = None, overlay: dict | None = None) -> dict | None:
    if overlay is not None:
        return normalize_permission_overlay(overlay) or None
    context_overlay = PERMISSION_OVERLAY.get()
    if context_overlay is not None:
        return normalize_permission_overlay(context_overlay) or None
    return get_session_permission_overlay(session_id)


def load_permission_always() -> set[tuple[str, str]]:
    if not runtime_env.PERMISSION_STORE_PATH.exists():
        return set()
    try:
        data = json.loads(runtime_env.PERMISSION_STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return set()
    return permission_always_items_from_store(data)


def _save_permission_always() -> None:
    try:
        atomic_write_json(
            runtime_env.PERMISSION_STORE_PATH,
            permission_always_store_payload(PERMISSION_ALWAYS),
            mode=0o600,
        )
    except Exception:
        logger.warning("Failed to save permission rules", exc_info=True)


def _ensure_permission_always_loaded() -> None:
    global PERMISSION_ALWAYS_LOADED
    if PERMISSION_ALWAYS_LOADED:
        return
    PERMISSION_ALWAYS.update(load_permission_always())
    PERMISSION_ALWAYS_LOADED = True


def _permission_subject_candidates(kind: str, subject: str) -> set[str]:
    return permission_subject_candidates(kind, subject, _PATH_PERMISSION_KINDS)


def remember_permission_always(kind: str, subject: str) -> None:
    _ensure_permission_always_loaded()
    if kind == "bash":
        primary_subject = subject.strip()  # this exact command line
    else:
        primary_subject = sorted(_permission_subject_candidates(kind, subject), key=len)[-1]
    PERMISSION_ALWAYS.add((kind, primary_subject))
    _save_permission_always()


def list_permission_always() -> list[tuple[str, str]]:
    _ensure_permission_always_loaded()
    return sorted(PERMISSION_ALWAYS)


def format_permission_always() -> str:
    items = list_permission_always()
    return package_format_permission_always(items, runtime_env.PERMISSION_STORE_PATH)


PERMISSION_ALWAYS_PREFIX = "always:"


def remember_permission_rule(kind: str, rule: str) -> None:
    """Store a standing approval for a class of commands, e.g. ``pytest *``."""
    _ensure_permission_always_loaded()
    PERMISSION_ALWAYS.add((kind, rule))
    _save_permission_always()


def _has_permission_always(kind: str, subject: str) -> bool:
    if kind == "bash":
        # A shell rule covers one plain command. Chained or redirected command
        # lines are matched only as a whole, so "pytest *" never approves
        # "pytest; rm -rf build".
        exact = subject.strip()
        for stored_kind, stored in PERMISSION_ALWAYS:
            if stored_kind != "bash":
                continue
            if stored == exact or bash_prefix_rule_matches(stored, subject):
                return True
        return False
    candidates = _permission_subject_candidates(kind, subject)
    return any((kind, candidate) in PERMISSION_ALWAYS for candidate in candidates)


def evaluate_permission(kind: str, subject: str, overlay: dict | None = None) -> tuple[str, str]:
    active_overlay = _active_permission_overlay(overlay=overlay)
    return evaluate_permission_from_config(
        config_store.load_config().get("permissions", {}),
        kind,
        subject,
        active_overlay,
    )


def _prompt_permission(kind: str, subject: str, pattern: str, preview: str | None = None) -> tuple[bool, str]:
    requester = PERMISSION_REQUESTER.get()
    if requester:
        return requester(kind, subject, pattern, preview)
    if repl_modes.screen_turn_active():
        return False, "tui_unattended"
    if not sys.stdin.isatty():
        return False, format_cli_permission_noninteractive_denied()
    print("\n" + format_cli_permission_request(kind, subject, pattern))
    if preview:
        print("\n" + format_cli_permission_preview_label())
        print(permission_preview_payload(preview).get("preview", preview))
    answer = input(format_cli_permission_prompt()).strip().lower()
    if answer in {"a", "always"}:
        remember_permission_always(kind, subject)
        return True, "always"
    if answer in {"y", "yes", "once"}:
        return True, "once"
    return False, "denied"


def check_permission(
    kind: str,
    subject: str,
    session_id: str | None = None,
    overlay: dict | None = None,
    preview: str | None = None,
) -> str | None:
    _ensure_permission_always_loaded()
    path_scope = path_rules._path_permission_scope(subject) if kind in _PATH_PERMISSION_KINDS else None
    person_only = kind == "bash" and is_person_only_command(subject)
    if not person_only and _has_permission_always(kind, subject):
        if session_id:
            session_store.log_event(session_id, "permission.allowed", permission_allowed_payload(kind, subject, "always", path_scope))
        return None

    active_overlay = _active_permission_overlay(session_id=session_id, overlay=overlay)
    action, pattern = evaluate_permission(kind, subject, active_overlay)
    if person_only and action != "deny":
        # No standing rule or mode stands in for the person here.
        action, pattern = "ask", PERSON_ONLY_PATTERN
    external_policy = None
    if (
        path_scope
        and path_scope.get("external")
        and action == "allow"
    ):
        external_policy = str(
            config_store.load_config().get("permissions", {}).get("externalPaths", "allow")
        ).strip().lower()
        if external_policy in {"ask", "deny"}:
            action = external_policy
            pattern = "externalPaths"
    if session_id:
        preview_payload = permission_preview_payload(preview)
        session_store.log_event(
            session_id,
            "permission.evaluated",
            permission_evaluated_payload(
                kind,
                subject,
                action,
                pattern,
                bool(active_overlay),
                preview_payload,
                external_policy,
                path_scope,
            ),
        )

    if action == "ask" and kind == "bash" and pattern.strip() == "*" and bash_command_is_read_only(subject):
        # The blanket "ask before shell commands" rule does not apply to
        # commands that only inspect state. Specific ask and deny rules do.
        if session_id:
            session_store.log_event(session_id, "permission.allowed", permission_allowed_payload(kind, subject, "read_only", path_scope))
        return None
    if action == "allow":
        return None
    if action == "deny":
        if session_id:
            session_store.log_event(session_id, "permission.denied", permission_denied_payload(kind, subject, pattern, path_scope))
        return PermissionDeniedText(format_cli_permission_policy_denied(kind, subject, pattern))

    if session_id:
        permission_payload = permission_asked_payload(
            kind,
            subject,
            pattern,
            permission_preview_payload(preview),
            path_scope,
        )
        session_store.log_event(session_id, "permission.asked", permission_payload)
    allowed, mode = _prompt_permission(kind, subject, pattern, preview)
    if session_id:
        reply_payload = permission_replied_payload(kind, subject, allowed, mode)
        session_store.log_event(session_id, "permission.replied", reply_payload)
    if allowed:
        if person_only:
            return None
        if mode == "always":
            remember_permission_always(kind, subject)
        elif mode.startswith(PERMISSION_ALWAYS_PREFIX):
            remember_permission_rule(kind, mode[len(PERMISSION_ALWAYS_PREFIX):])
        return None
    if person_only:
        return PermissionDeniedText(
            "평가 문항의 승인은 사람이 내용을 확인하고 직접 해야 합니다. 이 명령을 다시 시도하지 말고, "
            "어떤 문항이 검토를 기다리는지 사용자에게 알려 주세요."
        )
    if mode == "tui_unattended":
        return PermissionDeniedText(
            f"권한 승인이 필요하지만 TUI에서는 대화형 터미널 입력을 사용할 수 없습니다: "
            f"{kind} {subject} (rule: {pattern}). /permissions 또는 설정에서 허용 규칙을 추가한 뒤 다시 실행하세요."
        )
    if mode != "denied":
        # Nobody was there to answer (a run without a terminal): the model is told and carries on.
        return PermissionDeniedText(format_cli_permission_request_denied(kind, subject))
    return UserRefusedText(format_cli_permission_request_denied(kind, subject))


def format_permissions(session_id: str | None = None) -> str:
    _ensure_permission_always_loaded()
    permissions = config_store.load_config().get("permissions", {})
    session_overlay_text = format_session_permission_overlay(session_id) if session_id else ""
    return package_format_permissions(
        permissions,
        len(PERMISSION_ALWAYS),
        runtime_env.PERMISSION_STORE_PATH,
        path_rules._workspace_roots(),
        session_overlay_text,
    )


PERSON_ONLY_PATTERN = "사람이 직접 확인해야 하는 동작"


_PERSON_ONLY_COMMAND_RE = re.compile(
    r"qa-eval\b[^|;&]*\bdataset\s+(approve|restore)\b|ANVIL_CODE_AGENT_SHELL"
)


def is_person_only_command(command: str) -> bool:
    """Shell commands that record a person's sign-off, such as approving
    evaluation questions. They are never run without that person seeing them."""
    return bool(_PERSON_ONLY_COMMAND_RE.search(command))
