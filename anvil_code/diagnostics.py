"""Diagnostics display helpers."""
from __future__ import annotations




def diagnostics_severity_counts(diagnostics: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in diagnostics:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity") or "info")
        counts[severity] = counts.get(severity, 0) + 1
    return counts


def diagnostics_completed_payload(target: str, diagnostics: list[dict]) -> dict[str, object]:
    return {
        "target": target,
        "count": len(diagnostics),
        "severity_counts": diagnostics_severity_counts(diagnostics),
        "diagnostics": diagnostics,
    }


def format_diagnostics(diagnostics: list[dict]) -> str:
    if not diagnostics:
        return ""
    lines = ["Diagnostics:"]
    for item in diagnostics:
        severity = str(item.get("severity") or "info")
        tool = str(item.get("tool") or "diagnostics")
        message = str(item.get("message") or "").strip()
        lines.append(f"  - [{severity}] {tool}: {message}")
    return "\n".join(lines)


