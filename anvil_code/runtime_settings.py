"""Runtime path and model selection for Anvil Code entry points."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class RuntimePaths:
    root: Path
    sessions: Path
    events: Path
    snapshots: Path
    config: Path
    permissions: Path

    @classmethod
    def from_home(cls, app_dir_name: str, home: Path | None = None) -> "RuntimePaths":
        root = (home or Path.home()) / app_dir_name
        return cls(
            root=root,
            sessions=root / "sessions",
            events=root / "events",
            snapshots=root / "snapshots",
            config=root / "config.jsonc",
            permissions=root / "permissions.json",
        )


def resolve_runtime_model(
    config: Mapping[str, object],
    default_model: str,
    cli_override: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Same order as Claude Code: the --model flag, then the environment, then the settings file.

    (A model picked with /model during a session comes before all of these.)
    """
    env = os.environ if environ is None else environ
    return str(
        cli_override
        or env.get("ANVIL_CODE_MODEL_OVERRIDE")
        or env.get("OPENAI_MODEL")
        or config.get("model")
        or default_model
    )
