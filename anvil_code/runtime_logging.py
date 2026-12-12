"""Low-noise diagnostic logging for background runtime failures."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from collections.abc import Callable
from pathlib import Path


LOGGER_NAME = "anvil_code"
logger = logging.getLogger(LOGGER_NAME)
logger.addHandler(logging.NullHandler())


def configure_runtime_logging(log_path: Path, level: int = logging.INFO) -> None:
    """Configure one bounded file handler without duplicating handlers."""
    resolved = log_path.expanduser().resolve()
    for handler in logger.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == resolved:
            return
    resolved.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        resolved,
        maxBytes=2 * 1024 * 1024,
        backupCount=2,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level)


def run_cleanup(callback: Callable[[], None], label: str) -> bool:
    """Run best-effort cleanup while preserving a diagnostic traceback."""
    try:
        callback()
    except Exception:
        logger.debug("Cleanup failed: %s", label, exc_info=True)
        return False
    return True
