"""Start-up environment: env files, models and their servers, API clients, runtime paths."""
from __future__ import annotations
from anvil_code.platform_shell import command_for_shell

import os
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from anvil_code.cli_ui import (
    format_cli_dependency_missing,
    format_cli_env_missing,
    format_cli_error,
)
from anvil_code.env_loader import (
    effective_api_key,
    load_env_file,
    load_startup_env_files,
    redact_env_secrets,
    should_load_env_value,
)
from anvil_code.identity import (
    APP_DIR_NAME as PACKAGE_APP_DIR_NAME,
    APP_NAME as PACKAGE_APP_NAME,
    DEFAULT_MODEL,
)
from anvil_code.provider import (
    classify_provider_error,
)
from anvil_code.runtime_settings import RuntimePaths
from anvil_code.task_manager import TaskNotificationQueue, TaskRegistry


try:
    from openai import OpenAI, Timeout as ProviderTimeout
except ImportError:
    print(format_cli_dependency_missing("openai", "pip install openai"))
    sys.exit(1)


# The entry script at the project root; .env files and bin/ sit beside it.
ENTRY_FILE = Path(__file__).resolve().parents[2] / "assistant.py"


def _load_env(path: str = ".env") -> None:
    load_env_file(path)


def _load_startup_env_files() -> None:
    load_startup_env_files(
        executable=sys.executable,
        source_file=str(ENTRY_FILE),
        frozen=bool(getattr(sys, "frozen", False)),
        skip_project_env=bool(os.environ.get("ANVIL_CODE_SKIP_PROJECT_ENV")),
        load_env=_load_env,
    )


_load_startup_env_files()

# ── 환경 설정 ─────────────────────────────────────────────────────────────────

API_KEY = os.environ.get("OPENAI_API_KEY")
BASE_URL = os.environ.get("OPENAI_BASE_URL")


_MODEL_SLOT_RE = re.compile(r"^OPENAI_MODEL_(\d+)$")


def configured_model_profiles(environ: dict | None = None) -> list[dict[str, str]]:
    """The models set up in the environment, in order, each with the server it lives on.

    Numbered entries describe one model each and may name their own server:
        OPENAI_MODEL_1=qwen-3.6-35b
        OPENAI_MODEL_1_BASE_URL=http://host-a/v1     (optional)
        OPENAI_MODEL_1_API_KEY=...                   (optional)
    A numbered entry without its own address or key uses OPENAI_BASE_URL and
    OPENAI_API_KEY. OPENAI_MODELS=a,b adds more models on that shared server.
    """
    env = os.environ if environ is None else environ
    profiles: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(name: str, base_url: str = "", api_key: str = "", source: str = "") -> None:
        name = name.strip().strip("'\"")
        if not name or len(name) > 200 or name in seen:
            return
        seen.add(name)
        profiles.append({"name": name, "base_url": base_url.strip(), "api_key": api_key.strip(), "source": source})

    slots = sorted((int(match.group(1)), key) for key in env if (match := _MODEL_SLOT_RE.match(str(key))))
    for _number, key in slots:
        api_key = str(env.get(f"{key}_API_KEY") or "")
        if not should_load_env_value(f"{key}_API_KEY", api_key):
            api_key = ""
        add(str(env.get(key) or ""), str(env.get(f"{key}_BASE_URL") or ""), api_key, key)
    for part in re.split(r"[,;\n]", str(env.get("OPENAI_MODELS") or "")):
        add(part, source="OPENAI_MODELS")
    return profiles


def model_profile(model: str | None) -> dict[str, str] | None:
    if not model:
        return None
    return next((profile for profile in configured_model_profiles() if profile["name"] == model), None)


def model_base_url(model: str | None) -> str | None:
    """The server a model is called on: its own address when it has one, else the shared one."""
    profile = model_profile(model)
    return (profile or {}).get("base_url") or BASE_URL


# Used when neither --model, OPENAI_MODEL nor the settings file names a model:
# the first of OPENAI_MODELS, else the built-in default.
MODEL = os.environ.get("OPENAI_MODEL") or next((profile["name"] for profile in configured_model_profiles(os.environ)), "") or DEFAULT_MODEL
# The model the running session uses: the start-up model until /model picks another.
# Child agents, compaction and judges that name no model of their own follow it.
ACTIVE_MODEL = MODEL


def set_active_model(model: str) -> None:
    global ACTIVE_MODEL
    ACTIVE_MODEL = model or MODEL

APP_NAME = PACKAGE_APP_NAME
TUI_APP_NAME = APP_NAME
APP_DIR_NAME = PACKAGE_APP_DIR_NAME
RUNTIME_PATHS = RuntimePaths.from_home(APP_DIR_NAME)
SESSION_DIR = RUNTIME_PATHS.sessions
EVENT_DIR = RUNTIME_PATHS.events
SNAPSHOT_DIR = RUNTIME_PATHS.snapshots
TASK_LOG_DIR = RUNTIME_PATHS.root / "tasks"
CONFIG_PATH = RUNTIME_PATHS.config
PERMISSION_STORE_PATH = RUNTIME_PATHS.permissions
WORKSPACE_EXTENSION_DIR = APP_DIR_NAME
TASK_NOTIFICATION_QUEUE = TaskNotificationQueue()
TASK_REGISTRY = TaskRegistry(Path.home() / APP_DIR_NAME, TASK_NOTIFICATION_QUEUE)
PROCESS_STARTED_AT = datetime.now(timezone.utc).isoformat()
SESSION_INDEX_LOCK = threading.Lock()
# 0 = no fixed limit, as in Claude Code: a turn runs until the model answers
# without calling a tool. A count says nothing about whether the task is done.
# What ends a turn early is the user (Esc) or a limit someone set on purpose
# (--max-turns, an agent/command definition, config agent.maxToolRounds); long
# turns stay within the context window through auto-compaction.
MAX_TOOL_ROUNDS = 0
# A call repeated with the same result gets a reminder, never a forced stop.
TOOL_REPEAT_WINDOW = 12
TOOL_REPEAT_NUDGE_AT = 3
MAX_TOOL_OUTPUT_CHARS = 30_000
DEFAULT_BASH_TIMEOUT = 120
DEFAULT_FILE_LOCK_TIMEOUT = 5.0

INITIAL_API_KEY = effective_api_key(API_KEY)
DEFAULT_CONNECT_TIMEOUT_SECONDS = 15
DEFAULT_FIRST_TOKEN_TIMEOUT_SECONDS = 180
DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS = 90
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600


def new_openai_client(api_key: str, base_url: str | None = None):
    # Retries and waiting limits are decided in chat_completion_create, where
    # they are visible to the user and can be interrupted. The SDK's own
    # silent retries would multiply every wait.
    return OpenAI(
        api_key=api_key,
        max_retries=0,
        timeout=ProviderTimeout(DEFAULT_REQUEST_TIMEOUT_SECONDS, connect=DEFAULT_CONNECT_TIMEOUT_SECONDS),
        **({"base_url": base_url or BASE_URL} if (base_url or BASE_URL) else {}),
    )


_MODEL_CLIENTS: dict[tuple[str, str], object] = {}


client = new_openai_client(INITIAL_API_KEY) if INITIAL_API_KEY else None


def openai_client(model: str | None = None):
    """The client for a request. A model set up with its own server or key gets its own client."""
    global client
    profile = model_profile(model) if model else None
    if profile and (profile["base_url"] or profile["api_key"]):
        # A server of its own may need no key at all; the SDK still wants a value.
        api_key = profile["api_key"] or effective_api_key(API_KEY) or "not-needed"
        cache_key = (profile["base_url"] or BASE_URL or "", api_key)
        if cache_key not in _MODEL_CLIENTS:
            _MODEL_CLIENTS[cache_key] = new_openai_client(api_key, profile["base_url"] or None)
        return _MODEL_CLIENTS[cache_key]
    if client is not None:
        return client
    api_key = effective_api_key(API_KEY)
    if not api_key:
        raise RuntimeError(format_cli_env_missing("OPENAI_API_KEY", ".env.local 파일 또는 환경변수로 설정하세요."))
    client = new_openai_client(api_key)
    return client


def provider_error_hint(error: object) -> str:
    """What the person can do about a failed model request, in one line."""
    if not isinstance(error, Exception):
        return ""
    try:
        info = classify_provider_error(error)
    except Exception:
        return ""
    status = info.get("status")
    category = str(info.get("category") or "")
    model = ACTIVE_MODEL
    endpoint = model_base_url(model) or "(기본 주소)"
    if category == "context_overflow":
        return "대화가 모델의 컨텍스트 한도를 넘었습니다. /compact-now 로 압축한 뒤 다시 시도하세요."
    if status == 404:
        return (
            f"모델 '{model}' 또는 주소 {endpoint} 를 서버에서 찾지 못했습니다. "
            "OPENAI_MODEL과 OPENAI_BASE_URL(끝이 /v1 인지)을 확인하세요. /model 로 현재 설정을 볼 수 있습니다."
        )
    if status in (401, 403):
        return "인증에 실패했습니다. OPENAI_API_KEY가 이 서버에서 유효한지, 해당 모델 사용 권한이 있는지 확인하세요."
    if status == 400:
        return "서버가 요청 형식을 거절했습니다. provider.requestOptions에 이 서버가 지원하지 않는 옵션이 없는지 확인하세요."
    if category == "rate_limit":
        return "요청 한도에 걸렸습니다. 잠시 뒤 다시 시도하세요."
    if category == "timeout":
        return "서버 응답이 시간 안에 오지 않았습니다. 서버 상태를 확인한 뒤 다시 시도하세요."
    if category == "connection":
        return f"모델 서버 {endpoint} 에 연결하지 못했습니다. 주소와 네트워크(사내망, 프록시)를 확인하세요."
    if category in {"server_error", "overloaded", "unavailable"}:
        return "모델 서버 쪽 오류입니다. 잠시 뒤 다시 시도하세요."
    return ""


def format_repl_error(error: object) -> str:
    text = format_cli_error(error)
    hint = provider_error_hint(error)
    if hint:
        text = f"{text}\n{hint}"
    return redact_env_secrets(text)


def qa_eval_command() -> str:
    """How to start the QnA evaluator from a shell, wherever this program is installed."""
    if getattr(sys, "frozen", False):
        return f"{command_for_shell(sys.executable)} qa-eval"
    launcher = ENTRY_FILE.parent / "bin" / "anvil"
    quoted = command_for_shell(str(launcher))
    return f"{command_for_shell(sys.executable)} {quoted.removeprefix('& ')} qa-eval"
