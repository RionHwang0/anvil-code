"""Scoring with the ragas package, run in a separate Python.

ragas brings some ninety packages with it, so this program does not carry
it. A Python that has ragas installed runs ``ragas_bridge.py``; rows go in as
a file and scores come back as a file.

The judging prompts are Korean by default: ``ragas_prompts_ko.json`` holds a
translation of every prompt ragas sends, and the bridge swaps them in.

Which Python: QA_EVAL_RAGAS_PYTHON, else ``ragas.python`` in config.json, else
the Python running this program (when it is not the packaged executable),
else ``python3`` / ``python`` on PATH.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PYTHON_ENV = "QA_EVAL_RAGAS_PYTHON"
INPUT_FILE = "ragas-input.jsonl"
SCORES_FILE = "ragas-scores.jsonl"
MODES = ("json", "md_json", "tools", "json_schema")
LANGUAGES = ("korean", "english")
CHECK_TIMEOUT_SECONDS = 180
INSTALL_HINT = (
    "ragas가 설치된 파이썬이 필요합니다. 예: python -m venv ragas-env && ragas-env/bin/pip install ragas  "
    f"그다음 환경 변수 {PYTHON_ENV} 또는 config.json 의 ragas.python 에 그 파이썬 경로를 적으세요. "
    "ragas를 쓸 수 없는 곳에서는 --engine builtin 으로 같은 네 지표를 이 프로그램이 채점합니다(수치는 ragas와 조금 다름)."
)


class RagasError(Exception):
    pass


def bridge_path() -> Path:
    return Path(__file__).with_name("ragas_bridge.py")


def find_python(config: dict | None = None, environ=None) -> str:
    source = os.environ if environ is None else environ
    settings = (config or {}).get("ragas") or {}
    chosen = str(source.get(PYTHON_ENV) or settings.get("python") or "").strip()
    if chosen:
        return os.path.expanduser(chosen)
    if not getattr(sys, "frozen", False):
        return sys.executable
    # Windows ships placeholders under WindowsApps that open the Store instead of running Python,
    # so those folders are left out of the search.
    folders = [folder for folder in str(source.get("PATH") or "").split(os.pathsep)
               if folder and "windowsapps" not in folder.lower()]
    for name in ("python3", "python"):
        found = shutil.which(name, path=os.pathsep.join(folders))
        if found:
            return found
    return ""


def _child_environment(extra: dict[str, str]) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    # The packaged executable points Python at its own bundled files; another Python must not inherit that.
    for name in ("PYTHONHOME", "PYTHONPATH"):
        environment.pop(name, None)
    environment.update({key: value for key, value in extra.items() if value})
    return environment


def check(python: str, language: str = "korean") -> dict:
    """What the chosen Python says about its ragas: {"ok", "ragas", "python", "prompt_problems"} or raises RagasError."""
    if not python:
        raise RagasError("파이썬을 찾지 못했습니다. " + INSTALL_HINT)
    bridge = bridge_path()
    if not bridge.is_file():
        raise RagasError(f"ragas 연결 스크립트가 없습니다: {bridge}")
    # Output goes to a file, not a pipe: a pipe kept open by something the child started
    # would make this wait even after the time limit stopped the child.
    with tempfile.TemporaryDirectory() as folder:
        printed = Path(folder) / "check.txt"
        try:
            with printed.open("wb") as handle:
                done = subprocess.run([python, str(bridge), "--check"], stdin=subprocess.DEVNULL, stdout=handle,
                                      stderr=subprocess.STDOUT, timeout=CHECK_TIMEOUT_SECONDS, check=False,
                                      env=_child_environment({"QA_RAGAS_LANGUAGE": language}))
        except subprocess.TimeoutExpired as error:
            raise RagasError(f"파이썬이 {CHECK_TIMEOUT_SECONDS}초 안에 답하지 않았습니다 ({python}). " + INSTALL_HINT) from error
        except (OSError, subprocess.SubprocessError) as error:
            raise RagasError(f"파이썬을 실행하지 못했습니다 ({python}): {error}") from error
        output = printed.read_text(encoding="utf-8", errors="replace")
    reply: dict = {}
    for line in reversed(output.splitlines()):
        try:
            reply = json.loads(line)
            break
        except ValueError:
            continue
    if not reply.get("ok"):
        detail = reply.get("error") or output.strip()[-300:] or f"종료 코드 {done.returncode}"
        raise RagasError(f"이 파이썬에서 ragas를 쓸 수 없습니다 ({python}): {detail}\n" + INSTALL_HINT)
    return reply


def read_scores(path: Path) -> dict[str, dict[str, dict]]:
    """{question id: {metric: record}}; a later line for the same pair replaces the earlier one."""
    scores: dict[str, dict[str, dict]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue  # a line cut short when a run was stopped
            scores.setdefault(str(record.get("id")), {})[str(record.get("metric"))] = record
    return scores


def make_scorer(python: str, out_dir: Path, connection: dict, *, mode: str = "json", language: str = "korean",
                parallel: int = 4, note=None):
    """A function that scores rows: ``scorer(jobs) -> {id: {metric: record}}``.

    ``jobs`` are rows with a ``metrics`` list. Pairs already scored in this
    result folder are not asked again, so a stopped run continues.
    """
    scores_path = out_dir / SCORES_FILE
    input_path = out_dir / INPUT_FILE

    def scorer(jobs: list[dict]) -> dict[str, dict[str, dict]]:
        known = read_scores(scores_path)
        todo = []
        for job in jobs:
            have = known.get(job["id"], {})
            names = [name for name in job["metrics"] if have.get(name, {}).get("score") is None]
            if names:
                todo.append({"id": job["id"], "question": job["question"], "answer": job.get("answer", ""),
                             "contexts": job.get("contexts") or [], "ground_truth": job.get("ground_truth", ""),
                             "metrics": names})
        if not todo:
            return known
        out_dir.mkdir(parents=True, exist_ok=True)
        input_path.write_text("".join(json.dumps(job, ensure_ascii=False) + "\n" for job in todo), encoding="utf-8")
        if note:
            note(f"ragas로 {len(todo)}건을 채점합니다 ({sum(len(job['metrics']) for job in todo)}개 점수, 파이썬: {python}).")
        environment = _child_environment({
            "QA_RAGAS_BASE_URL": str(connection.get("base_url") or ""),
            "QA_RAGAS_API_KEY": str(connection.get("api_key") or ""),
            "QA_RAGAS_MODEL": str(connection.get("model") or ""),
            "QA_RAGAS_MODE": mode,
            "QA_RAGAS_LANGUAGE": language,
            "QA_RAGAS_OPTIONS": json.dumps(connection.get("options") or {}, ensure_ascii=False),
        })
        if connection.get("no_embedding"):
            environment.pop("EMBEDDING_BASE_URL", None)
        try:
            # The bridge reports each finished score on stderr, which is passed straight through.
            done = subprocess.run([python, str(bridge_path()), "--input", str(input_path), "--output", str(scores_path),
                                   "--parallel", str(max(1, parallel))],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=environment, check=False)
        except OSError as error:
            raise RagasError(f"ragas 채점을 시작하지 못했습니다: {error}") from error
        if done.returncode != 0 and note:
            note(f"ragas 채점이 중간에 멈췄습니다 (종료 코드 {done.returncode}). 받은 점수까지만 반영합니다.")
        return read_scores(scores_path)

    return scorer
