"""The evaluation workspace: managed question sets, service goals, run history.

    qa-eval/
      config.json                 services to call and the goals to hold them to
      datasets/<name>.jsonl       one question per line (plain text, friendly to git)
      datasets/<name>.changes.jsonl   who-did-what log of the question set
      runs/<label>-<time>/        results of each evaluation
      history.jsonl               one line per evaluation, for trends
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

from anvil_code.qa_eval.dataset import DatasetError, load_dataset, parse_must_include, parse_names

HOME_ENV = "QA_EVAL_HOME"
DEFAULT_HOME = "qa-eval"
STATUSES = ("active", "draft", "retired")
STATUS_LABELS = {"active": "사용 중", "draft": "검토 전", "retired": "제외"}
ROW_FIELDS = ("id", "question", "ground_truth", "category", "must_include", "reference_docs", "answerable",
              "status", "source", "note", "updated")
VERSION_FIELDS = ("id", "question", "ground_truth", "must_include", "answerable")
NAME_RE = re.compile(r"[A-Za-z0-9가-힣][A-Za-z0-9가-힣_.\-]*")

DEFAULT_CONFIG = {
    "services": {
        "new": {
            "type": "http",
            "url": "http://localhost:8000/api/ask",
            "method": "POST",
            "headers": {"Authorization": "Bearer ${QNA_API_TOKEN}"},
            "body": {"question": "{question}"},
            "answer": "answer",
            "contexts": "sources[*].text",
            "contextIds": "sources[*].doc_id",
            "measures": {"tokens": "usage.total_tokens"},
            "timeoutSeconds": 120,
        }
    },
    # ragas: scored by the ragas package (the default since 2026-12-11: the four measures are ragas's own).
    # builtin: scored by this program, for where no Python with ragas is at hand. both: side by side.
    "engine": "ragas",
    "ragas": {"python": "", "language": "korean"},
    "goals": {
        # search: Context Recall, Context Precision
        "ragas_context_recall": {"min": 0.8},
        "ragas_context_precision": {"min": 0.8},
        # answer: Faithfulness, Factual Correctness by recall (what the answer adds is not marked down)
        "ragas_faithfulness": {"min": 0.9},
        "ragas_factual_recall": {"min": 0.8},
    },
}


def home_dir(explicit: str = "") -> Path:
    return Path(explicit or os.environ.get(HOME_ENV) or DEFAULT_HOME)


def today() -> str:
    return time.strftime("%Y-%m-%d")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_config(home: Path) -> dict:
    path = home / "config.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise DatasetError(f"{path} 가 올바른 JSON이 아닙니다: {error}") from error
    return data if isinstance(data, dict) else {}


def init_home(home: Path) -> list[Path]:
    written = []
    (home / "datasets").mkdir(parents=True, exist_ok=True)
    (home / "runs").mkdir(exist_ok=True)
    config = home / "config.json"
    if not config.exists():
        config.write_text(json.dumps(DEFAULT_CONFIG, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(config)
    return written


# ----- question sets -------------------------------------------------------

def dataset_path(home: Path, name: str) -> Path:
    if not NAME_RE.fullmatch(name):
        raise DatasetError(f"질문지 이름으로 쓸 수 없습니다: {name} (글자, 숫자, - _ . 만)")
    return home / "datasets" / f"{name}.jsonl"


def list_datasets(home: Path) -> list[str]:
    folder = home / "datasets"
    if not folder.is_dir():
        return []
    return sorted(path.stem for path in folder.glob("*.jsonl") if not path.name.endswith(".changes.jsonl"))


def _clean_row(raw: dict) -> dict:
    status = str(raw.get("status") or "active").strip().lower()
    return {
        "id": str(raw.get("id") or "").strip(),
        "question": str(raw.get("question") or "").strip(),
        "ground_truth": str(raw.get("ground_truth") or "").strip(),
        "category": str(raw.get("category") or "").strip(),
        "must_include": parse_must_include(raw.get("must_include")),
        "reference_docs": parse_names(raw.get("reference_docs")),
        "answerable": bool(raw.get("answerable", True)),
        "status": status if status in STATUSES else "active",
        "source": str(raw.get("source") or "").strip(),
        "note": str(raw.get("note") or "").strip(),
        "updated": str(raw.get("updated") or today()),
    }


def read_dataset(home: Path, name: str) -> list[dict]:
    path = dataset_path(home, name)
    if not path.is_file():
        known = ", ".join(list_datasets(home)) or "없음"
        raise DatasetError(f"'{name}' 질문지가 없습니다. (있는 질문지: {known})")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(_clean_row(json.loads(line)))
        except ValueError as error:
            raise DatasetError(f"{path.name} {number}번째 줄이 JSON이 아닙니다: {error}") from error
    return rows


def dataset_version(rows: list[dict]) -> str:
    """Changes only when what is being asked or expected changes (active rows)."""
    # The documents that count as right are part of what is expected. They are added only when a
    # question has some, so question sets from before this field keep their version.
    material = [[row[field] for field in VERSION_FIELDS] + ([row["reference_docs"]] if row.get("reference_docs") else [])
                for row in rows if row["status"] == "active"]
    text = json.dumps(sorted(material, key=lambda item: item[0]), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def write_dataset(home: Path, name: str, rows: list[dict], action: str, ids: list[str], note: str = "",
                  details: list[dict] | None = None) -> str:
    path = dataset_path(home, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({field: row[field] for field in ROW_FIELDS}, ensure_ascii=False) for row in rows]
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(path)
    version = dataset_version(rows)
    entry = {"time": now(), "action": action, "ids": ids, "note": note, "version": version,
             "active": sum(1 for row in rows if row["status"] == "active"),
             "by": "assistant" if started_by_agent() else "person", "details": details or []}
    with (path.parent / f"{name}.changes.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return version


def read_changes(home: Path, name: str) -> list[dict]:
    path = dataset_path(home, name).parent / f"{name}.changes.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def next_id(rows: list[dict]) -> str:
    numbers = [int(match.group(1)) for row in rows if (match := re.fullmatch(r"q(\d+)", row["id"]))]
    return f"q{(max(numbers) if numbers else 0) + 1:03d}"


AGENT_ENV = "ANVIL_CODE_AGENT_SHELL"
SCORING_FIELDS = ("question", "ground_truth", "must_include", "reference_docs", "answerable")


def started_by_agent() -> bool:
    """True when the assistant ran this command itself. What it writes then
    waits as a draft until a person approves it."""
    return os.environ.get(AGENT_ENV) == "1"


def _changes(current: dict, candidate: dict, fields) -> list[dict]:
    return [{"id": current["id"], "field": field, "before": current[field], "after": candidate[field]}
            for field in fields if current[field] != candidate[field]]


def hold_for_review(row: dict, details: list[dict]) -> bool:
    """A question the assistant wrote or changed waits for a person: it becomes a draft."""
    if not started_by_agent() or row["status"] != "active":
        return False
    details.append({"id": row["id"], "field": "status", "before": "active", "after": "draft"})
    row["status"] = "draft"
    return True


def import_rows(home: Path, name: str, source: str, status: str = "active", note: str = "") -> dict:
    """Add rows from a file. A row that names an existing id, or repeats an
    existing question, updates that row instead of being added again."""
    incoming = load_dataset(source, with_flags=True)
    path = dataset_path(home, name)
    rows = read_dataset(home, name) if path.is_file() else []
    by_id = {row["id"]: row for row in rows}
    by_question = {_squash(row["question"]): row for row in rows}
    agent = started_by_agent()
    added, updated, held, details, dropped_answers = [], [], [], [], 0
    for raw in incoming:
        if raw.get("answer") or raw.get("contexts"):
            dropped_answers += 1
        given = raw["id"] if raw.get("_id_given") else ""
        wanted_status = str(raw.get("status") or "").strip().lower()
        candidate = _clean_row({**raw, "id": given, "status": wanted_status or status})
        current = by_id.get(given) if given else None
        if current is None:
            current = by_question.get(_squash(candidate["question"]))
        if current is not None:
            candidate["id"] = current["id"]
            changed = _changes(current, candidate, ("question", "ground_truth", "category", "must_include", "answerable"))
            if candidate["reference_docs"]:  # a file without that column must not wipe the documents already recorded
                changed += _changes(current, candidate, ("reference_docs",))
            for field in ("source", "note"):
                if candidate[field]:
                    changed += _changes(current, candidate, (field,))
            if wanted_status in STATUSES and wanted_status != current["status"]:
                if not (agent and wanted_status == "active"):  # the assistant cannot put a question into use
                    changed += _changes(current, candidate, ("status",))
            if not changed:
                continue
            for change in changed:
                current[change["field"]] = change["after"]
            if any(change["field"] in SCORING_FIELDS for change in changed) and hold_for_review(current, changed):
                held.append(current["id"])
            current["updated"] = today()
            details += changed
            updated.append(current["id"])
            continue
        candidate["id"] = given or next_id(rows)
        if agent and candidate["status"] == "active":
            candidate["status"] = "draft"
            held.append(candidate["id"])
        rows.append(candidate)
        by_id[candidate["id"]] = candidate
        by_question[_squash(candidate["question"])] = candidate
        added.append(candidate["id"])
    version = dataset_version(rows)
    if added or updated or not path.is_file():
        version = write_dataset(home, name, rows, "import", added + updated,
                                note or f"{Path(source).name}: 추가 {len(added)}, 수정 {len(updated)}", details)
    return {"added": added, "updated": updated, "held": held,
            "unchanged": len(incoming) - len(added) - len(updated),
            "dropped_answers": dropped_answers, "version": version, "total": len(rows)}


def export_answer_sheet(rows: list[dict], target: str) -> int:
    """Questions in use with empty answer columns, to fill in from a service that cannot be called."""
    active = [row for row in rows if row["status"] == "active"]
    with Path(target).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "answer", "contexts", "context_ids", "latency_s"])
        writer.writerows([row["id"], row["question"], "", "", "", ""] for row in active)
    return len(active)


def join_answers(rows: list[dict], answers: list[dict]) -> tuple[list[dict], int]:
    """Evaluation rows with collected answers attached, matched by id, else by the question text."""
    by_id = {item["id"]: item for item in answers if item.get("_id_given")}
    by_question = {_squash(item["question"]): item for item in answers}
    used = 0
    joined = []
    for row in rows:
        found = by_id.get(row["id"]) or by_question.get(_squash(row["question"]))
        if found and found.get("answer"):
            used += 1
            row = {**row, "answer": found["answer"], "contexts": found.get("contexts") or [],
                   "context_ids": found.get("context_ids") or [],
                   **{key: found[key] for key in ("latency_s", "first_token_s") if key in found}}
        joined.append(row)
    return joined, used


def export_rows(rows: list[dict], target: str) -> None:
    with Path(target).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "ground_truth", "category", "must_include", "reference_docs", "answerable",
                         "status", "source", "note"])
        for row in rows:
            facts = ";".join("|".join(spellings) for spellings in row["must_include"])
            writer.writerow([row["id"], row["question"], row["ground_truth"], row["category"], facts,
                             ";".join(row["reference_docs"]), "Y" if row["answerable"] else "N", row["status"], row["source"], row["note"]])


def _squash(text: str) -> str:
    return re.sub(r"[\s?.!,·]+", "", text).lower()


def check_dataset(rows: list[dict]) -> dict:
    """Problems that would make scores wrong or meaningless."""
    errors, warnings = [], []
    seen_ids: dict[str, int] = {}
    seen_questions: dict[str, str] = {}
    live = [row for row in rows if row["status"] != "retired"]
    for row in rows:
        seen_ids[row["id"]] = seen_ids.get(row["id"], 0) + 1
    errors += [f"[{identifier}] 같은 id가 {count}번 나옵니다." for identifier, count in seen_ids.items() if count > 1]
    for row in live:
        tag = f"[{row['id']}]"
        if not row["question"]:
            errors.append(f"{tag} 질문이 비어 있습니다.")
            continue
        key = _squash(row["question"])
        if key in seen_questions:
            warnings.append(f"{tag} [{seen_questions[key]}]와 같은 질문입니다.")
        else:
            seen_questions[key] = row["id"]
        if row["answerable"] and not row["ground_truth"] and not row["must_include"]:
            warnings.append(f"{tag} 기준 답변도 핵심 사실도 없어 정답 여부를 잴 수 없습니다.")
        if not row["answerable"] and row["ground_truth"]:
            warnings.append(f"{tag} 답이 없는 질문으로 표시했는데 기준 답변이 있습니다.")
        if row["ground_truth"]:
            plain = _squash(row["ground_truth"])
            absent = [spellings[0] for spellings in row["must_include"]
                      if not any(_squash(item) in plain for item in spellings)]
            if absent:
                warnings.append(f"{tag} 핵심 사실이 기준 답변에 없습니다: {', '.join(absent)}")
    active = [row for row in rows if row["status"] == "active"]
    categories: dict[str, int] = {}
    for row in active:
        categories[row["category"] or "(분류 없음)"] = categories.get(row["category"] or "(분류 없음)", 0) + 1
    if active and not any(not row["answerable"] for row in active):
        warnings.append("답이 없는 질문(answerable=N)이 하나도 없습니다. 지어내는지 보려면 몇 건 넣으세요.")
    if 0 < len(active) < 30:
        warnings.append(f"사용 중인 질문이 {len(active)}건입니다. 30건보다 적으면 평균이 크게 흔들립니다.")
    return {
        "errors": errors,
        "warnings": warnings,
        "counts": {status: sum(1 for row in rows if row["status"] == status) for status in STATUSES},
        "categories": dict(sorted(categories.items(), key=lambda item: -item[1])),
        "unanswerable": sum(1 for row in active if not row["answerable"]),
        "version": dataset_version(rows),
    }


def evaluation_rows(rows: list[dict]) -> list[dict]:
    """Active rows in the shape the evaluator takes."""
    return [
        {"id": row["id"], "question": row["question"], "ground_truth": row["ground_truth"], "answer": "",
         "contexts": [], "context_ids": [], "category": row["category"], "must_include": row["must_include"],
         "reference_docs": row["reference_docs"], "answerable": row["answerable"]}
        for row in rows if row["status"] == "active"
    ]


# ----- goals and history ---------------------------------------------------

MEASURE_LABELS = {
    "contradicts_rate": "정답과 어긋난 답변 비율",
    "declined_rate": "답을 피한 비율",
    "unanswerable_declined_rate": "답 없는 질문을 가려낸 비율",
    "error_rate": "호출 실패율",
    "latency_p50": "응답 시간 중간값(초)",
    "latency_p95": "응답 시간 느린 경우(초, 95번째)",
    "latency_mean": "응답 시간 평균(초)",
    "latency_max": "응답 시간 최댓값(초)",
    "first_token_p50": "첫 글자까지 중간값(초)",
    "first_token_p95": "첫 글자까지 느린 경우(초, 95번째)",
    "first_token_mean": "첫 글자까지 평균(초)",
    "answer_chars_mean": "답변 길이 평균(글자)",
    "contexts_mean": "근거 조각 수 평균",
}


def measure_label(name: str) -> str:
    from anvil_code.qa_eval.metrics import METRIC_LABELS

    if "@" in name:
        metric, _, category = name.partition("@")
        return f"{measure_label(metric)} [{category}]"
    if name in METRIC_LABELS:
        return METRIC_LABELS[name]
    if name in MEASURE_LABELS:
        return MEASURE_LABELS[name]
    for suffix, text in (("_mean", "평균"), ("_p95", "95번째"), ("_max", "최댓값")):
        if name.endswith(suffix):
            return f"{name[: -len(suffix)]} {text}"
    return name


def flat_measures(summary: dict) -> dict[str, float | None]:
    """Every number of a run under one name each, for goals and history."""
    values: dict[str, float | None] = {name: item["mean"] for name, item in summary["metrics"].items()}
    service = summary["service"]
    for key, name in (("contradicts", "contradicts_rate"), ("declined", "declined_rate"),
                      ("unanswerable_declined", "unanswerable_declined_rate"), ("errors", "error_rate")):
        values[name] = service[key]["rate"]
    for name in ("latency_p50", "latency_p95", "latency_mean", "latency_max", "first_token_p50",
                 "first_token_p95", "first_token_mean", "answer_chars_mean", "contexts_mean"):
        values[name] = service.get(name)
    values.update(service.get("custom") or {})
    for category, item in (summary.get("categories") or {}).items():
        for name, value in item.items():
            if name != "n":
                values[f"{name}@{category}"] = value
    return values


GOAL_KINDS = ("min", "max", "max_drop", "max_rise")


def check_goals(goals: dict, values: dict[str, float | None], previous: dict | None = None) -> list[dict]:
    """min / max hold a value to a fixed line; max_drop / max_rise hold it to
    the last evaluation (no more than this much worse than last time)."""
    checked = []
    for name, rule in (goals or {}).items():
        if not isinstance(rule, dict):
            continue
        value = values.get(name)
        before = (previous or {}).get(name)
        for kind in GOAL_KINDS:
            if kind not in rule:
                continue
            target = float(rule[kind])
            if value is None:
                passed = None
            elif kind == "min":
                passed = value >= target
            elif kind == "max":
                passed = value <= target
            elif before is None:
                passed = None
            elif kind == "max_drop":
                passed = before - value <= target + 1e-9
            else:
                passed = value - before <= target + 1e-9
            checked.append({"name": name, "label": measure_label(name), "kind": kind, "target": target,
                            "value": value, "ok": passed, "known": name in values})
    return checked


def append_history(home: Path, entry: dict) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with (home / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_history(home: Path, service: str = "", dataset: str = "") -> list[dict]:
    path = home / "history.jsonl"
    if not path.is_file():
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            latest[entry.get("run_dir") or str(len(latest))] = entry  # a continued run replaces its earlier line
    entries = sorted(latest.values(), key=lambda entry: entry.get("time", ""))
    return [entry for entry in entries
            if (not service or entry.get("service") == service) and (not dataset or entry.get("dataset") == dataset)]
