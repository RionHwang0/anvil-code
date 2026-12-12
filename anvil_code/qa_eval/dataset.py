"""Question sets for QnA evaluation: jsonl, json, csv and xlsx."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from pathlib import Path

FIELD_ALIASES = {
    "id": ("id", "번호", "no"),
    "question": ("question", "질문", "query", "q"),
    "ground_truth": ("groundtruth", "reference", "정답", "모범답안", "기준답변", "expected"),
    "answer": ("answer", "답변", "response", "응답"),
    "contexts": ("contexts", "context", "근거", "검색결과", "컨텍스트", "retrievedcontexts"),
    "category": ("category", "분류", "유형", "업무"),
    "must_include": ("mustinclude", "핵심사실", "필수포함", "keywords"),
    "answerable": ("answerable", "답변가능"),
    "status": ("status", "상태"),
    "source": ("source", "출처", "근거문서"),
    "reference_docs": ("referencedocs", "referencedocuments", "정답문서", "기준문서", "golddocs", "relevantdocs"),
    "context_ids": ("contextids", "retrieveddocs", "docids", "검색문서", "검색된문서", "문서id"),
    "note": ("note", "메모", "비고"),
    "latency_s": ("latencys", "latency", "응답시간", "소요시간"),
    "first_token_s": ("firsttokens", "firsttoken", "ttft", "첫응답시간", "첫글자시간"),
}
NEGATIVE_WORDS = {"n", "no", "false", "0", "x", "아니오", "아니요", "불가", "없음"}
CONTEXT_SPLIT_RE = re.compile(r"\n\s*-{3,}\s*\n")


class DatasetError(Exception):
    pass


DOCUMENT_NAME_SUFFIXES = (".pdf", ".docx", ".doc", ".hwp", ".hwpx", ".xlsx", ".xlsm", ".xls", ".pptx", ".ppt",
                          ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".html", ".htm", ".xml",
                          ".yaml", ".yml", ".rst", ".log")


def doc_key(name: object) -> str:
    """What two document names are compared by. Spacing, letter case and the way Korean letters are stored do
    not matter. A name that is a file ("자료/규정.pdf") is compared by the file's own name without its folder
    and extension, so a question set that says "규정.pdf" matches a service that says "/data/규정.pdf" or "규정"."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(name))).strip().casefold()
    for suffix in DOCUMENT_NAME_SUFFIXES:
        if text.endswith(suffix) and len(text) > len(suffix):
            return re.split(r"[/\\]", text[: -len(suffix)])[-1].strip()
    return text


def _field_for(header: object) -> str | None:
    key = re.sub(r"[\s_\-]+", "", str(header or "")).lower()
    for field, names in FIELD_ALIASES.items():
        if key in names:
            return field
    return None


def parse_contexts(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                return parse_contexts(json.loads(text))
            except ValueError:
                pass
        return [part.strip() for part in CONTEXT_SPLIT_RE.split(text) if part.strip()]
    if isinstance(value, dict):
        for key in ("text", "content", "page_content", "chunk", "내용"):
            if value.get(key):
                return [str(value[key]).strip()]
        return [json.dumps(value, ensure_ascii=False)]
    if isinstance(value, (list, tuple)):
        found: list[str] = []
        for item in value:
            found.extend(parse_contexts(item))
        return found
    return [str(value)]


def parse_must_include(value: object) -> list[list[str]]:
    """Each required fact is a list of acceptable spellings ("30일|삼십일")."""
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else re.split(r"[;\n]", str(value))
    facts = []
    for item in items:
        parts = item if isinstance(item, (list, tuple)) else str(item).split("|")
        spellings = [str(part).strip() for part in parts if str(part).strip()]
        if spellings:
            facts.append(spellings)
    return facts


def parse_names(value: object) -> list[str]:
    """Document names: a list, a JSON list, or text separated by ";", "|" or line breaks."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return parse_names(json.loads(text))
            except ValueError:
                pass
        value = re.split(r"[;|\n]", text)
    if not isinstance(value, (list, tuple)):
        value = [value]
    names = []
    for item in value:
        if isinstance(item, dict):  # {"id": ..} / {"title": ..} from a service reply
            item = next((item[key] for key in ("id", "doc_id", "document_id", "title", "name", "source") if item.get(key)), "")
        text = str(item).strip()
        if text:
            names.append(text)
    return names


def normalize_row(raw: dict, index: int) -> dict | None:
    row: dict = {}
    for header, value in raw.items():
        field = _field_for(header)
        if field and field not in row and value not in (None, ""):
            row[field] = value
    question = str(row.get("question") or "").strip()
    if not question:
        return None
    answerable = str(row.get("answerable", "y")).strip().lower() not in NEGATIVE_WORDS
    extra = {field: str(row[field]).strip() for field in ("status", "source", "note") if field in row}
    for field in ("latency_s", "first_token_s"):  # measured elsewhere, for answers collected by hand
        try:
            extra[field] = float(row[field])
        except (KeyError, TypeError, ValueError):
            pass
    return {
        **extra,
        "_id_given": bool(str(row.get("id") or "").strip()),
        "id": str(row.get("id") or index).strip(),
        "question": question,
        "ground_truth": str(row.get("ground_truth") or "").strip(),
        "answer": str(row.get("answer") or "").strip(),
        "contexts": parse_contexts(row.get("contexts")),
        "context_ids": parse_names(row.get("context_ids")),
        "reference_docs": parse_names(row.get("reference_docs")),
        "category": str(row.get("category") or "").strip(),
        "must_include": parse_must_include(row.get("must_include")),
        "answerable": answerable,
    }


def _table_rows(table: list[list[str]]) -> list[dict]:
    table = [line for line in table if any(str(cell).strip() for cell in line)]
    if not table:
        return []
    header = table[0]
    return [dict(zip(header, line + [""] * (len(header) - len(line)), strict=False)) for line in table[1:]]


def load_dataset(path: str | Path, with_flags: bool = False) -> list[dict]:
    source = Path(path)
    if not source.is_file():
        raise DatasetError(f"질문 파일을 찾을 수 없습니다: {source}")
    suffix = source.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        raw_rows = []
        for number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw_rows.append(json.loads(line))
            except ValueError as error:
                raise DatasetError(f"{source.name} {number}번째 줄이 JSON이 아닙니다: {error}") from error
    elif suffix == ".json":
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        raw_rows = data.get("rows") or data.get("data") or [] if isinstance(data, dict) else data
    elif suffix in (".csv", ".tsv"):
        with source.open(encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ","))
    elif suffix in (".xlsx", ".xlsm"):
        from anvil_code.document_text import xlsx_rows

        raw_rows = _table_rows(xlsx_rows(source))
    else:
        raise DatasetError("질문 파일은 .jsonl, .json, .csv, .xlsx 중 하나여야 합니다.")
    rows = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_rows, 1):
        row = normalize_row(raw, index) if isinstance(raw, dict) else None
        if row is None:
            continue
        if not with_flags:
            row.pop("_id_given", None)
        if row["id"] in seen and isinstance(raw, dict) and "scores" in raw:
            # a results file: a later line for the same question replaces the earlier one
            rows = [item for item in rows if item["id"] != row["id"]]
        elif row["id"] in seen:
            row["id"] = f"{row['id']}-{index}"
        seen.add(row["id"])
        rows.append(row)
    if not rows:
        raise DatasetError(
            f"{source.name}에서 질문을 찾지 못했습니다. 'question'(또는 '질문') 열이 있어야 합니다."
        )
    return rows


TEMPLATE_ROWS = [
    {
        "id": "q1",
        "question": "퇴직연금 중도인출은 어떤 경우에 가능한가요?",
        "ground_truth": "무주택자의 주택 구입, 6개월 이상 요양 등 법에서 정한 사유에 해당할 때만 가능합니다.",
        "category": "퇴직연금",
        "must_include": "무주택|주택 구입;요양",
        "answerable": "Y",
        "answer": "",
        "contexts": "",
    },
    {
        "id": "q2",
        "question": "(자료에 답이 없는 질문 예시) 내년 기준금리는 얼마로 정해지나요?",
        "ground_truth": "",
        "category": "답 없음",
        "must_include": "",
        "answerable": "N",
        "answer": "",
        "contexts": "",
    },
]

def write_templates(folder: str | Path) -> list[Path]:
    target_dir = Path(folder)
    target_dir.mkdir(parents=True, exist_ok=True)
    written = []
    questions = target_dir / "questions.csv"
    if not questions.exists():
        with questions.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(TEMPLATE_ROWS[0]))
            writer.writeheader()
            writer.writerows(TEMPLATE_ROWS)
        written.append(questions)
    return written
