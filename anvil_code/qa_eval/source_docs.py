"""The documents that answer each question, found in a folder of source documents.

A question set says which documents a service should bring for each question (``reference_docs``), and the
retrieval scores (recall, precision, MRR, nDCG) are counted against that. This module fills it in from the
source documents themselves:

  1. every readable file under the folder is read and cut into passages;
  2. for each question the documents most likely to hold its answer are picked (shared wording, and
     meaning as well when an embedding model is set);
  3. the judging model reads the best passages of each of those documents and says whether the document
     states the answer, quoting the sentence it relies on;
  4. the quoted sentence is looked up in the document. A document whose quote is not there is not taken.

What the judge decided, and the sentence it quoted, is kept beside the question set.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anvil_code.qa_eval.dataset import DOCUMENT_NAME_SUFFIXES, DatasetError, doc_key
from anvil_code.qa_eval.embeddings import cosine
from anvil_code.qa_eval.metrics import JudgeError, ask_json

TEXT_SUFFIXES = frozenset({".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".html", ".htm", ".xml",
                           ".yaml", ".yml", ".rst", ".log"})
PASSAGE_CHARS = 1000
PASSAGE_STEP = 800
PASSAGES_PER_DOCUMENT = 3
DEFAULT_CANDIDATES = 8
VERDICTS = ("answers", "part", "no")
VERDICT_LABELS = {"answers": "답이 있음", "part": "답의 일부가 있음", "no": "답이 없음"}
MIN_QUOTE_CHARS = 8
CALL_FAILED = "판정 모델을 부르지 못했습니다."

JUDGE_PROMPT = """아래 문서가 질문의 답을 담고 있는지 판정하세요.

[질문]
{question}

[기준 답변]
{ground_truth}

[문서 이름]
{name}

[문서에서 뽑은 대목]
{passages}

판정 기준
- "answers": 이 문서만 읽고도 질문에 답할 수 있습니다. 기준 답변의 내용이 문서에 직접 적혀 있습니다.
- "part": 기준 답변을 이루는 사실 가운데 일부가 문서에 직접 적혀 있습니다. 다른 문서를 함께 봐야 답이 완성됩니다.
- "no": 같은 주제를 다루기만 하거나, 답에 필요한 내용이 적혀 있지 않습니다.
주제가 비슷하다는 이유만으로 "answers"나 "part"를 주지 마세요. 기준 답변이 비어 있으면 질문만 보고 판정합니다.

"answers"나 "part"이면 quote 에 근거가 되는 문장을 위 대목에서 글자 그대로 한두 문장 옮겨 적으세요 (고쳐 쓰거나 줄이지 않습니다).
"no"이면 quote 는 빈 문자열입니다.

JSON 형식: {{"verdict": "answers" | "part" | "no", "quote": "...", "reason": "한 문장"}}"""


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _plain(text: str) -> str:
    return re.sub(r"\s+", "", _nfc(text)).casefold()


def read_text(path: Path) -> str:
    """Text of one source file. Raises DatasetError with the reason when it cannot be read."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        raw = path.read_bytes()
        for encoding in ("utf-8-sig", "cp949"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise DatasetError("글자 인코딩을 알 수 없습니다 (UTF-8, CP949 가 아님).")
        if suffix in (".html", ".htm"):
            text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)))
        return text
    from anvil_code.document_text import DocumentReadError, document_text

    try:
        return document_text(str(path))
    except DocumentReadError as error:
        raise DatasetError(str(error)) from error


def passages_of(text: str) -> list[str]:
    text = text.strip()
    if len(text) <= PASSAGE_CHARS:
        return [text] if text else []
    return [text[start:start + PASSAGE_CHARS] for start in range(0, max(len(text) - PASSAGE_CHARS + PASSAGE_STEP, 1), PASSAGE_STEP)]


def load_folder(folder: str | Path) -> dict:
    """{"documents": [{"name", "path", "text", "passages"}], "skipped": [(file, reason)], "same_name": [name]}"""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise DatasetError(f"원천문서 폴더를 찾을 수 없습니다: {root}")
    files = sorted(path for path in root.rglob("*") if path.is_file() and not any(
        part.startswith(".") for part in path.relative_to(root).parts))
    documents, skipped = [], []
    for path in files:
        shown = _nfc(path.relative_to(root).as_posix())
        try:
            text = _nfc(read_text(path))
        except (DatasetError, OSError) as error:
            skipped.append((shown, str(error)))
            continue
        if not text.strip():
            skipped.append((shown, "글이 없습니다."))
            continue
        documents.append({"name": _nfc(path.name), "path": shown, "text": text, "passages": passages_of(text)})
    if not documents:
        raise DatasetError(f"{root} 에서 읽을 수 있는 문서를 찾지 못했습니다.")
    # Documents are told apart by file name (without the folder and the extension), the way the scores compare
    # them. Two files that come out the same cannot be told apart, so they are named by their path and reported.
    counted = Counter(doc_key(document["name"]) for document in documents)
    same_name = sorted(document["path"] for document in documents if counted[doc_key(document["name"])] > 1)
    for document in documents:
        if counted[doc_key(document["name"])] > 1:
            document["name"] = document["path"]
    return {"documents": documents, "skipped": skipped, "same_name": same_name, "root": str(root)}


def folder_signature(loaded: dict) -> str:
    material = sorted((document["path"], hashlib.sha256(document["text"].encode("utf-8")).hexdigest())
                      for document in loaded["documents"])
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def _grams(text: str) -> list[str]:
    """Pairs of neighbouring characters: Korean needs no word splitting this way."""
    plain = _plain(text)
    return [plain[index:index + 2] for index in range(len(plain) - 1)]


class Finder:
    """Ranks the documents of a folder for a question, by wording (BM25 over character pairs) and, when an
    embedder is given, by meaning too."""

    def __init__(self, documents: list[dict], embed=None) -> None:
        self.documents = documents
        self.passages: list[tuple[int, int]] = [(number, index) for number, document in enumerate(documents)
                                                for index in range(len(document["passages"]))]
        self.lengths: list[int] = []
        self.index: dict[str, list[tuple[int, int]]] = {}
        for position, (number, index) in enumerate(self.passages):
            counts = Counter(_grams(documents[number]["passages"][index]))
            self.lengths.append(sum(counts.values()))
            for gram, count in counts.items():
                self.index.setdefault(gram, []).append((position, count))
        self.mean_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self.embed = embed
        self.vectors = embed([self._text(position) for position in range(len(self.passages))]) if embed else None

    def _text(self, position: int) -> str:
        number, index = self.passages[position]
        return self.documents[number]["passages"][index]

    def _wording(self, query: str) -> dict[int, float]:
        scores: dict[int, float] = {}
        total = len(self.passages)
        for gram, wanted in Counter(_grams(query)).items():
            found = self.index.get(gram)
            if not found:
                continue
            weight = math.log(1 + (total - len(found) + 0.5) / (len(found) + 0.5)) * min(wanted, 3)
            for position, count in found:
                length = self.lengths[position] / self.mean_length
                scores[position] = scores.get(position, 0.0) + weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length))
        return scores

    def candidates(self, query: str, limit: int) -> list[dict]:
        """Documents to show the judge, most likely first: each with its best passages in reading order."""
        if limit >= len(self.documents):
            limit = 0
        by_wording = self._wording(query)
        orders = [sorted(by_wording, key=lambda position: -by_wording[position])]
        if self.vectors:
            asked = self.embed([query])[0]
            by_meaning = {position: cosine(asked, vector) for position, vector in enumerate(self.vectors)}
            orders.append(sorted(by_meaning, key=lambda position: -by_meaning[position]))
        # Each way of ranking votes by position, so neither scale drowns the other.
        merged: dict[int, float] = {}
        for order in orders:
            for rank, position in enumerate(order[:200]):
                merged[position] = merged.get(position, 0.0) + 1 / (20 + rank)
        best: dict[int, list[tuple[float, int]]] = {}
        for position, score in merged.items():
            best.setdefault(self.passages[position][0], []).append((score, position))
        ranked = sorted(best.items(), key=lambda item: -max(score for score, _ in item[1]))
        if limit > 0:
            ranked = ranked[:limit]
        chosen = []
        for number, found in ranked:
            top = sorted(position for _score, position in sorted(found, reverse=True)[:PASSAGES_PER_DOCUMENT])
            chosen.append({"name": self.documents[number]["name"], "number": number,
                           "passages": [self._text(position) for position in top]})
        if limit <= 0:  # every document is to be read: the ones no ranking reached go last, by their opening
            seen = {item["number"] for item in chosen}
            chosen += [{"name": document["name"], "number": number, "passages": document["passages"][:PASSAGES_PER_DOCUMENT]}
                       for number, document in enumerate(self.documents) if number not in seen]
        return chosen


def _letters(text: str) -> str:
    """Letters and digits only: a quote copied out of a document loses its marks (**, |, -, line breaks)."""
    return "".join(character for character in _nfc(text).casefold() if character.isalnum())


def quote_found(quote: str, text: str) -> bool:
    """The quoted sentence is in the document. Spacing, punctuation and formatting marks do not count, and a
    quote that joins several lines or sentences (a list, a table, "…") is looked up piece by piece."""
    plain = _letters(text)
    whole = _letters(quote)
    if len(whole) < MIN_QUOTE_CHARS:
        return False
    if whole in plain:
        return True
    pieces = [_letters(piece) for piece in re.split(r"\n|\s-\s|\s{2,}|\.{3,}|…|\[\.\.\.\]|[|│]|(?<=[.!?。])\s", quote)]
    pieces = [piece for piece in pieces if len(piece) >= MIN_QUOTE_CHARS]
    return bool(pieces) and all(piece in plain for piece in pieces)


PART_LEFT_OUT = "답의 일부만 적혀 있어 넣지 않았습니다 (답이 다 적힌 문서가 따로 있음)."
QUOTE_MISSING = "근거로 든 문장이 문서에 없습니다."


def settle(judged: list[dict], texts: dict[str, str]) -> list[str]:
    """Which of the judged documents are taken as the question's documents (their names), from what the judge
    said and whether its quote is in the document. A document that states the whole answer is taken. Documents
    that state only a part of it are taken only when no document states the whole: a judge is quick to call a
    document on the same subject "a part", and every document taken that way lowers the recall that is measured."""
    for item in judged:
        if item.get("verdict") in ("answers", "part"):
            item["quoted"] = quote_found(item.get("quote", ""), texts.get(item["name"], ""))
            item["problem"] = "" if item["quoted"] else QUOTE_MISSING
        item["taken"] = False
    whole = [item for item in judged if item.get("verdict") == "answers" and item.get("quoted")]
    parts = [item for item in judged if item.get("verdict") == "part" and item.get("quoted")]
    for item in whole or parts:
        item["taken"] = True
    if whole:
        for item in parts:
            item["problem"] = PART_LEFT_OUT
    return [item["name"] for item in judged if item["taken"]]


def judge_document(judge, row: dict, candidate: dict) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=row["question"], ground_truth=row.get("ground_truth") or "(없음)", name=candidate["name"],
        passages="\n\n".join(f"({index}) {passage}" for index, passage in enumerate(candidate["passages"], 1)))
    try:
        reply = ask_json(judge, prompt, "verdict")
    except JudgeError as error:
        return {"name": candidate["name"], "verdict": "", "quote": "", "reason": str(error), "taken": False,
                "problem": "판정을 받지 못했습니다."}
    except Exception as error:  # a failed model request must not lose what the other documents were judged
        return {"name": candidate["name"], "verdict": "", "quote": "", "reason": " ".join(str(error).split())[:300],
                "taken": False, "problem": CALL_FAILED}
    verdict = str(reply.get("verdict") or "").strip().lower()
    quote = str(reply.get("quote") or "").strip()
    outcome = {"name": candidate["name"], "verdict": verdict if verdict in VERDICTS else "", "quote": quote,
               "reason": str(reply.get("reason") or "").strip(), "taken": False, "problem": ""}
    if not outcome["verdict"]:
        outcome["problem"] = "판정 값이 형식에 맞지 않습니다."
    return outcome


def question_key(row: dict, signature: str, limit: int) -> str:
    material = [row["question"], row.get("ground_truth") or "", signature, limit]
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def find_reference_docs(rows: list[dict], loaded: dict, judge, *, embed=None, limit: int = DEFAULT_CANDIDATES,
                        parallel: int = 4, known: dict | None = None, progress=None) -> list[dict]:
    """One record per question: {"id", "key", "docs": [names taken], "judged": [what was decided per document]}.
    ``known`` holds earlier records by id; one whose key still matches is kept as it is (nothing is asked again)."""
    signature = folder_signature(loaded)
    texts = {document["name"]: document["text"] for document in loaded["documents"]}
    todo, records = [], {}
    for row in rows:
        key = question_key(row, signature, limit)
        earlier = (known or {}).get(row["id"])
        if earlier and earlier.get("key") == key and not any(item.get("verdict") == "" for item in earlier.get("judged") or []):
            earlier["docs"] = settle(earlier["judged"], texts)  # the judge is not asked again; what follows from it is
            records[row["id"]] = earlier
        else:
            todo.append((row, key))
    if todo:
        finder = Finder(loaded["documents"], embed)

        def work(item):
            row, key = item
            query = " ".join([row["question"], row.get("ground_truth") or "",
                              " ".join(spelling for fact in row.get("must_include") or [] for spelling in fact[:1])])
            judged = [judge_document(judge, row, candidate) for candidate in finder.candidates(query, limit)]
            return {"id": row["id"], "key": key, "question": row["question"], "docs": settle(judged, texts), "judged": judged}

        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            for done, record in enumerate(pool.map(work, todo), 1):
                records[record["id"]] = record
                if progress:
                    progress(done, len(todo), record)
    return [records[row["id"]] for row in rows]


# ----- what was decided, kept beside the question set -----------------------

def records_path(home: Path, name: str) -> Path:
    return home / "reference-docs" / f"{name}.jsonl"


def read_records(home: Path, name: str) -> dict:
    path = records_path(home, name)
    if not path.is_file():
        return {}
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            found[record.get("id")] = record
    return found


def write_records(home: Path, name: str, records: dict) -> Path:
    path = records_path(home, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records.values()), encoding="utf-8")
    return path


def write_review_sheet(home: Path, name: str, records: list[dict]) -> Path:
    """A table for a person to check: every document the judge read for each question, what it decided and
    the sentence it relied on."""
    path = records_path(home, name).with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "질문", "문서", "정답 문서로 넣음", "판정", "근거 문장", "판정 이유", "확인할 점"])
        for record in records:
            for item in record["judged"] or [{}]:
                writer.writerow([record["id"], record.get("question", ""), item.get("name", "(읽은 문서 없음)"),
                                 "O" if item.get("taken") else "", VERDICT_LABELS.get(item.get("verdict", ""), ""),
                                 item.get("quote", ""), item.get("reason", ""), item.get("problem", "")])
    return path


def unknown_names(rows: list[dict], loaded: dict) -> dict[str, list[str]]:
    """Expected documents written in the question set that are not in the folder, by question id."""
    present = {doc_key(document["name"]) for document in loaded["documents"]}
    present |= {doc_key(document["path"]) for document in loaded["documents"]}
    missing = {row["id"]: [name for name in row.get("reference_docs") or [] if doc_key(name) not in present] for row in rows}
    return {identifier: names for identifier, names in missing.items() if names}


__all__ = ["DOCUMENT_NAME_SUFFIXES", "Finder", "find_reference_docs", "load_folder", "quote_found", "unknown_names"]


# ----- which source document a retrieved passage came from ------------------
#
# Services name documents their own way (a file name, a number, a title), so names alone cannot say whether
# a service brought the expected document. What a service brought is therefore traced back to the source
# documents by its text: the passage is looked up in the folder, word for word first and by shared characters
# when the service has reshaped it (line breaks, tables, an added title). The names a service uses are learnt
# on the way and kept, so a passage that cannot be placed by its text can still be placed by its name.

DEFAULT_OVERLAP = 0.6
OVERLAP_MARGIN = 0.1
GRAM = 5
MIN_PASSAGE_CHARS = 20
NAME_AGREEMENT = 0.8


class Matcher:
    """``match(text)`` returns the names of the source documents the text is found in: one name when it is
    clear, several when the same text is in more than one document, none when it is in no document."""

    def __init__(self, documents: list[dict], overlap: float = DEFAULT_OVERLAP) -> None:
        self.names = [document["name"] for document in documents]
        self.plain = [_plain(document["text"]) for document in documents]
        self.overlap = overlap
        self._index: dict[str, list[int]] | None = None
        self._known: dict[str, list[str]] = {}

    def _grams_index(self) -> dict[str, list[int]]:
        if self._index is None:
            index: dict[str, list[int]] = {}
            for number, text in enumerate(self.plain):
                for gram in {text[position:position + GRAM] for position in range(len(text) - GRAM + 1)}:
                    index.setdefault(gram, []).append(number)
            self._index = index
        return self._index

    def match(self, text: str) -> list[str]:
        plain = _plain(text)
        if len(plain) < MIN_PASSAGE_CHARS:
            return []
        if plain not in self._known:
            found = [self.names[number] for number, whole in enumerate(self.plain) if plain in whole]
            if not found:
                grams = {plain[position:position + GRAM] for position in range(len(plain) - GRAM + 1)}
                index = self._grams_index()
                shared = Counter(number for gram in grams for number in index.get(gram, ()))
                if shared:
                    best = max(shared.values()) / len(grams)
                    if best >= self.overlap:
                        floor = max(self.overlap, best - OVERLAP_MARGIN)
                        found = [self.names[number] for number, count in sorted(shared.items()) if count / len(grams) >= floor]
            self._known[plain] = found
        return self._known[plain]


def closest_by_name(name: str, candidates: list[str]) -> str:
    """Of several documents that hold the same text, the one whose file name the service's name is clearly
    closest to (by shared characters); "" when none stands out."""
    asked = _letters(name)
    grams = {asked[index:index + 2] for index in range(len(asked) - 1)}
    if not grams:
        return ""
    scored = sorted(((sum(gram in _letters(Path(candidate).stem) for gram in grams) / len(grams), candidate)
                     for candidate in candidates), reverse=True)
    if scored[0][0] >= 0.5 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.1):
        return scored[0][1]
    return ""


def names_path(home: Path, service: str) -> Path:
    return home / "doc-names" / f"{re.sub(r'[^A-Za-z0-9가-힣_.-]+', '_', service) or 'service'}.json"


def read_names(path: Path) -> dict:
    """{"fixed": {service's name: source file}, "learned": {service's name: source file}}. ``fixed`` is written
    by a person and comes first; ``learned`` is rewritten by the program."""
    data: dict = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError as error:
            raise DatasetError(f"{path} 가 올바른 JSON이 아닙니다: {error}") from error
    return {"fixed": dict(data.get("fixed") or {}), "learned": dict(data.get("learned") or {})}


def write_names(path: Path, names: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = {"설명": "서비스가 부르는 문서 이름 → 원천문서 파일 이름. learned 는 근거 글을 원천문서와 맞춰 보며 프로그램이 알아낸 것이고 "
                  "평가할 때마다 다시 적힙니다. 틀린 것은 fixed 에 바른 대응을 적으세요 (fixed 가 먼저 쓰입니다).",
            "fixed": names["fixed"], "learned": dict(sorted(names["learned"].items()))}
    path.write_text(json.dumps(text, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _items(row: dict) -> tuple[list[tuple[str, str]], bool]:
    """What the service brought, as (its name for the document, the passage). Names and passages are paired
    only when there are as many of one as of the other; otherwise the passages are used alone."""
    names = [str(name).strip() for name in row.get("service_context_ids", row.get("context_ids")) or []]
    texts = [str(text) for text in row.get("contexts") or []]
    if names and len(names) == len(texts):
        return list(zip(names, texts, strict=True)), False
    if texts:
        return [("", text) for text in texts], bool(names)
    return [(name, "") for name in names], False


class Resolver:
    """Turns what a service brought for each question into the names of the source documents."""

    def __init__(self, loaded: dict, names: dict | None = None, overlap: float = DEFAULT_OVERLAP) -> None:
        self.matcher = Matcher(loaded["documents"], overlap)
        self.by_key = {doc_key(document["name"]): document["name"] for document in loaded["documents"]}
        self.by_key.update({doc_key(document["path"]): document["name"] for document in loaded["documents"]
                            if doc_key(document["path"]) not in self.by_key})
        self.names = names or {"fixed": {}, "learned": {}}

    def _by_name(self, name: str) -> str:
        if not name:
            return ""
        fixed = self.names["fixed"].get(name)
        return self.by_key.get(doc_key(fixed or name), "")

    def learn(self, rows: list[dict]) -> None:
        """Which source document each of the service's names stands for, from the passages that came under it."""
        votes: dict[str, Counter] = {}
        for row in rows:
            for name, text in _items(row)[0]:
                if name and text and not self._by_name(name):
                    found = self._placed(name, self.matcher.match(text))
                    if found:
                        votes.setdefault(name, Counter())[found] += 1
        for name, counted in votes.items():
            document, count = counted.most_common(1)[0]
            if count / sum(counted.values()) >= NAME_AGREEMENT:
                self.names["learned"][name] = document
            else:  # the name covers several documents (a collection, a folder): it does not name a document
                self.names["learned"].pop(name, None)

    @staticmethod
    def _placed(name: str, found: list[str]) -> str:
        """The one document a passage is placed in by its text; when the text is in several, the service's own
        name for the document decides between them if it clearly points at one."""
        if len(found) == 1:
            return found[0]
        return closest_by_name(name, found) if found and name else ""

    def resolve(self, row: dict) -> dict:
        """Rewrites the row's ``context_ids`` as source document names (what the service said is kept in
        ``service_context_ids``) and notes how each was placed. What cannot be placed is left out of the
        scores and counted, not counted as a wrong document."""
        items, unpaired = _items(row)
        placed, how, unknown = [], Counter(), []
        for name, text in items:
            document = self._by_name(name)
            if document:
                how["name"] += 1
            else:
                found = self.matcher.match(text) if text else []
                learned = self.by_key.get(doc_key(self.names["learned"].get(name, ""))) if name else None
                if self._placed(name, found):
                    document = self._placed(name, found)
                    how["content"] += 1
                elif learned and (not found or learned in found):
                    document = learned
                    how["learned"] += 1
                else:
                    how["several" if found else "unknown"] += 1
                    unknown.append(name or " ".join(text.split())[:40])
            if document:
                placed.append(document)
        if "service_context_ids" not in row:
            row["service_context_ids"] = list(row.get("context_ids") or [])
        row["context_ids"] = placed
        row["doc_match"] = {"items": len(items), "name": how["name"], "content": how["content"], "learned": how["learned"],
                            "several": how["several"], "unknown": how["unknown"], "left_out": unknown, "unpaired": unpaired}
        return row["doc_match"]

    def resolve_rows(self, rows: list[dict]) -> dict:
        rows = [row for row in rows if row.get("contexts") or row.get("context_ids") or row.get("service_context_ids")]
        self.learn(rows)
        total = Counter()
        for row in rows:
            outcome = self.resolve(row)
            total.update({key: outcome[key] for key in ("items", "name", "content", "learned", "several", "unknown")})
            total["unpaired_rows"] += 1 if outcome["unpaired"] else 0
            total["rows_with_left_out"] += 1 if outcome["left_out"] else 0
        return dict(total)
