"""qa-eval: the documents that answer each question, found in a folder of source documents."""
from __future__ import annotations

import csv
import json
import unicodedata

from anvil_code.qa_eval import metrics, source_docs, store
from anvil_code.qa_eval.cli import main
from anvil_code.qa_eval.dataset import doc_key

LIMIT_TEXT = "복지카드의 월 사용 한도는 50만원이며, 한도를 넘으면 부서장 승인이 필요합니다."
RATE_TEXT = "사내 대출 금리는 연 2%로 하며 매년 1월에 다시 정한다."


def make_folder(root):
    (root / "규정").mkdir(parents=True)
    (root / "규정" / "복지규정.txt").write_text("제1조 목적\n이 규정은 복지 제도를 정한다.\n제7조 " + LIMIT_TEXT, encoding="utf-8")
    (root / "금리표.md").write_text("# 금리\n" + RATE_TEXT, encoding="utf-8")
    (root / "식당안내.txt").write_text("구내식당은 11시 30분에 엽니다. 복지카드로 결제할 수 있습니다.", encoding="utf-8")
    (root / "빈문서.txt").write_text("  ", encoding="utf-8")
    (root / "그림.png").write_bytes(b"\x89PNG")
    return root


def judge_by_document(verdicts: dict[str, dict]):
    """Answers by the document named in the prompt and the question asked."""
    calls = []

    def judge(prompt: str) -> str:
        calls.append(prompt)
        for (name, word), reply in verdicts.items():
            if f"[문서 이름]\n{name}" in prompt and word in prompt.split("[기준 답변]")[0]:
                return json.dumps(reply, ensure_ascii=False)
        return json.dumps({"verdict": "no", "quote": "", "reason": "관련 없음"}, ensure_ascii=False)

    judge.calls = calls
    judge.model = "시험모델"
    return judge


def qa(home, *argv, judge=None):
    return main(["--home", str(home), *argv], lambda model: judge)


def write_questions(path):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([
            ["id", "질문", "정답", "답변가능"],
            ["a", "복지카드 한도는 얼마인가요?", "월 50만원입니다.", "Y"],
            ["b", "사내 대출 금리는?", "연 2%입니다.", "Y"],
            ["c", "내년 기준금리는?", "", "N"],
            ["d", "주차장은 어디인가요?", "지하 2층입니다.", "Y"],
        ])


def test_document_names_are_compared_by_file_name():
    assert doc_key("자료/규정/복지규정.PDF") == doc_key("복지규정") == doc_key(" 복지규정.pdf ")
    assert doc_key("C:\\docs\\복지규정.docx") == "복지규정"
    assert doc_key(unicodedata.normalize("NFD", "복지규정.txt")) == "복지규정"  # names as macOS stores them
    assert doc_key("2024/1분기") != doc_key("2025/1분기")  # not a file: the whole name counts
    assert doc_key("doc.v2") == "doc.v2" and doc_key(".pdf") == ".pdf"
    scored = {"reference_docs": ["복지규정.txt"], "context_ids": ["/data/복지규정.txt", "식당안내"]}
    assert metrics.doc_recall(None, scored)["score"] == 1.0 and metrics.doc_precision(None, scored)["score"] == 0.5


def test_folder_is_read_and_unreadable_files_are_reported(tmp_path):
    loaded = source_docs.load_folder(make_folder(tmp_path / "docs"))
    assert sorted(document["name"] for document in loaded["documents"]) == ["금리표.md", "복지규정.txt", "식당안내.txt"]
    assert {name for name, _reason in loaded["skipped"]} == {"빈문서.txt", "그림.png"}
    (tmp_path / "docs" / "옛규정").mkdir()
    (tmp_path / "docs" / "옛규정" / "복지규정.txt").write_text("옛 규정", encoding="utf-8")
    again = source_docs.load_folder(tmp_path / "docs")
    assert again["same_name"] == ["규정/복지규정.txt", "옛규정/복지규정.txt"]
    assert "규정/복지규정.txt" in {document["name"] for document in again["documents"]}


def test_candidates_put_the_document_with_the_answer_first(tmp_path):
    loaded = source_docs.load_folder(make_folder(tmp_path / "docs"))
    finder = source_docs.Finder(loaded["documents"])
    assert finder.candidates("사내 대출 금리는? 연 2%입니다.", 2)[0]["name"] == "금리표.md"
    assert finder.candidates("복지카드 한도는 얼마인가요? 월 50만원입니다.", 1)[0]["name"] == "복지규정.txt"
    assert len(finder.candidates("전혀 겹치지 않는 xyz", 0)) == 3  # 0: every document is shown to the judge
    text = "".join(chr(0xAC00 + index) for index in range(2500))
    passages = source_docs.passages_of(text)  # cut with an overlap, nothing left out
    assert "".join(passage[:800] for passage in passages[:-1]) + passages[-1] == text and len(passages) == 3


def test_a_quote_must_be_in_the_document():
    text = "제7조 복지카드의 월 사용 한도는\n50만원이며, 한도를 넘으면 부서장 승인이 필요합니다."
    assert source_docs.quote_found("복지카드의 월 사용 한도는 50만원이며", text)
    assert source_docs.quote_found("복지카드의 월 사용 한도는 … 부서장 승인이 필요합니다", text)
    assert not source_docs.quote_found("복지카드의 월 사용 한도는 100만원이며", text)
    assert not source_docs.quote_found("", text) and not source_docs.quote_found("한도", text)
    marked = "| 구분 | 내용 |\n| 서류 | 가입자는 증빙 서류를 **회사에 제출***해야 해요. |\n- 가입자가 55세 이후에 퇴직하는 경우\n- 급여가 300만원 이하인 경우"
    assert source_docs.quote_found("가입자는 증빙 서류를 회사에 제출해야 해요.", marked)  # formatting marks do not count
    assert source_docs.quote_found("- 가입자가 55세 이후에 퇴직하는 경우  - 급여가 300만원 이하인 경우", marked)
    assert not source_docs.quote_found("- 가입자가 55세 이후에 퇴직하는 경우  - 급여가 500만원 이하인 경우", marked)


def test_a_document_with_only_a_part_is_taken_when_none_has_the_whole():
    texts = {"가": "복지카드의 월 사용 한도는 50만원이다.", "나": "한도를 넘으면 부서장 승인이 필요하다.", "다": "복지카드는 식당에서 쓸 수 있다."}
    def judged(first, second):
        return [{"name": "가", "verdict": first, "quote": "복지카드의 월 사용 한도는 50만원이다."},
                {"name": "나", "verdict": second, "quote": "한도를 넘으면 부서장 승인이 필요하다."},
                {"name": "다", "verdict": "part", "quote": "복지카드는 어디서나 쓸 수 있다."}]
    items = judged("answers", "part")
    assert source_docs.settle(items, texts) == ["가"]
    assert items[1]["problem"] == source_docs.PART_LEFT_OUT and items[2]["problem"] == source_docs.QUOTE_MISSING
    assert source_docs.settle(judged("part", "part"), texts) == ["가", "나"]
    assert source_docs.settle(judged("no", "no"), texts) == []


def test_reference_docs_are_found_written_and_then_scored(tmp_path, capsys):
    home, folder = tmp_path / "qa", make_folder(tmp_path / "docs")
    qa(home, "init")
    questions = tmp_path / "q.csv"
    write_questions(questions)
    qa(home, "dataset", "import", str(questions), "--name", "복지")
    judge = judge_by_document({
        ("복지규정.txt", "복지카드 한도"): {"verdict": "answers", "quote": "복지카드의 월 사용 한도는 50만원이며", "reason": "한도가 적혀 있음"},
        ("식당안내.txt", "복지카드 한도"): {"verdict": "part", "quote": "복지카드 한도는 식당에서 30만원", "reason": "지어낸 근거"},
        ("금리표.md", "대출 금리"): {"verdict": "answers", "quote": RATE_TEXT, "reason": "금리가 적혀 있음"},
    })
    capsys.readouterr()
    assert qa(home, "reference-docs", "복지", "--docs", str(folder), "--dry-run", judge=judge) == 0
    assert "질문지는 고치지 않았습니다" in capsys.readouterr().out
    assert not any(row["reference_docs"] for row in store.read_dataset(home, "복지"))
    asked = len(judge.calls)

    assert qa(home, "reference-docs", "복지", "--docs", str(folder), judge=judge) == 0
    out = capsys.readouterr().out
    assert len(judge.calls) == asked  # what was decided before is used again: the model is not asked twice
    rows = {row["id"]: row for row in store.read_dataset(home, "복지")}
    assert rows["a"]["reference_docs"] == ["복지규정.txt"]  # the made-up quote kept 식당안내 out
    assert rows["b"]["reference_docs"] == ["금리표.md"]
    assert rows["c"]["reference_docs"] == [] and rows["d"]["reference_docs"] == []
    assert all(row["status"] == "active" for row in rows.values())  # a person ran it
    assert sum("주차장" in prompt for prompt in judge.calls) == 3  # few documents: all of them are read
    assert "정답 문서를 찾은 문항 2건 / 3건" in out and "찾지 못한 문항 1건: d" in out and "확인이 필요한 문항 1건" in out
    assert not any("내년 기준금리" in prompt for prompt in judge.calls)  # a question with no answer has no document
    sheet = list(csv.DictReader((home / "reference-docs" / "복지.csv").open(encoding="utf-8-sig")))
    wrong = next(line for line in sheet if line["id"] == "a" and line["문서"] == "식당안내.txt")
    assert wrong["정답 문서로 넣음"] == "" and wrong["확인할 점"] == "근거로 든 문장이 문서에 없습니다."
    assert store.read_changes(home, "복지")[-1]["action"] == "reference-docs"

    assert qa(home, "reference-docs", "복지", "--docs", str(folder), judge=judge) == 0
    assert "이미 정답 문서가 적혀 있어 건너뛴 문항 2건" in capsys.readouterr().out

    answers = tmp_path / "answers.csv"
    with answers.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([["id", "question", "answer", "검색문서"],
                                      ["a", "복지카드 한도는 얼마인가요?", "50만원", "/srv/docs/규정/복지규정.txt;식당안내.txt"],
                                      ["b", "사내 대출 금리는?", "2%", "식당안내"]])
    assert qa(home, "run", "복지", "--answers", str(answers), "--metrics", "doc_recall,doc_precision", judge=judge) == 0
    summary = json.loads(next((home / "runs").glob("*/summary.json")).read_text(encoding="utf-8"))
    assert summary["metrics"]["doc_recall"]["mean"] == 0.5 and summary["metrics"]["doc_precision"]["mean"] == 0.25


def test_what_the_assistant_finds_waits_for_a_person(tmp_path, monkeypatch, capsys):
    home, folder = tmp_path / "qa", make_folder(tmp_path / "docs")
    qa(home, "init")
    questions = tmp_path / "q.csv"
    write_questions(questions)
    qa(home, "dataset", "import", str(questions), "--name", "복지")
    monkeypatch.setenv(store.AGENT_ENV, "1")
    judge = judge_by_document({("금리표.md", "대출 금리"): {"verdict": "answers", "quote": RATE_TEXT, "reason": "."}})
    assert qa(home, "reference-docs", "복지", "--docs", str(folder), "--id", "b", "--candidates", "0", judge=judge) == 0
    rows = {row["id"]: row for row in store.read_dataset(home, "복지")}
    assert rows["b"]["reference_docs"] == ["금리표.md"] and rows["b"]["status"] == "draft" and rows["a"]["status"] == "active"
    assert "검토 전" in capsys.readouterr().out
    assert len(judge.calls) == 3  # --candidates 0: every document was read


def test_reference_docs_needs_a_folder(tmp_path, capsys):
    home = tmp_path / "qa"
    qa(home, "init")
    questions = tmp_path / "q.csv"
    write_questions(questions)
    qa(home, "dataset", "import", str(questions), "--name", "복지")
    assert qa(home, "reference-docs", "복지", judge=judge_by_document({})) == 2
    assert qa(home, "reference-docs", "복지", "--docs", str(tmp_path / "없음"), judge=judge_by_document({})) == 2
    assert "찾을 수 없습니다" in capsys.readouterr().err


# ----- what a service brought, traced back to the source documents ---------

def traced(root, rows, names=None, overlap=0.6):
    resolver = source_docs.Resolver(source_docs.load_folder(root), names, overlap)
    totals = resolver.resolve_rows(rows)
    return resolver, totals


def test_a_passage_is_placed_by_its_text_whatever_the_service_calls_the_document(tmp_path):
    folder = make_folder(tmp_path / "docs")
    reshaped = "【복지규정】 제7조  복지카드의 월 사용 한도는 50만원이며,\n한도를 초과하면 부서장 승인이 필요합니다."  # reworded a little
    rows = [
        {"id": "a", "contexts": [LIMIT_TEXT, "구내식당은 11시 30분에 엽니다. 복지카드로 결제할 수 있습니다."],
         "context_ids": ["doc_01", "doc_07"]},
        {"id": "b", "contexts": [reshaped, "어느 문서에도 없는 글입니다. 전혀 다른 내용을 길게 적었습니다."],
         "context_ids": ["doc_01", "doc_99"]},
        {"id": "c", "contexts": [], "context_ids": ["doc_07", "금리표", "doc_55"]},  # names only
    ]
    resolver, totals = traced(folder, rows)
    assert rows[0]["context_ids"] == ["복지규정.txt", "식당안내.txt"] and rows[0]["service_context_ids"] == ["doc_01", "doc_07"]
    assert rows[1]["context_ids"] == ["복지규정.txt"]  # by shared characters; the passage found nowhere is left out
    assert rows[1]["doc_match"]["left_out"] == ["doc_99"] and rows[1]["doc_match"]["unknown"] == 1
    assert rows[2]["context_ids"] == ["식당안내.txt", "금리표.md"]  # by the learnt name, by the file name; doc_55 unknown
    assert resolver.names["learned"] == {"doc_01": "복지규정.txt", "doc_07": "식당안내.txt"}
    assert totals["items"] == 7 and totals["content"] == 3 and totals["learned"] == 1 and totals["name"] == 1
    again = [{"id": "a", **{key: rows[0][key] for key in ("contexts", "context_ids", "service_context_ids")}}]
    traced(folder, again)
    assert again[0]["context_ids"] == ["복지규정.txt", "식당안내.txt"]  # traced twice, the same answer
    strict = [{"id": "b", "contexts": [reshaped], "context_ids": ["x"]}]
    traced(folder, strict, overlap=0.99)
    assert strict[0]["context_ids"] == []


def test_text_found_in_several_documents_is_placed_by_the_name_or_left_out(tmp_path):
    folder = make_folder(tmp_path / "docs")
    shared = "이 문서의 내용은 인사부가 관리하며 문의는 내선 1234번으로 한다."
    for name in ("복지규정.txt", "개정규정.txt"):
        path = folder / "규정" / name
        path.write_text((path.read_text(encoding="utf-8") if path.exists() else "개정된 규정의 다른 본문입니다. ") + "\n" + shared,
                        encoding="utf-8")
    rows = [{"id": "a", "contexts": [shared], "context_ids": ["몰라"]},
            {"id": "b", "contexts": [LIMIT_TEXT, shared], "context_ids": ["R-1", "R-1"]},
            {"id": "c", "contexts": [shared, "한 개 더"], "context_ids": ["하나뿐"]}]
    _resolver, totals = traced(folder, rows)
    assert rows[0]["context_ids"] == [] and rows[0]["doc_match"]["several"] == 1
    assert rows[1]["context_ids"] == ["복지규정.txt", "복지규정.txt"]  # the name R-1 was learnt from the clear passage
    assert rows[2]["doc_match"]["unpaired"] and totals["unpaired_rows"] == 1  # two passages, one name: passages alone
    titled = [{"id": "d", "contexts": [shared], "context_ids": ["개정 규정 (인사부)"]}]
    traced(folder, titled)
    assert titled[0]["context_ids"] == ["개정규정.txt"]  # the same text in two documents: the service's title decides
    names = {"fixed": {"몰라": "개정규정.txt"}, "learned": {}}
    fixed = [{"id": "a", "contexts": [shared], "context_ids": ["몰라"]}]
    traced(folder, fixed, names)
    assert fixed[0]["context_ids"] == ["개정규정.txt"]  # what a person wrote comes first


def test_a_run_with_the_folder_scores_a_service_that_numbers_its_documents(tmp_path, capsys):
    home, folder = tmp_path / "qa", make_folder(tmp_path / "docs")
    qa(home, "init")
    questions = tmp_path / "q.csv"
    with questions.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows([["id", "질문", "정답문서"], ["a", "복지카드 한도는?", "복지규정.txt"],
                                      ["b", "대출 금리는?", "금리표.md"]])
    qa(home, "dataset", "import", str(questions), "--name", "복지")
    answers = tmp_path / "answers.jsonl"
    answers.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in [
        {"id": "a", "question": "복지카드 한도는?", "answer": "50만원",
         "contexts": [LIMIT_TEXT, "구내식당은 11시 30분에 엽니다. 복지카드로 결제할 수 있습니다."], "context_ids": ["17", "4"]},
        {"id": "b", "question": "대출 금리는?", "answer": "2%",
         "contexts": ["구내식당은 11시 30분에 엽니다. 복지카드로 결제할 수 있습니다.", RATE_TEXT, "원천문서에 없는 글을 서비스가 지어서 붙였습니다."],
         "context_ids": ["4", "9", "0"]},
    ]), encoding="utf-8")
    metrics_asked = "doc_recall,doc_precision,doc_mrr"
    assert qa(home, "run", "복지", "--answers", str(answers), "--metrics", metrics_asked, "--label", "번호서비스") == 0
    plain = json.loads(next((home / "runs").glob("*/summary.json")).read_text(encoding="utf-8"))
    assert plain["metrics"]["doc_recall"]["mean"] == 0.0  # by names alone nothing matches

    capsys.readouterr()
    out_dir = tmp_path / "traced"
    assert qa(home, "run", "복지", "--answers", str(answers), "--metrics", metrics_asked, "--label", "번호서비스",
              "--docs", str(folder), "--out", str(out_dir)) == 0
    out = capsys.readouterr().out
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["doc_recall"]["mean"] == 1.0 and summary["metrics"]["doc_precision"]["mean"] == 0.5
    assert summary["metrics"]["doc_mrr"]["mean"] == 0.75
    assert "글자 겹침으로 4" in out and "검색 점수에서 뺀 근거 1개 (질문 1건)" in out
    names = json.loads((home / "doc-names" / "번호서비스.json").read_text(encoding="utf-8"))
    assert names["learned"] == {"17": "복지규정.txt", "4": "식당안내.txt", "9": "금리표.md"} and names["fixed"] == {}
    assert "계산에서 뺀 근거: 1개" in (out_dir / "report.md").read_text(encoding="utf-8")

    plain_dir = next(path for path in (home / "runs").iterdir())
    capsys.readouterr()
    assert qa(home, "retrieval", str(plain_dir), "--docs", str(folder)) == 0  # a finished run, traced afterwards
    out = capsys.readouterr().out
    assert "| 정답 문서 재현율 (doc_recall) | 1.00 |" in out and "식당안내.txt" in out
