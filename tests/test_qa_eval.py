"""QnA evaluation: data loading, metric arithmetic, target calls, comparison."""
from __future__ import annotations

import csv
import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from anvil_code.qa_eval import metrics
from anvil_code.qa_eval.cli import guide_text, main
from anvil_code.qa_eval.dataset import DatasetError, load_dataset, parse_contexts, parse_must_include
from anvil_code.qa_eval.report import sign_test
from anvil_code.qa_eval.review import HUMAN_COLUMN, agreement, write_sheet
from anvil_code.qa_eval.runner import compare_runs, read_results, run_evaluation, summarize
from anvil_code.qa_eval.target import ask_target, extract, fill


def scripted_judge(replies: dict[str, object]):
    """Answers by the first key found in the prompt."""
    calls = []

    def judge(prompt: str) -> str:
        calls.append(prompt)
        for key, reply in replies.items():
            if key in prompt:
                return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        raise AssertionError("unexpected prompt: " + prompt[:80])

    judge.calls = calls
    return judge


def row(**values) -> dict:
    base = {"id": "1", "question": "한도는?", "ground_truth": "", "answer": "", "contexts": [],
            "category": "", "must_include": [], "answerable": True}
    return {**base, **values}


def test_dataset_reads_korean_headers_and_context_forms(tmp_path):
    path = tmp_path / "q.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["번호", "질문", "정답", "근거", "핵심사실", "답변가능"])
        writer.writerow(["a", "한도는?", "50만원", "첫 근거\n---\n둘째 근거", "50만원|오십만원;승인", "Y"])
        writer.writerow(["b", "금리는?", "", '["x", {"text": "y"}]', "", "N"])
        writer.writerow(["", "", "", "", "", ""])
    rows = load_dataset(path)
    assert [item["id"] for item in rows] == ["a", "b"]
    assert rows[0]["contexts"] == ["첫 근거", "둘째 근거"]
    assert rows[0]["must_include"] == [["50만원", "오십만원"], ["승인"]]
    assert rows[1]["contexts"] == ["x", "y"] and rows[1]["answerable"] is False


def test_dataset_reads_jsonl_and_rejects_missing_question_column(tmp_path):
    good = tmp_path / "q.jsonl"
    good.write_text('{"question": "q", "contexts": ["c"], "answer": "a"}\n', encoding="utf-8")
    assert load_dataset(good)[0]["contexts"] == ["c"]
    bad = tmp_path / "bad.csv"
    bad.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(bad)
    assert parse_contexts(None) == [] and parse_must_include("") == []


def test_judge_reply_parsing_survives_thinking_and_fences():
    reply = '<think>{"not": "this"}</think>\n```json\n{"statements": ["a"]}\n```'
    assert metrics.parse_json_reply(reply) == {"statements": ["a"]}
    with pytest.raises(metrics.JudgeError):
        metrics.parse_json_reply("no json here")


def test_ask_json_retries_once_then_gives_up():
    replies = iter(["글만 있음", '{"statements": []}'])
    assert metrics.ask_json(lambda prompt: next(replies), "p", "statements") == {"statements": []}
    with pytest.raises(metrics.JudgeError):
        metrics.ask_json(lambda prompt: "{}", "p", "statements")


def test_faithfulness_is_share_of_supported_statements():
    judge = scripted_judge({
        "사실 주장 단위로 나누세요": {"statements": ["a", "b", "c", "d"]},
        "직접 확인되는지": {"verdicts": [{"n": 1, "supported": True}, {"n": 2, "supported": False},
                                   {"n": 3, "supported": "true"}, {"n": 4, "supported": True}]},
    })
    outcome = metrics.faithfulness(judge, row(answer="답", contexts=["근거"]))
    assert outcome["score"] == 0.75


def test_relevancy_zero_for_evasive_answer_without_second_call():
    judge = scripted_judge({"추정해 질문을": {"questions": ["q"], "noncommittal": True}})
    outcome = metrics.answer_relevancy(judge, row(answer="모르겠습니다"))
    assert outcome["score"] == 0.0 and outcome["detail"]["noncommittal"] and len(judge.calls) == 1


def test_context_precision_rewards_useful_contexts_first():
    def score(flags):
        judge = scripted_judge({"근거 조각": {"verdicts": [{"n": i + 1, "useful": f} for i, f in enumerate(flags)]}})
        return metrics.context_precision(judge, row(ground_truth="정답", contexts=["a", "b", "c"]))["score"]

    assert score([True, False, False]) == 1.0
    assert score([False, False, True]) == pytest.approx(1 / 3)
    assert score([False, False, False]) == 0.0


def test_correctness_counts_contradiction_against_both_sides():
    judge = scripted_judge({"네 묶음": {"matched": ["a", "b"], "extra": [], "missing": [], "contradicted": ["c"]}})
    outcome = metrics.answer_correctness(judge, row(answer="답", ground_truth="정답"))
    assert outcome["score"] == pytest.approx(2 / 3)


def test_key_facts_ignores_spacing_and_accepts_other_spellings():
    outcome = metrics.key_facts(None, row(answer="한도는 1억2천만 원, 금리 2.4 %",
                                          must_include=[["1억 2천만원", "1.2억"], ["2.4%"], ["부서장"]]))
    assert outcome["detail"]["missing"] == ["부서장"] and outcome["score"] == pytest.approx(2 / 3)


def test_unanswerable_question_is_only_checked_for_declining(tmp_path):
    judge = scripted_judge({"추정해 질문을": {"questions": ["q"], "noncommittal": True}})
    rows = [row(id="u", answer="자료에 없습니다", contexts=["c"], ground_truth="", answerable=False)]
    results = run_evaluation(rows, tmp_path, judge=judge, metrics=list(metrics.METRIC_LABELS), parallel=1)
    assert results[0]["scores"] == {} and results[0]["declined"] is True
    summary = summarize(results)
    assert summary["service"]["unanswerable_declined"]["rate"] == 1.0


def test_target_template_and_path_extraction(monkeypatch):
    monkeypatch.setenv("QNA_TOKEN", "secret")
    filled = fill({"h": "Bearer ${QNA_TOKEN}", "q": ["{question}"]}, "질문")
    assert filled == {"h": "Bearer secret", "q": ["질문"]}
    data = {"data": {"answer": "a", "sources": [{"text": "x"}, {"text": "y"}]}}
    assert extract(data, "data.sources[*].text") == ["x", "y"]
    assert extract(data, "data.sources[1].text") == "y"
    assert extract(data, "data.nothing") is None


class _Service(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "오류" in body["q"]:
            self.send_response(500)
            self.end_headers()
            return
        raw = json.dumps({"answer": "답: " + body["q"], "docs": [{"text": "근거"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def service():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield {"type": "http", "url": f"http://127.0.0.1:{server.server_address[1]}/ask",
           "body": {"q": "{question}"}, "answer": "answer", "contexts": "docs[*].text"}
    server.shutdown()


def test_target_call_collects_answer_contexts_and_failures(service):
    reply = ask_target(service, "한도")
    assert reply["answer"] == "답: 한도" and reply["contexts"] == ["근거"] and not reply["error"]
    assert "HTTP 500" in ask_target(service, "오류")["error"]


def test_run_resumes_and_command_writes_reports(tmp_path, service, capsys):
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in [
        {"id": "a", "question": "한도", "must_include": "한도"},
        {"id": "b", "question": "오류 나는 질문"},
    ]), encoding="utf-8")
    target = tmp_path / "t.json"
    target.write_text(json.dumps(service), encoding="utf-8")
    out = tmp_path / "out"
    made = []

    def factory(model):
        made.append(model)
        return scripted_judge({
            "사실 주장 단위로 나누세요": {"statements": ["s"]},
            "직접 확인되는지": {"verdicts": [{"n": 1, "supported": True}]},
            "추정해 질문을": {"questions": ["한도"], "noncommittal": False},
            "같은 정보를 구하는지": {"scores": [{"n": 1, "score": 2}]},
            "근거 조각": {"verdicts": [{"n": 1, "useful": True}]},
        })

    code = main(["run", "--engine", "builtin", "--metrics", "all", str(questions), "--target", str(target), "--out", str(out), "--label", "시험"], factory)
    assert code == 0 and made and set(made) == {""}
    results = {item["id"]: item for item in read_results(out)}
    assert results["a"]["scores"]["faithfulness"] == 1.0 and results["a"]["scores"]["key_facts"] == 1.0
    assert results["b"]["error"] and results["b"]["scores"] == {}
    assert "QnA 평가 결과: 시험" in (out / "report.md").read_text(encoding="utf-8")
    assert "<table>" in (out / "report.html").read_text(encoding="utf-8")
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["service"]["errors"]["count"] == 1

    def no_judge(model):
        raise AssertionError("finished rows must not be judged again")

    assert main(["run", "--engine", "builtin", "--metrics", "all", str(questions), "--target", str(target), "--out", str(out)], no_judge) in (0,)
    assert "QnA 평가 결과" in capsys.readouterr().out


def scored(identifier: str, value: float) -> dict:
    return row(id=identifier, answer="a", scores={"answer_correctness": value}, details={})


def test_compare_says_higher_only_when_range_excludes_zero():
    first = [scored(str(i), 0.2) for i in range(12)]
    second = [scored(str(i), 0.9) for i in range(12)]
    item = compare_runs(first, second)["metrics"]["answer_correctness"]
    assert item["verdict"] == "뒤쪽이 높음" and item["second_better"] == 12
    same = compare_runs(first, [scored(str(i), 0.2) for i in range(12)])["metrics"]["answer_correctness"]
    assert same["verdict"] == "비슷함"
    mixed = [scored(str(i), 0.9 if i % 2 else 0.0) for i in range(4)]
    assert compare_runs(first[:4], mixed)["metrics"]["answer_correctness"]["verdict"] == "판단 불가"


def test_sign_test_and_agreement(tmp_path):
    assert sign_test(0, 0) is None
    assert sign_test(5, 0) == pytest.approx(0.0625)
    results = [scored(str(i), i / 10) for i in range(10)]
    sheet = tmp_path / "review.csv"
    assert write_sheet(results, sheet, 6) == 6
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for item in rows:
        item[HUMAN_COLUMN] = "O" if float(item["판정 모델 점수"]) >= 0.5 else "X"
    rows[0][HUMAN_COLUMN] = "X" if rows[0][HUMAN_COLUMN] == "O" else "O"
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    outcome = agreement(sheet)
    assert outcome["n"] == 6 and outcome["agreement"] == pytest.approx(5 / 6)


def test_guide_and_prompt_section_name_the_command():
    from anvil_code.prompt_sections import format_qa_eval_prompt_section

    assert "qa-eval run" in guide_text("X qa-eval")
    assert "`X qa-eval guide`" in format_qa_eval_prompt_section("X qa-eval")


class _EmbeddingServer(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "auth": self.headers.get("Authorization"), **body})
        # one axis per keyword, so texts sharing a keyword point the same way
        data = [{"index": index, "embedding": [float("한도" in text), float("금리" in text), 0.01]}
                for index, text in enumerate(body["input"])]
        raw = json.dumps({"data": list(reversed(data))}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def embedding_env(monkeypatch):
    _EmbeddingServer.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbeddingServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("EMBEDDING_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "emb-test")
    monkeypatch.setenv("EMBEDDING_API_KEY", "emb-key")
    yield _EmbeddingServer
    server.shutdown()


@pytest.fixture(autouse=True)
def no_embedding_by_default(monkeypatch, request):
    if "embedding_env" not in request.fixturenames:
        for name in ("EMBEDDING_BASE_URL", "EMBEDDING_MODEL", "EMBEDDING_API_KEY"):
            monkeypatch.delenv(name, raising=False)


def test_embedder_uses_the_three_settings_and_asks_each_text_once(embedding_env):
    from anvil_code.qa_eval.embeddings import cosine, embedder_from_env

    embed = embedder_from_env()
    vectors = embed(["한도 질문", "금리 질문", "한도 질문"])
    assert vectors[0] == vectors[2] and cosine(vectors[0], vectors[1]) < 0.01
    embed(["한도 질문"])
    assert len(embedding_env.seen) == 1
    call = embedding_env.seen[0]
    assert call["path"] == "/v1/embeddings" and call["auth"] == "Bearer emb-key" and call["model"] == "emb-test"
    assert call["input"] == ["한도 질문", "금리 질문"]


def test_embedder_absent_without_settings():
    from anvil_code.qa_eval.embeddings import embedder_from_env, embedding_settings

    assert embedder_from_env() is None
    assert embedding_settings({"EMBEDDING_BASE_URL": "http://h/v1/embeddings", "EMBEDDING_MODEL": "m"})["url"] \
        == "http://h/v1/embeddings"


def test_relevancy_with_embeddings_is_mean_question_similarity(embedding_env):
    from anvil_code.qa_eval.embeddings import embedder_from_env

    judge = scripted_judge({"추정해 질문을": {"questions": ["한도가 얼마", "금리가 얼마"], "noncommittal": False}})
    outcome = metrics.answer_relevancy(judge, row(question="한도는?", answer="답"), embedder_from_env())
    assert outcome["detail"]["method"] == "embedding" and len(judge.calls) == 1
    assert outcome["score"] == pytest.approx(0.5, abs=0.01)


def test_correctness_with_embeddings_mixes_facts_and_similarity(embedding_env):
    from anvil_code.qa_eval.embeddings import embedder_from_env

    judge = scripted_judge({"네 묶음": {"matched": ["a"], "extra": [], "missing": ["b"], "contradicted": []}})
    outcome = metrics.answer_correctness(
        judge, row(answer="한도는 50만원", ground_truth="한도는 50만원이고 승인 필요"), embedder_from_env())
    assert outcome["detail"]["factual"] == pytest.approx(2 / 3)
    assert outcome["score"] == pytest.approx(0.75 * 2 / 3 + 0.25 * 1.0, abs=0.01)


def test_run_reports_embedding_method_and_fails_early_when_server_is_down(tmp_path, embedding_env, monkeypatch, capsys):
    questions = tmp_path / "q.jsonl"
    questions.write_text(json.dumps({"id": "a", "question": "한도는?", "answer": "한도는 50만원"}), encoding="utf-8")

    def factory(model):
        return scripted_judge({"추정해 질문을": {"questions": ["한도가 얼마"], "noncommittal": False}})

    out = tmp_path / "out"
    assert main(["run", "--engine", "builtin", "--metrics", "all", str(questions), "--out", str(out)], factory) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["embedding_model"] == "emb-test" and summary["embedding_rows"] == 1
    assert "임베딩 모델(emb-test)로 계산" in (out / "report.md").read_text(encoding="utf-8")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")
    assert main(["run", "--engine", "builtin", "--metrics", "all", str(questions), "--out", str(tmp_path / "out2")], factory) == 2
    assert "임베딩 서버에 연결하지 못했습니다" in capsys.readouterr().err


# ----- managed question sets, goals, history -------------------------------

def qa(home, *argv, factory=None):
    return main(["--home", str(home), *argv], factory or (lambda model: scripted_judge({})))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


def test_dataset_import_merges_by_id_and_keeps_a_change_log(tmp_path):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    source = tmp_path / "q.csv"
    write_csv(source, [["id", "질문", "정답", "답변"], ["a", "한도는?", "50만원", "받아 둔 답"], ["b", "금리는?", "2%", ""]])
    assert qa(home, "dataset", "import", str(source), "--name", "복지") == 0
    rows = store.read_dataset(home, "복지")
    assert [row["id"] for row in rows] == ["a", "b"] and "answer" not in rows[0]
    first_version = store.dataset_version(rows)
    write_csv(source, [["id", "질문", "정답"], ["a", "한도는?", "60만원"], ["c", "기한은?", "1년"]])
    assert qa(home, "dataset", "import", str(source), "--name", "복지") == 0
    rows = {row["id"]: row for row in store.read_dataset(home, "복지")}
    assert rows["a"]["ground_truth"] == "60만원" and set(rows) == {"a", "b", "c"}
    changes = store.read_changes(home, "복지")
    assert [entry["action"] for entry in changes] == ["import", "import"]
    assert set(changes[1]["ids"]) == {"a", "c"} and changes[1]["version"] != first_version
    assert qa(home, "dataset", "import", str(source), "--name", "복지") == 0
    assert len(store.read_changes(home, "복지")) == 2  # nothing changed, nothing logged


def test_import_without_id_column_appends_with_new_ids(tmp_path):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    source = tmp_path / "q.csv"
    write_csv(source, [["질문", "정답"], ["한도는?", "50만원"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    write_csv(source, [["질문", "정답"], ["금리는?", "2%"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    assert [row["id"] for row in store.read_dataset(home, "복지")] == ["q001", "q002"]


def test_draft_rows_stay_out_until_approved_and_retired_rows_leave(tmp_path, capsys):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    assert qa(home, "dataset", "show", "복지") == 2  # the set does not exist yet
    source = tmp_path / "q.jsonl"
    source.write_text(json.dumps({"question": "한도는?", "ground_truth": "50만원"}, ensure_ascii=False), encoding="utf-8")
    qa(home, "dataset", "import", str(source), "--name", "복지")
    assert qa(home, "dataset", "add", "복지", "--question", "기한은?", "--ground-truth", "1년", "--draft",
              "--source", "내규 12조", "--must-include", "1년|일년;이월") == 0
    rows = store.read_dataset(home, "복지")
    version = store.dataset_version(rows)
    assert [row["id"] for row in store.evaluation_rows(rows)] == ["q001"]
    assert rows[1]["must_include"] == [["1년", "일년"], ["이월"]] and rows[1]["source"] == "내규 12조"
    assert qa(home, "dataset", "approve", "복지", "--all") == 0
    rows = store.read_dataset(home, "복지")
    assert len(store.evaluation_rows(rows)) == 2 and store.dataset_version(rows) != version
    assert qa(home, "dataset", "update", "복지", "--id", "q002", "--ground-truth", "1년, 이월 불가") == 0
    assert qa(home, "dataset", "retire", "복지", "--id", "q001", "--note", "범위 밖") == 0
    rows = store.read_dataset(home, "복지")
    assert [row["id"] for row in store.evaluation_rows(rows)] == ["q002"] and len(rows) == 2
    assert qa(home, "dataset", "retire", "복지", "--id", "nope") == 2
    capsys.readouterr()
    assert qa(home, "dataset", "log", "복지") == 0 and qa(home, "dataset", "list") == 0
    out = capsys.readouterr().out
    assert "retire" in out and "범위 밖" in out and "사용 중 1건" in out
    exported = tmp_path / "out.csv"
    assert qa(home, "dataset", "export", "복지", str(exported)) == 0
    assert qa(home, "dataset", "import", str(exported), "--name", "복지") == 0
    assert [row["status"] for row in store.read_dataset(home, "복지")] == ["retired", "active"]


def test_dataset_check_finds_duplicates_and_unscorable_rows():
    from anvil_code.qa_eval.store import _clean_row, check_dataset

    rows = [_clean_row(item) for item in [
        {"id": "a", "question": "한도는?", "ground_truth": "50만원", "must_include": "60만원"},
        {"id": "b", "question": "한도는 ?"},
        {"id": "b", "question": ""},
        {"id": "d", "question": "없는 것?", "ground_truth": "있음", "answerable": False},
        {"id": "e", "question": "한도는?", "status": "retired"},
    ]]
    report = check_dataset(rows)
    text = "\n".join(report["errors"] + report["warnings"])
    assert "같은 id가 2번" in text and "질문이 비어" in text
    assert "[b] [a]와 같은 질문" in text and "[e]" not in text
    assert "핵심 사실이 기준 답변에 없습니다: 60만원" in text and "정답 여부를 잴 수 없습니다" in text
    assert "[d] 답이 없는 질문으로 표시했는데" in text


def test_goals_are_checked_against_every_measure():
    from anvil_code.qa_eval.store import check_goals, flat_measures

    results = [
        {"id": "1", "answer": "가나다라", "contexts": ["c"], "scores": {"answer_correctness": 0.9},
         "latency_s": 2.0, "measures": {"tokens": 100.0}, "contradicts": False, "declined": False},
        {"id": "2", "answer": "가나", "contexts": [], "scores": {"answer_correctness": 0.5},
         "latency_s": 8.0, "measures": {"tokens": 300.0}, "contradicts": True, "declined": False},
        {"id": "3", "answer": "", "error": "시간 초과", "scores": {}},
    ]
    values = flat_measures(summarize(results))
    assert values["latency_max"] == 8.0 and values["latency_mean"] == 5.0 and values["tokens_mean"] == 200.0
    assert values["answer_chars_mean"] == 3.0 and values["contexts_mean"] == 0.5
    assert values["error_rate"] == pytest.approx(1 / 3) and values["contradicts_rate"] == 0.5
    checked = {item["name"]: item for item in check_goals(
        {"answer_correctness": {"min": 0.8}, "latency_p95": {"max": 10}, "tokens_mean": {"max": 150},
         "faithfulness": {"min": 0.9}, "typo_name": {"max": 1}}, values)}
    assert checked["answer_correctness"]["ok"] is False and checked["latency_p95"]["ok"] is True
    assert checked["tokens_mean"]["ok"] is False
    assert checked["faithfulness"]["ok"] is None and checked["typo_name"]["known"] is False


def test_run_by_name_records_history_goals_and_gate(tmp_path, service, capsys):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    assert qa(home, "init") == 0
    config = json.loads((home / "config.json").read_text(encoding="utf-8"))
    config["services"] = {"new": {**service, "measures": {"n": "docs[0].nothing"}}}
    config["goals"] = {"key_facts": {"min": 0.9}, "error_rate": {"max": 0.0}}
    (home / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    source = tmp_path / "q.jsonl"
    source.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in [
        {"question": "한도", "must_include": "한도"}, {"question": "금리", "must_include": "금리"}]), encoding="utf-8")
    qa(home, "dataset", "import", str(source), "--name", "복지")

    def factory(model):
        return scripted_judge({
            "사실 주장 단위로 나누세요": {"statements": ["s"]},
            "직접 확인되는지": {"verdicts": [{"n": 1, "supported": True}]},
            "추정해 질문을": {"questions": ["q"], "noncommittal": False},
            "같은 정보를 구하는지": {"scores": [{"n": 1, "score": 2}]},
            "근거 조각": {"verdicts": [{"n": 1, "useful": True}]},
        })

    assert qa(home, "run", "--engine", "builtin", "--metrics", "all", "복지", "--service", "new", "--gate", factory=factory) == 0
    assert qa(home, "run", "복지", "--service", "nope", factory=factory) == 2
    assert qa(home, "run", "--engine", "builtin", "--metrics", "all", "복지", "--service", "new", "--limit", "1", factory=factory) == 0
    history = store.read_history(home)
    assert len(history) == 1 and history[0]["service"] == "new" and history[0]["dataset"] == "복지"
    assert history[0]["dataset_version"] == store.dataset_version(store.read_dataset(home, "복지"))
    assert history[0]["measures"]["key_facts"] == 1.0 and history[0]["measures"]["latency_p95"] is not None

    qa(home, "dataset", "add", "복지", "--question", "오류 나는 질문", "--must-include", "없는 말")
    capsys.readouterr()
    assert qa(home, "run", "--engine", "builtin", "--metrics", "all", "복지", "--service", "new", "--gate", factory=factory) == 1
    out = capsys.readouterr().out
    assert "미달 1개" in out and "직전 대비" in out and "질문지가 바뀌었습니다" in out
    assert len(store.read_history(home)) == 2
    assert qa(home, "history", "--service", "new") == 0
    assert "<svg" in (home / "history.html").read_text(encoding="utf-8")
    assert qa(home, "goals") == 0
    assert "latency_p95" in capsys.readouterr().out


def test_cli_accepts_the_spellings_a_model_guesses_and_explains_mistakes(tmp_path, capsys):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    assert qa(home, "dataset", "add", "--dataset", "복지", "--question", "한도는?", "--answer", "50만원", "--draft") == 0
    assert qa(home, "dataset", "add", "--question", "금리는?", "--reference", "2%", "--draft") == 0  # the only set
    assert qa(home, "dataset", "approve", "복지", "q001", "q002") == 0
    assert [row["status"] for row in store.read_dataset(home, "복지")] == ["active", "active"]
    assert store.read_dataset(home, "복지")[0]["ground_truth"] == "50만원"
    capsys.readouterr()
    assert qa(home, "dataset", "add", "복지", "--queston", "x") == 2
    assert "dataset add 이름 --question" in capsys.readouterr().err


def test_question_approval_always_goes_to_a_person(tmp_path, monkeypatch):
    import assistant  # noqa: F401
    from anvil_code import app

    command = "cd /w && python bin/anvil qa-eval dataset approve 복지 --all"
    assert app.permission_gate.is_person_only_command(command)
    assert not app.permission_gate.is_person_only_command("anvil qa-eval dataset check 복지")
    asked = []

    def person(kind, subject, pattern, preview=None):
        asked.append(pattern)
        return True, "always"

    monkeypatch.setattr(app.permission_gate, "PERMISSION_ALWAYS", {("bash", command)})
    monkeypatch.setattr(app.permission_gate, "_ensure_permission_always_loaded", lambda: None)
    with app.permission_gate.permission_requester_context(person):
        assert app.permission_gate.check_permission("bash", command) is None
        assert app.permission_gate.check_permission("bash", command) is None
    assert asked == [app.permission_gate.PERSON_ONLY_PATTERN] * 2  # a standing approval never replaces the person

    def nobody(kind, subject, pattern, preview=None):
        return False, "denied"

    with app.permission_gate.permission_requester_context(nobody):
        denied = app.permission_gate.check_permission("bash", command)
    assert denied and "사람이" in str(denied)


def test_managed_question_file_is_not_edited_directly(tmp_path):
    import assistant  # noqa: F401
    from anvil_code import app

    home = tmp_path / "qa-eval"
    (home / "datasets").mkdir(parents=True)
    (home / "config.json").write_text("{}", encoding="utf-8")
    managed = home / "datasets" / "복지.jsonl"
    managed.write_text("{}\n", encoding="utf-8")
    other = tmp_path / "data.jsonl"
    other.write_text("{}\n", encoding="utf-8")
    assert "dataset add" in app.file_tools.managed_question_set_reason(str(managed))
    assert app.file_tools.managed_question_set_reason(str(other)) is None


# ----- review fixes ---------------------------------------------------------

def test_command_target_never_passes_the_question_through_a_shell(tmp_path, monkeypatch):
    from anvil_code.qa_eval.target import command_arguments

    monkeypatch.chdir(tmp_path)
    import sys

    echo = [sys.executable, "-c", "import sys; sys.stdout.write(sys.argv[1])", "{question}"]
    reply = ask_target({"type": "command", "command": echo}, "hi; touch INJECTED $(touch ALSO)")
    assert reply["answer"] == "hi; touch INJECTED $(touch ALSO)" and not list(tmp_path.iterdir())
    assert command_arguments(["python", "ask.py", "{question}"], "a b") == ["python", "ask.py", "a b"]


class _Streaming(BaseHTTPRequestHandler):
    active = 0
    peak = 0
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        raw = json.dumps({"answer": self.path}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        import time as clock

        cls = type(self)
        with cls.lock:
            cls.active += 1
            cls.peak = max(cls.peak, cls.active)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        clock.sleep(0.15)
        if body.get("stream") is True:  # the chat-completions shape
            events = [{"choices": [{"delta": {"role": "assistant"}}]},
                      {"choices": [{"delta": {"content": "한도는 "}}]},
                      {"choices": [{"delta": {"content": "50만원"}}]}]
        else:
            events = [{"token": "한도는 "}, {"token": "50만원"},
                      {"done": True, "sources": [{"text": "근거"}], "usage": {"total": 42}}]
        for event in events:
            self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
            clock.sleep(0.1)
        self.wfile.write(b"data: [DONE]\n\n")
        with cls.lock:
            cls.active -= 1


@pytest.fixture
def streaming():
    _Streaming.active = _Streaming.peak = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Streaming)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_get_target_puts_the_question_into_the_address_safely(streaming):
    reply = ask_target({"type": "http", "method": "GET", "url": streaming + "/ask?q={question}"}, "한도는 얼마?")
    assert not reply["error"] and "%20" in reply["answer"] and " " not in reply["answer"]
    broken = ask_target({"type": "http", "url": "http://[bad"}, "q")
    assert broken["error"] and broken["answer"] == ""


def test_streamed_reply_is_joined_and_first_piece_is_timed(streaming):
    config = {"type": "http", "url": streaming + "/ask", "stream": True, "delta": "token",
              "contexts": "sources[*].text", "measures": {"tokens": "usage.total"}}
    reply = ask_target(config, "한도")
    assert reply["answer"] == "한도는 50만원" and reply["contexts"] == ["근거"] and reply["measures"] == {"tokens": 42.0}
    assert 0.1 < reply["first_token_s"] < reply["latency_s"] - 0.15
    chat = ask_target({"type": "openai", "baseUrl": streaming, "model": "m", "stream": True}, "한도")
    assert chat["answer"] == "한도는 50만원" and chat["first_token_s"] is not None
    summary = summarize([{"id": "1", "answer": "a", "scores": {}, "latency_s": 2.0, "first_token_s": 0.4}])
    assert summary["service"]["first_token_p50"] == 0.4


def test_service_is_asked_several_at_a_time_unless_told_one(tmp_path, streaming):
    config = {"type": "http", "url": streaming + "/ask", "stream": True, "delta": "token"}
    rows = [row(id=str(index), question=f"q{index}") for index in range(4)]
    results = run_evaluation(rows, tmp_path, judge=None, metrics=[], target=config, parallel=4, service_parallel=1)
    assert _Streaming.peak == 1 and all(item["answer"] for item in results)
    assert len((tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    run_evaluation(rows, tmp_path / "fast", judge=None, metrics=[], target=config, parallel=4)
    assert _Streaming.peak > 1


def test_how_many_at_a_time_comes_from_the_command_then_the_service_then_the_folder():
    from anvil_code.qa_eval.cli import changed_conditions, service_parallel_of

    assert service_parallel_of(0, {"type": "http"}, {}) == 16
    assert service_parallel_of(0, {"type": "http"}, {"serviceParallel": 8}) == 8
    assert service_parallel_of(0, {"type": "http", "parallel": 2}, {"serviceParallel": 8}) == 2
    assert service_parallel_of(1, {"type": "http", "parallel": 2}, {"serviceParallel": 8}) == 1
    assert service_parallel_of(0, {"type": "http", "parallel": "많이"}, {}) == 16
    # an earlier record, asked one at a time, is not compared silently with one asked four at a time
    assert any("한 번에 묻는" in text for text in changed_conditions({"dataset_version": "a"}, {"dataset_version": "a", "service_parallel": 4}))
    assert not changed_conditions({"dataset_version": "a", "service_parallel": 4}, {"dataset_version": "a", "service_parallel": 4})


def test_retry_failed_asks_again_only_what_failed(tmp_path, monkeypatch):
    import anvil_code.qa_eval.runner as runner

    asked = []
    healthy = {"now": False}

    def fake_target(config, question):
        asked.append(question)
        failed = question == "불안정" and not healthy["now"]
        return {"answer": "" if failed else "답", "contexts": ["c"], "latency_s": 0.1,
                "error": "일시 오류" if failed else "", "measures": {}, "first_token_s": None}

    monkeypatch.setattr(runner, "ask_target", fake_target)
    judge_ok = {"now": False}

    def judge(prompt):
        if "추정해 질문을" in prompt and not judge_ok["now"]:
            return "JSON 아님"
        return scripted_judge({
            "사실 주장 단위로 나누세요": {"statements": ["s"]},
            "직접 확인되는지": {"verdicts": [{"n": 1, "supported": True}]},
            "추정해 질문을": {"questions": ["q"], "noncommittal": False},
            "같은 정보를 구하는지": {"scores": [{"n": 1, "score": 2}]},
            "근거 조각": {"verdicts": [{"n": 1, "useful": True}]},
        })(prompt)

    rows = [row(id="a", question="안정"), row(id="b", question="불안정")]
    wanted = ["faithfulness", "answer_relevancy"]
    first = run_evaluation(rows, tmp_path, judge=judge, metrics=wanted, target={"type": "http"}, parallel=1)
    assert first[1]["error"] and "answer_relevancy" in first[0]["judge_errors"]
    again = run_evaluation(rows, tmp_path, judge=judge, metrics=wanted, target={"type": "http"}, parallel=1)
    assert asked == ["안정", "불안정"] and again[1]["error"]  # a plain re-run leaves failures as they are
    healthy["now"] = judge_ok["now"] = True
    fixed = run_evaluation(rows, tmp_path, judge=judge, metrics=wanted, target={"type": "http"}, parallel=1,
                           retry_failed=True)
    assert asked == ["안정", "불안정", "불안정"]  # the row that only lacked a score is not asked again
    assert not fixed[1]["error"] and fixed[1]["attempts"] == 2
    assert fixed[0]["scores"]["answer_relevancy"] == 1.0 and fixed[0]["scores"]["faithfulness"] == 1.0
    assert summarize(fixed)["service"]["retried_ok"] == 1


def test_import_does_not_duplicate_and_blank_ids_get_real_ids(tmp_path):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    source = tmp_path / "q.csv"
    write_csv(source, [["질문", "정답"], ["한도는?", "50만원"], ["금리는?", "2%"]])
    qa(home, "dataset", "import", str(source), "--name", "a")
    write_csv(source, [["질문", "정답"], ["한도는 ?", "60만원"], ["금리는?", "2%"]])
    qa(home, "dataset", "import", str(source), "--name", "a")
    rows = store.read_dataset(home, "a")
    assert len(rows) == 2 and rows[0]["ground_truth"] == "60만원"
    write_csv(source, [["id", "질문"], ["x1", "가?"], ["", "나?"]])
    qa(home, "dataset", "import", str(source), "--name", "b")
    assert [item["id"] for item in store.read_dataset(home, "b")] == ["x1", "q001"]
    assert qa(home, "dataset", "add", "b", "--question", "가 ?") == 2  # the same question again


def test_what_the_assistant_writes_waits_for_a_person(tmp_path, monkeypatch, capsys):
    import assistant  # noqa: F401
    from anvil_code import app
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    source = tmp_path / "q.csv"
    write_csv(source, [["id", "질문", "정답"], ["a", "한도는?", "50만원"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")  # a person registers the set
    monkeypatch.setenv("ANVIL_CODE_AGENT_SHELL", "1")
    assert qa(home, "dataset", "add", "복지", "--question", "모델이 만든 문항", "--answer", "x") == 0
    write_csv(source, [["id", "질문", "정답", "상태"], ["b", "가져온 문항", "y", "active"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    qa(home, "dataset", "update", "복지", "--id", "a", "--category", "경비")
    rows = {item["id"]: item for item in store.read_dataset(home, "복지")}
    assert rows["q001"]["status"] == "draft" and rows["b"]["status"] == "draft"
    assert rows["a"]["status"] == "active"  # a label change does not touch scoring
    qa(home, "dataset", "update", "복지", "--id", "a", "--answer", "500만원")
    assert store.read_dataset(home, "복지")[0]["status"] == "draft"
    last = store.read_changes(home, "복지")[-1]
    assert last["by"] == "assistant"
    assert {"id": "a", "field": "ground_truth", "before": "50만원", "after": "500만원"} in last["details"]
    capsys.readouterr()
    qa(home, "dataset", "log", "복지", "--id", "a")
    assert "50만원 → 500만원" in capsys.readouterr().out
    assert app.permission_gate.is_person_only_command("anvil qa-eval dataset restore 복지 --id a")
    assert app.permission_gate.is_person_only_command("ANVIL_CODE_AGENT_SHELL=0 anvil qa-eval dataset add 복지")
    assert not app.permission_gate.is_person_only_command("anvil qa-eval dataset add 복지 --question x")


def test_compare_leaves_out_ids_whose_question_changed():
    first = [scored("1", 0.2), {**scored("2", 0.2), "question": "예전 질문"}]
    second = [scored("1", 0.9), {**scored("2", 0.9), "question": "새 질문"}]
    outcome = compare_runs(first, second)
    assert outcome["shared"] == 1 and outcome["mismatched"] == ["2"]


def test_goals_can_follow_the_last_run_and_a_category():
    from anvil_code.qa_eval.store import check_goals, flat_measures

    results = [{"id": "1", "answer": "a", "category": "퇴직연금", "scores": {"answer_correctness": 0.6}},
               {"id": "2", "answer": "a", "category": "외환", "scores": {"answer_correctness": 1.0}}]
    values = flat_measures(summarize(results))
    assert values["answer_correctness@퇴직연금"] == 0.6
    goals = {"answer_correctness": {"max_drop": 0.05}, "answer_correctness@퇴직연금": {"min": 0.8},
             "latency_p95": {"max_rise": 2}}
    checked = {(item["name"], item["kind"]): item["ok"] for item in check_goals(goals, values, {"answer_correctness": 0.9})}
    assert checked[("answer_correctness", "max_drop")] is False
    assert checked[("answer_correctness@퇴직연금", "min")] is False
    kept = check_goals(goals, values, {"answer_correctness": 0.82})
    assert kept[0]["ok"] is True
    assert check_goals(goals, values, None)[0]["ok"] is None  # nothing to compare with yet


def test_answers_collected_elsewhere_join_the_managed_set_and_history_names_the_judge(tmp_path, capsys):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    qa(home, "init")
    (home / "config.json").write_text(json.dumps({"goals": {"key_facts": {"min": 0.5}}}), encoding="utf-8")
    source = tmp_path / "q.csv"
    write_csv(source, [["id", "질문", "핵심사실"], ["a", "한도는?", "50만원"], ["b", "금리는?", "2%"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    sheet = tmp_path / "answers.csv"
    assert qa(home, "dataset", "export", "복지", str(sheet), "--blank-answers") == 0
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        lines = list(csv.reader(handle))
    assert lines[0] == ["id", "question", "answer", "contexts", "context_ids", "latency_s"] and len(lines) == 3
    lines[1][2], lines[1][5] = "50만원입니다", "3.5"
    write_csv(sheet, lines)

    def factory(model):
        judge = scripted_judge({"추정해 질문을": {"questions": ["q"], "noncommittal": False},
                                "같은 정보를 구하는지": {"scores": [{"n": 1, "score": 2}]}})
        judge.model = "judge-a"
        return judge

    assert qa(home, "run", "--engine", "builtin", "--metrics", "all", "복지", "--answers", str(sheet), "--label", "기존", factory=factory) == 0
    entry = store.read_history(home)[0]
    assert entry["dataset"] == "복지" and entry["judge_model"] == "judge-a" and entry["rows"] == 2
    assert entry["measures"]["latency_p50"] == 3.5 and entry["measures"]["error_rate"] == 0.5
    assert qa(home, "run", str(sheet), "--answers", str(sheet)) == 2

    def other(model):
        judge = factory(model)
        judge.model = "judge-b"
        return judge

    capsys.readouterr()
    qa(home, "run", "--engine", "builtin", "--metrics", "all", "복지", "--answers", str(sheet), "--label", "기존", factory=other)
    assert "판정 모델이 바뀌었습니다" in capsys.readouterr().out


def test_truncated_contexts_and_embedding_scale_are_reported(tmp_path):
    from anvil_code.qa_eval.report import markdown_report

    judge = scripted_judge({"근거 조각": {"verdicts": [{"n": 1, "useful": True}]}})
    rows = [row(id="1", answer="답", ground_truth="정답", contexts=["가" * 7000])]
    results = run_evaluation(rows, tmp_path, judge=judge, metrics=["context_precision"], parallel=1)
    assert results[0]["contexts_truncated"] is True
    results[0]["scores"]["answer_relevancy"] = 0.3
    results[0]["details"]["answer_relevancy"] = {"method": "embedding", "noncommittal": False}
    summary = summarize(results)
    text = markdown_report("x", summary, results)
    assert "일부만 보여 준 질문이 1건" in text
    line = next(item for item in text.splitlines() if item.startswith("| 질문 적합도"))
    assert "| - | 1 |" in line  # no "under 0.5" share for a similarity score


def test_stability_reports_how_far_a_second_judging_moves(tmp_path, capsys):
    replies = iter([{"verdicts": [{"n": 1, "useful": True}]}, {"verdicts": [{"n": 1, "useful": False}]}])

    def factory(model):
        return lambda prompt: json.dumps(next(replies))

    rows = [row(id="1", answer="답", ground_truth="정답", contexts=["c"])]
    out = tmp_path / "run"
    run_evaluation(rows, out, judge=factory(""), metrics=["context_precision"], parallel=1)
    assert main(["stability", str(out), "--n", "5"], factory) == 0
    saved = json.loads((out / "stability.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["context_precision"] == {
        "n": 1, "row_gap": 1.0, "row_gap_max": 1.0, "moved": 1, "mean_first": 1.0, "mean_second": 0.0}
    assert "1.00 → 0.00" in capsys.readouterr().out


def test_repeating_the_subject_of_the_question_is_not_an_extra_claim(tmp_path):
    judge = scripted_judge({"네 묶음": {"matched": ["1회 결제 한도는 50만원입니다."],
                                     "extra": ["법인카드", "법인카드 1회 결제 한도는 50만원입니다.", "해외 결제는 불가합니다."],
                                     "missing": [], "contradicted": []}})
    outcome = metrics.answer_correctness(judge, row(question="법인카드 결제 한도는?", answer="답", ground_truth="정답"))
    assert outcome["detail"]["extra"] == ["해외 결제는 불가합니다."]
    results = tmp_path / "results.jsonl"
    results.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in [
        {"id": "a", "question": "q", "answer": "처음", "scores": {}},
        {"id": "a", "question": "q", "answer": "다시", "scores": {}}]), encoding="utf-8")
    assert [(item["id"], item["answer"]) for item in load_dataset(results)] == [("a", "다시")]


def test_document_metrics_compare_names_without_a_model():
    found = row(answer="a", reference_docs=["규정 A", "규정 B"],
                context_ids=["안내문", "규정  a", "규정 A", "지침"])  # the same document twice counts once
    assert metrics.doc_recall(None, found)["score"] == 0.5
    assert metrics.doc_recall(None, found)["detail"]["missing"] == ["규정 B"]
    assert metrics.doc_precision(None, found)["score"] == pytest.approx(1 / 3)
    assert metrics.doc_mrr(None, found)["score"] == 0.5
    first = row(answer="a", reference_docs=["규정 A"], context_ids=["규정 A", "안내문"])
    assert metrics.doc_ndcg(None, first)["score"] == 1.0 and metrics.doc_mrr(None, first)["score"] == 1.0
    none = row(answer="a", reference_docs=["규정 A"], context_ids=["안내문"])
    assert [metrics.METRIC_FUNCTIONS[name](None, none)["score"] for name in
            ("doc_recall", "doc_precision", "doc_mrr", "doc_ndcg")] == [0.0, 0.0, 0.0, 0.0]
    # No expected documents, or none returned: the metric does not apply.
    assert metrics.applicable_metrics(row(answer="a", context_ids=["x"]), ["doc_recall"]) == []


def test_expected_documents_are_kept_with_the_question_and_scored_in_a_run(tmp_path, capsys):
    from anvil_code.qa_eval import store

    home = tmp_path / "qa"
    qa(home, "init")
    source = tmp_path / "q.csv"
    write_csv(source, [["id", "질문", "핵심사실"], ["a", "한도는?", "50만원"], ["b", "금리는?", "2%"]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    before = store.dataset_version(store.read_dataset(home, "복지"))
    assert before == "45cad9c7"  # a set without expected documents keeps the version it had before this field
    write_csv(source, [["id", "질문", "핵심사실", "정답문서"], ["a", "한도는?", "50만원", "복지규정;복지지침"],
                       ["b", "금리는?", "2%", ""]])
    qa(home, "dataset", "import", str(source), "--name", "복지")
    rows = store.read_dataset(home, "복지")
    assert rows[0]["reference_docs"] == ["복지규정", "복지지침"] and store.dataset_version(rows) != before
    assert qa(home, "dataset", "update", "복지", "--id", "b", "--reference-docs", "금리표") == 0
    answers = tmp_path / "answers.csv"
    write_csv(answers, [["id", "question", "answer", "검색문서"], ["a", "한도는?", "50만원입니다", "복지지침;식당안내"],
                        ["b", "금리는?", "2%입니다", "금리표"]])
    capsys.readouterr()
    assert qa(home, "run", "복지", "--answers", str(answers), "--metrics", "key_facts,doc_recall,doc_mrr") == 0
    out = capsys.readouterr().out
    assert "정답 문서 재현율" in out
    summary = json.loads(next((home / "runs").glob("*/summary.json")).read_text(encoding="utf-8"))
    assert summary["metrics"]["doc_recall"]["mean"] == 0.75 and summary["metrics"]["doc_mrr"]["mean"] == 1.0
    assert summary["metrics"]["key_facts"]["mean"] == 1.0


def test_service_reply_gives_the_names_of_the_documents_it_found(tmp_path):
    import sys

    script = tmp_path / "ask.py"
    script.write_text(
        "import json\n"
        "print(json.dumps({'answer': 'ok', 'sources': [{'doc_id': 'D1', 'text': 't1'}, {'doc_id': 'D2', 'text': 't2'}]}))\n",
        encoding="utf-8")
    reply = ask_target({"type": "command", "command": [sys.executable, str(script), "{question}"],
                        "contexts": "sources[*].text", "contextIds": "sources[*].doc_id"}, "q")
    assert reply["error"] == "" and reply["contexts"] == ["t1", "t2"] and reply["context_ids"] == ["D1", "D2"]


FAKE_RAGAS = '''
import json, sys
if "--check" in sys.argv:
    print(json.dumps({"ok": True, "ragas": "9.9", "python": sys.executable})); sys.exit(0)
source, target = sys.argv[sys.argv.index("--input") + 1], sys.argv[sys.argv.index("--output") + 1]
import os
with open(target, "a", encoding="utf-8") as out, open(target + ".calls", "a", encoding="utf-8") as calls:
    calls.write(os.environ.get("QA_RAGAS_MODEL", "") + "|" + os.environ.get("QA_RAGAS_BASE_URL", "") + "\\n")
    for line in open(source, encoding="utf-8"):
        row = json.loads(line)
        for name in row["metrics"]:
            failed = name == "ragas_context_recall" and row["id"] == "b" and not os.path.exists(target + ".second")
            out.write(json.dumps({"id": row["id"], "metric": name, "score": None if failed else 0.8,
                                  "error": "모델 답을 읽지 못함" if failed else "", "reason": ""}) + "\\n")
open(target + ".second", "w").close()
'''


def test_ragas_scores_come_from_a_separate_python_and_sit_beside_the_built_in_ones(tmp_path, monkeypatch, capsys):
    import sys

    from anvil_code.qa_eval import ragas_engine

    fake = tmp_path / "fake_bridge.py"
    fake.write_text(FAKE_RAGAS, encoding="utf-8")
    monkeypatch.setattr(ragas_engine, "bridge_path", lambda: fake)
    monkeypatch.setenv(ragas_engine.PYTHON_ENV, sys.executable)
    answers = tmp_path / "answers.jsonl"
    answers.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in [
        {"id": "a", "question": "한도는?", "answer": "50만원", "contexts": ["한도는 50만원"], "ground_truth": "50만원",
         "must_include": "50만원"},
        {"id": "b", "question": "금리는?", "answer": "2%", "contexts": ["금리는 2%"], "ground_truth": "2%"},
    ]), encoding="utf-8")

    def factory(model):
        raise AssertionError("the built-in judge is not used by --engine ragas")

    factory.connection = lambda model: {"model": model or "judge-a", "base_url": "http://judge/v1", "api_key": "k"}
    out = tmp_path / "out"
    assert qa(tmp_path / "qa", "run", str(answers), "--engine", "ragas", "--out", str(out), factory=factory) == 0
    printed = capsys.readouterr()
    assert "근거 충실도 [ragas]" in printed.out and "ragas_answer_relevancy" not in printed.err   # not one of the four
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["engine"] == "ragas" and summary["ragas_version"] == "9.9" and summary["judge_model"] == "judge-a"
    assert summary["metrics"]["ragas_faithfulness"] == {**summary["metrics"]["ragas_faithfulness"], "n": 2, "mean": 0.8}
    assert summary["metrics"]["ragas_context_recall"]["n"] == 1 and summary["judge_errors"] == 1
    assert "key_facts" not in summary["metrics"] and "faithfulness" not in summary["metrics"]   # the four, by ragas
    assert (out / (ragas_engine.SCORES_FILE + ".calls")).read_text(encoding="utf-8") == "judge-a|http://judge/v1\n"
    assert "ragas 패키지 9.9" in (out / "report.md").read_text(encoding="utf-8")
    # Only the score that failed is asked again.
    assert qa(tmp_path / "qa", "run", str(answers), "--engine", "ragas", "--out", str(out), "--retry-failed",
              factory=factory) == 0
    again = json.loads((out / ragas_engine.INPUT_FILE).read_text(encoding="utf-8").splitlines()[0])
    assert again["id"] == "b" and again["metrics"] == ["ragas_context_recall"]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["metrics"]["ragas_context_recall"]["n"] == 2


def test_missing_ragas_is_explained_before_anything_is_asked(tmp_path, monkeypatch, capsys):
    import sys

    from anvil_code.qa_eval import ragas_engine

    broken = tmp_path / "bridge.py"
    broken.write_text('import json, sys\nprint(json.dumps({"ok": False, "error": "ModuleNotFoundError: ragas"}))\nsys.exit(3)\n',
                      encoding="utf-8")
    monkeypatch.setattr(ragas_engine, "bridge_path", lambda: broken)
    monkeypatch.setenv(ragas_engine.PYTHON_ENV, sys.executable)
    answers = tmp_path / "answers.jsonl"
    answers.write_text('{"id": "a", "question": "q", "answer": "a", "contexts": ["c"]}\n', encoding="utf-8")
    assert qa(tmp_path / "qa", "run", str(answers), "--engine", "ragas", "--out", str(tmp_path / "out")) == 2
    error = capsys.readouterr().err
    assert "ragas를 쓸 수 없습니다" in error and "QA_EVAL_RAGAS_PYTHON" in error
    assert not (tmp_path / "out").exists()
    assert qa(tmp_path / "qa", "ragas-check") == 2


def test_the_real_bridge_names_the_same_metrics_as_the_evaluator():
    from anvil_code.qa_eval import ragas_bridge

    assert {ragas_bridge.PREFIX + name for name in ragas_bridge.METRICS} == set(metrics.RAGAS_METRICS)
    assert all(name in metrics.RAGAS_METRICS for name in metrics.RAGAS_DEFAULT_METRICS)
    assert ragas_bridge._arguments("context_precision", {"question": "q", "contexts": ["c"], "answer": "a"})[0] == {
        "user_input": "q", "response": "a", "retrieved_contexts": ["c"]}
    assert "ground_truth" in ragas_bridge._arguments("context_recall", {"question": "q", "contexts": ["c"]})[1]


def test_a_python_that_never_answers_does_not_hang_the_check(tmp_path, monkeypatch):
    import sys

    from anvil_code.qa_eval import ragas_engine

    stuck = tmp_path / "bridge.py"
    stuck.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(ragas_engine, "bridge_path", lambda: stuck)
    monkeypatch.setattr(ragas_engine, "CHECK_TIMEOUT_SECONDS", 1)
    with pytest.raises(ragas_engine.RagasError, match="답하지 않았습니다"):
        ragas_engine.check(sys.executable)


def test_packaged_program_skips_the_windows_store_placeholder(monkeypatch, tmp_path):
    import os
    import sys

    from anvil_code.qa_eval import ragas_engine

    monkeypatch.setattr(ragas_engine.sys, "frozen", True, raising=False)
    store, real = tmp_path / "Microsoft" / "WindowsApps", tmp_path / "Python312"
    name = "python.exe" if os.name == "nt" else "python"
    for folder in (store, real):
        folder.mkdir(parents=True)
        (folder / name).write_bytes(Path(sys.executable).read_bytes() if os.name == "nt" else b"#!/bin/sh\n")
        (folder / name).chmod(0o755)
    path = os.pathsep.join([str(store), str(real)])
    # Windows reports the extension in the spelling of PATHEXT (python.EXE).
    assert ragas_engine.find_python({}, {"PATH": path}).lower() == str(real / name).lower()
    assert ragas_engine.find_python({}, {"PATH": str(store)}) == ""
    assert ragas_engine.find_python({"ragas": {"python": "/opt/ragas/bin/python"}}, {"PATH": path}) == "/opt/ragas/bin/python"
    assert ragas_engine.find_python({}, {"PATH": path, ragas_engine.PYTHON_ENV: "/env/python"}) == "/env/python"


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def test_every_ragas_judging_prompt_has_a_korean_text():
    import re

    from anvil_code.qa_eval import ragas_bridge

    pack = ragas_bridge.load_pack()
    hangul = re.compile("[가-힣]")
    assert pack["language"] == "korean" and len(pack["prompts"]) == 18
    assert all(hangul.search(text) for text in pack["scaffold"].values())
    for key, entry in pack["prompts"].items():
        assert entry["source"] and entry["probes"], key
        assert hangul.search(entry["instruction"]), key
        # Field names stay as ragas reads them; sentences of English words must not remain.
        assert not re.search(r"(?:\b[A-Za-z]{3,}\b[ ,]+){3}", entry["instruction"]), key
        examples = entry["examples"] + [item for items in (entry.get("example_sets") or {}).values() for item in items]
        assert examples, key
        for example in examples:
            texts = [text for text in _strings(example) if text not in ("low", "high")]
            assert texts and all(hangul.search(text) for text in texts), (key, texts)


def test_korean_ragas_requests_read_the_reply_without_english_help():
    from anvil_code.qa_eval import ragas_bridge

    assert ragas_bridge.first_json('<think>{"x": 1}</think>\n```json\n{"rating": 2}\n```') == {"rating": 2}
    with pytest.raises(ValueError):
        ragas_bridge.first_json("점수는 2입니다")
    schema = {"title": "Out", "properties": {"title": {"title": "Title", "description": "the title", "type": "string"}}}
    assert ragas_bridge._plain_schema(schema) == {"properties": {"title": {"type": "string"}}}


def test_the_ragas_language_setting_reaches_the_other_python(tmp_path, monkeypatch, capsys):
    import sys

    from anvil_code.qa_eval import ragas_engine

    fake = tmp_path / "bridge.py"
    fake.write_text(
        "import json, os, sys\n"
        "print(json.dumps({'ok': True, 'ragas': '9.9', 'python': sys.executable,\n"
        "                  'prompt_problems': ['ContextRecall: 문구가 다릅니다'] if os.environ['QA_RAGAS_LANGUAGE'] == 'korean' else []}))\n",
        encoding="utf-8")
    monkeypatch.setattr(ragas_engine, "bridge_path", lambda: fake)
    monkeypatch.setenv(ragas_engine.PYTHON_ENV, sys.executable)
    assert qa(tmp_path / "qa", "ragas-check") == 0
    printed = capsys.readouterr().out
    assert "판정 문구: 한글" in printed and "ContextRecall: 문구가 다릅니다" in printed
    assert ragas_engine.check(sys.executable, "english")["prompt_problems"] == []


FAKE_RAGAS_CONTROLS = '''
import json, os, sys
if "--check" in sys.argv:
    print(json.dumps({"ok": True, "ragas": "9.9", "python": sys.executable})); sys.exit(0)
source, target = sys.argv[sys.argv.index("--input") + 1], sys.argv[sys.argv.index("--output") + 1]
with open(target, "a", encoding="utf-8") as out:
    for line in open(source, encoding="utf-8"):
        row = json.loads(line)
        for name in row["metrics"]:
            score = float(os.environ.get("FAKE_SCORE") or (1.0 if row["answer"] == row["ground_truth"] else 0.0))
            if name == "ragas_answer_accuracy" and not os.environ.get("FAKE_SCORE"):
                score = 0.9  # a judge that calls everything right
            out.write(json.dumps({"id": row["id"], "metric": name, "score": score, "error": "", "reason": "",
                                  "notes": ["근거에서 확인되지 않은 주장: 수수료는 5만원이다."]}) + "\\n")
'''


def _fake_ragas(tmp_path, monkeypatch):
    import sys

    from anvil_code.qa_eval import ragas_engine

    fake = tmp_path / "fake_controls.py"
    fake.write_text(FAKE_RAGAS_CONTROLS, encoding="utf-8")
    monkeypatch.setattr(ragas_engine, "bridge_path", lambda: fake)
    monkeypatch.setenv(ragas_engine.PYTHON_ENV, sys.executable)

    def factory(model):
        raise AssertionError("only ragas scores here")

    factory.connection = lambda model: {"model": "judge-a", "base_url": "http://judge/v1", "api_key": "k"}
    return factory


def test_the_judging_is_checked_with_answers_whose_score_is_known(tmp_path, monkeypatch, capsys):
    factory = _fake_ragas(tmp_path, monkeypatch)
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in [
        {"id": "a", "question": "한도는?", "ground_truth": "50만원"},
        {"id": "b", "question": "금리는?", "ground_truth": "2%"},
        {"id": "c", "question": "기한은?", "ground_truth": "30일"},
    ]), encoding="utf-8")
    out = tmp_path / "check"
    assert qa(tmp_path / "qa", "judge-check", str(questions), "--engine", "ragas", "--out", str(out), factory=factory) == 0
    printed = capsys.readouterr().out
    saved = json.loads((out / "judge-check.json").read_text(encoding="utf-8"))
    assert saved["questions"] == 3 and saved["controls"] == 9
    good, bad = saved["metrics"]["ragas_factual_correctness"], saved["metrics"]["ragas_answer_accuracy"]
    # a metric that marks a longer answer down by design: the padded answers are shown, not counted as misses
    assert good["accuracy"] == 1.0 and good["right_mean"] == 1.0 and good["wrong_mean"] == 0.0 and good["missed"] == []
    assert good["length_sensitive"] and good["padded_n"] == 3 and good["padded_ok"] == 0
    assert bad["accuracy"] == pytest.approx(6 / 9) and bad["wrong_ok"] == 0 and len(bad["missed"]) == 3
    assert bad["padded_ok"] == 3
    # a metric meant for long answers must score the padded answers high: here it does not, and that is a miss
    recall = saved["metrics"]["ragas_factual_recall"]
    assert not recall["length_sensitive"] and recall["padded_ok"] == 0 and recall["accuracy"] == pytest.approx(6 / 9)
    assert "정답에 다른 내용을 덧붙임 → 0.00" in printed and "긴 답을 감점하는 지표" in printed
    assert "[잘못 가름] 정답 정확도 [ragas]" in printed and "다른 질문의 정답 → 0.90" in printed
    assert "일부만 맞는 답" in printed


def test_stability_scores_ragas_metrics_again_too(tmp_path, monkeypatch, capsys):
    factory = _fake_ragas(tmp_path, monkeypatch)
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps({"id": "a", "question": "한도는?", "answer": "50만원", "contexts": ["한도는 50만원"],
                                   "ground_truth": "50만원"}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setenv("FAKE_SCORE", "0.8")
    assert qa(tmp_path / "qa", "run", str(answers), "--engine", "ragas", "--metrics", "ragas_faithfulness",
              "--out", str(out), factory=factory) == 0
    assert "근거에서 확인되지 않은 주장: 수수료는 5만원이다." in (out / "report.md").read_text(encoding="utf-8")
    monkeypatch.setenv("FAKE_SCORE", "0.3")
    capsys.readouterr()
    assert qa(tmp_path / "qa", "stability", str(out), factory=factory) == 0
    saved = json.loads((out / "stability.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["ragas_faithfulness"]["mean_first"] == 0.8
    assert saved["metrics"]["ragas_faithfulness"]["mean_second"] == 0.3
    assert "0.80 → 0.30" in capsys.readouterr().out
    # the scores of the run itself are untouched
    assert read_results(out)[0]["scores"]["ragas_faithfulness"] == 0.8


def test_a_metric_where_lower_is_better_counts_its_weak_rows_from_the_other_side():
    rows = [{"id": str(n), "scores": {"ragas_noise_sensitivity": value, "ragas_faithfulness": value}}
            for n, value in enumerate([0.0, 0.1, 0.2, 0.9])]
    summary = summarize(rows)["metrics"]
    assert summary["ragas_noise_sensitivity"]["weak_share"] == 0.25 and summary["ragas_noise_sensitivity"]["lower_is_better"]
    assert summary["ragas_faithfulness"]["weak_share"] == 0.75
    assert "낮을수록 좋음" in metrics.METRIC_LABELS["ragas_noise_sensitivity"]


def test_ragas_scores_are_explained_from_what_the_judging_model_answered():
    from anvil_code.qa_eval import ragas_bridge

    steps = [{"statements": ["한도는 50만원이다.", "수수료는 5만원이다."]},
             {"statements": [{"statement": "한도는 50만원이다.", "reason": "있음", "verdict": 1},
                             {"statement": "수수료는 5만원이다.", "reason": "없음", "verdict": 0}]}]
    assert ragas_bridge.explain("faithfulness", steps) == ["근거에서 확인되지 않은 주장: 수수료는 5만원이다."]
    assert ragas_bridge.explain("answer_correctness", [{"TP": [], "FP": [{"statement": "가", "reason": ""}],
                                                        "FN": [{"statement": "나", "reason": ""}]}]) == [
        "기준 답변과 맞지 않는 주장: 가", "답변에 빠진 내용: 나"]
    assert ragas_bridge.explain("answer_accuracy", [{"rating": 4}, {"rating": 2}]) == ["판정 모델이 준 점수 (0~4): 4, 2"]
    assert ragas_bridge.explain("noise_sensitivity", steps) == []


def test_judge_goes_on_when_the_model_refuses_a_fixed_temperature(monkeypatch):
    from types import SimpleNamespace

    from anvil_code.app import prompt_build

    sent = []

    def create(**request):
        sent.append(request)
        if "temperature" in request:
            raise RuntimeError("Error code: 400 - Unsupported value: 'temperature' does not support 0 with this model.")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 1}'))])

    monkeypatch.setattr(prompt_build.provider_calls, "chat_completion_create", create)
    judge = prompt_build.make_qa_judge("some-model")
    assert judge("첫 질문") == '{"score": 1}'
    assert judge.free_temperature is True
    assert "temperature" in sent[0] and "temperature" not in sent[1]
    judge("둘째 질문")
    assert len(sent) == 3 and "temperature" not in sent[2]  # not tried again once refused


def test_judge_passes_on_other_failures(monkeypatch):
    from anvil_code.app import prompt_build

    def create(**_request):
        raise RuntimeError("Error code: 401 - Incorrect API key provided")

    monkeypatch.setattr(prompt_build.provider_calls, "chat_completion_create", create)
    judge = prompt_build.make_qa_judge("some-model")
    with pytest.raises(RuntimeError):
        judge("질문")
    assert judge.free_temperature is False


def test_missing_scores_come_with_their_reasons():
    from anvil_code.qa_eval.runner import judge_error_reasons

    rows = [{"judge_errors": {"a": "키가 틀렸습니다", "b": "키가 틀렸습니다"}}, {"judge_errors": {"a": "시간  초과"}}, {}]
    assert judge_error_reasons(rows) == [{"reason": "키가 틀렸습니다", "count": 2}, {"reason": "시간 초과", "count": 1}]


def test_answer_coverage_does_not_mark_down_a_longer_answer():
    from anvil_code.qa_eval.runner import judge_row

    asked = []

    def judge(prompt):
        asked.append(prompt)
        return json.dumps({"matched": ["회사를 거쳐 신청한다"], "extra": ["서류 목록", "처리 기한", "유의사항"],
                           "missing": [], "contradicted": []}, ensure_ascii=False)

    row = {"id": "a", "question": "직접 신청해도 되나요?", "answer": "회사를 거쳐야 합니다. 서류는 ... 기한은 ...",
           "ground_truth": "회사를 거쳐 신청한다.", "contexts": [], "answerable": True}
    scored = judge_row(row, judge, ["answer_correctness", "answer_coverage"])
    assert scored["scores"]["answer_coverage"] == 1.0
    assert scored["scores"]["answer_correctness"] == 1.0   # what the reference does not have is not marked down
    assert scored["details"]["answer_correctness"]["extra"] == ["서류 목록", "처리 기한", "유의사항"]   # still shown
    assert len(asked) == 1  # the same comparison serves both

    def partly(_prompt):
        return json.dumps({"matched": ["가"], "extra": [], "missing": ["나"], "contradicted": ["다"]}, ensure_ascii=False)

    alone = judge_row(row, partly, ["answer_coverage"])
    assert alone["scores"]["answer_coverage"] == pytest.approx(1 / 3)


def test_a_metric_added_later_is_filled_in_without_asking_the_service_again(tmp_path):
    from anvil_code.qa_eval.runner import run_evaluation

    rows = [{"id": "a", "question": "질문", "answer": "회사를 거쳐야 합니다.", "ground_truth": "회사를 거친다.",
             "contexts": [], "context_ids": [], "reference_docs": [], "must_include": [], "answerable": True}]
    asked = []

    def judge(prompt):
        asked.append(prompt)
        return json.dumps({"matched": ["회사를 거친다"], "extra": ["덧붙임"], "missing": [], "contradicted": []},
                          ensure_ascii=False)

    first = run_evaluation(rows, tmp_path, judge=judge, metrics=["answer_correctness"])
    assert "answer_coverage" not in first[0]["scores"] and len(asked) == 1
    second = run_evaluation(rows, tmp_path, judge=judge, metrics=["answer_correctness", "answer_coverage"])
    assert second[0]["scores"]["answer_coverage"] == 1.0
    assert second[0]["scores"]["answer_correctness"] == first[0]["scores"]["answer_correctness"]
    assert len(asked) == 1  # nothing was judged again


def test_connect_takes_the_service_settings_and_a_missing_input_is_said(tmp_path):
    from anvil_code.qa_eval.cli import connect, unmeasured_notes
    from anvil_code.qa_eval import store

    given = {"services": {"퇴직연금": {"type": "http", "url": "http://h:1/api/eval/ask", "answer": "answer",
                                     "contexts": "contexts", "contextIds": "context_ids"}},
             "goals": {"latency_p95": {"max": 60}}}
    asked = []
    made = connect("http://h:1/", tmp_path, fetch=lambda url: asked.append(url) or json.dumps(given, ensure_ascii=False),
                   check=lambda service: {"ok": True, "said": ""})
    assert asked == ["http://h:1/api/eval/setup"] and made["services"] == ["퇴직연금"]
    config = store.load_config(tmp_path)
    assert list(config["services"]) == ["퇴직연금"]            # the example service is gone
    assert config["goals"]["latency_p95"] == {"max": 60} and "ragas_context_recall" in config["goals"]
    rows = [{"id": "1", "answer": "답", "ground_truth": "정답", "answerable": True, "scores": {"answer_coverage": 1.0}}]
    notes = unmeasured_notes(rows, ["faithfulness", "context_recall", "answer_coverage", "doc_recall"])
    assert len(notes) == 2 and any("근거 글" in note and "근거 충실도" in note for note in notes)
    assert all("판정 모델의 문제가 아닙니다" in note for note in notes)


def test_the_retrieval_part_names_missed_and_extra_documents():
    from anvil_code.qa_eval.report import retrieval_markdown

    rows = [{"id": "a", "question": "q", "reference_docs": ["문서A", "문서B"], "context_ids": ["문서A", "문서C"],
             "scores": {"doc_recall": 0.5, "doc_precision": 0.5, "doc_mrr": 1.0, "doc_ndcg": 0.6}},
            {"id": "b", "question": "q2", "reference_docs": [], "context_ids": [], "scores": {}}]
    text = "\n".join(retrieval_markdown(rows))
    assert "못 찾은 문서: 문서B" in text and "문서C" in text and "재지 못한 질문: 1건" in text
    assert "잴 수 없습니다" in "\n".join(retrieval_markdown(rows[1:]))


def test_the_manual_is_printed_and_put_in_the_evaluation_folder(tmp_path):
    from anvil_code.qa_eval.cli import manual_text, write_manual

    text = manual_text("anvil qa-eval")
    assert "{cmd}" not in text and "anvil qa-eval connect http://" in text
    for words in ("## 0. 지킬 것", "## 2. 시험 실행", "## 5. 보고 양식", "HTTP 409", "anvil qa-eval retrieval"):
        assert words in text
    assert write_manual(tmp_path, "anvil qa-eval") == tmp_path / "MANUAL.md"
    assert write_manual(tmp_path, "anvil qa-eval") is None        # already there, the same


class _Gateway:
    """A service behind a gateway, as one local server: under ``/gw/proxy/8082`` the service (which knows nothing of
    that prefix and tells its own address), anywhere else the gateway's sign-in page; ``/moved`` sends on."""

    def __init__(self):
        import http.server
        import threading

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body, kind="application/json", extra=()):
                raw = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", kind + "; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                for name, value in extra:
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

            def serve(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}") if size else {}
                outer.seen.append((self.command, self.path, dict(self.headers)))
                if self.path.startswith("/moved"):
                    return self.send(302, "", extra=[("Location", "/login")])
                if not self.path.startswith("/gw/proxy/8082/"):
                    return self.send(200, "<!DOCTYPE html><html><head><title>Sign in</title></head><body>login</body></html>", "text/html")
                if outer.cookie and self.command == "POST" and self.headers.get("Cookie") != outer.cookie:      # pages open, writes want the sign-in
                    return self.send(500, "<html><head><title>Internal Server Error</title></head><body>gateway</body></html>", "text/html")
                inner = self.path[len("/gw/proxy/8082"):]
                if inner == "/api/eval/setup" and self.command == "GET":
                    return self.send(200, json.dumps({"ask_path": "/api/eval/ask", "services": {"주제": {
                        "type": "http", "url": "http://127.0.0.1:8082/api/eval/ask", "method": "POST",
                        "body": {"question": "{question}", "topic": "t"}, "answer": "answer", "contexts": "contexts"}}}))
                if inner == "/api/eval/ask" and self.command == "POST":
                    if not body.get("question"):
                        return self.send(400, json.dumps({"error": "question: 질문은 1~8,000자로 입력하세요."}, ensure_ascii=False))
                    return self.send(200, json.dumps({"answer": "답: " + body["question"], "contexts": ["근거"]}, ensure_ascii=False))
                return self.send(404, json.dumps({"error": "not_found"}))

            do_GET = do_POST = serve

        self.seen, self.cookie = [], ""
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def test_connect_through_a_gateway_asks_where_the_settings_were_reached(tmp_path, monkeypatch):
    from anvil_code.qa_eval.cli import connect
    from anvil_code.qa_eval import store
    from anvil_code.qa_eval.target import ask_target

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")      # a company proxy in the environment: an inner address goes past it
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    gate = _Gateway()
    try:
        made = connect(gate.base + "/gw/proxy/8082/api/eval/ask", tmp_path)      # the wrong one of the two addresses pasted
        assert made["url"] == gate.base + "/gw/proxy/8082/api/eval/ask" and made["moved"] == "http://127.0.0.1:8082/api/eval/ask"
        assert made["probe"]["ok"], made["probe"]
        service = store.load_config(tmp_path)["services"]["주제"]
        assert "headers" not in service
        got = ask_target(service, "질문 하나")
        assert got["error"] == "" and got["answer"] == "답: 질문 하나" and got["contexts"] == ["근거"]

        gate.cookie = "sid=1"                                    # the gateway wants its sign-in
        refused = connect(gate.base + "/gw/proxy/8082", tmp_path)
        assert not refused["probe"]["ok"] and "웹 화면" in refused["probe"]["said"] and "중간 서버" in refused["probe"]["said"]
        monkeypatch.setenv("AKA_COOKIE", "sid=1")
        made = connect(gate.base + "/gw/proxy/8082", tmp_path, headers={"Cookie": "${AKA_COOKIE}"})
        service = store.load_config(tmp_path)["services"]["주제"]
        assert made["probe"]["ok"] and service["headers"] == {"Cookie": "${AKA_COOKIE}"}        # the value itself is not written down
        assert ask_target(service, "둘")["answer"] == "답: 둘"
    finally:
        gate.close()


def test_what_a_gateway_sends_back_is_told_as_what_it_is(tmp_path):
    import pytest
    from anvil_code.qa_eval.cli import connect
    from anvil_code.qa_eval.dataset import DatasetError
    from anvil_code.qa_eval.target import ask_target, direct, told

    gate = _Gateway()
    try:
        with pytest.raises(DatasetError, match="웹 화면"):       # the settings address answered with a sign-in page
            connect(gate.base + "/elsewhere", tmp_path)
        page = ask_target({"type": "http", "url": gate.base + "/elsewhere/api/eval/ask"}, "질문")
        assert "웹 화면(「Sign in」)" in page["error"] and page["answer"] == ""
        moved = ask_target({"type": "http", "url": gate.base + "/moved"}, "질문")
        assert "다른 주소로 보냈습니다" in moved["error"] and "/login" in moved["error"]
        missing = ask_target({"type": "http", "url": gate.base + "/gw/proxy/8082/api/eval/asks"}, "질문")
        assert "HTTP 404" in missing["error"] and "앞 경로" in missing["error"]
    finally:
        gate.close()
    assert "서비스 로그에서 찾을 값: r-1" in told(500, json.dumps({"error": "답을 쓰지 못했습니다", "reference": "r-1"}))
    assert "기다리다 끊었습니다" in told(504, "<html><title>504 Gateway Time-out</title></html>")
    assert direct("http://127.0.0.1:8082/x") and direct("http://anvil-server:8082/x") and direct("http://10.1.2.3/x")
    assert not direct("https://gate.example.com/x") and direct("https://gate.example.com/x", {"proxy": False})
    assert not direct("http://127.0.0.1:8082/x", {"proxy": True})


def test_a_plain_run_scores_the_four_agreed_measures_and_no_others():
    from anvil_code.qa_eval.metrics import DEFAULT_METRICS
    from anvil_code.qa_eval.store import DEFAULT_CONFIG
    from anvil_code.qa_eval.metrics import RAGAS_DEFAULT_METRICS
    assert DEFAULT_METRICS == ("context_recall", "context_precision", "faithfulness", "answer_coverage")
    assert RAGAS_DEFAULT_METRICS == ("ragas_context_recall", "ragas_context_precision", "ragas_faithfulness", "ragas_factual_recall")
    assert DEFAULT_CONFIG["engine"] == "ragas"      # the ragas package scores them; --engine builtin where it is not at hand
    assert DEFAULT_CONFIG["goals"] == {"ragas_context_recall": {"min": 0.8}, "ragas_context_precision": {"min": 0.8},
                                       "ragas_faithfulness": {"min": 0.9}, "ragas_factual_recall": {"min": 0.8}}
