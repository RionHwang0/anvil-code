"""Run an evaluation, summarize it, and compare two runs."""
from __future__ import annotations

import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from anvil_code.qa_eval.metrics import (
    JUDGED_METRICS,
    LOWER_IS_BETTER,
    METRIC_FUNCTIONS,
    METRIC_LABELS,
    RAGAS_PREFIX,
    JudgeError,
    applicable_metrics,
    compare_answers,
    contexts_truncated,
)
from anvil_code.qa_eval.target import ask_target

RESULTS_FILE = "results.jsonl"
ANSWERS_FILE = "answers.jsonl"
SUMMARY_FILE = "summary.json"
BOOTSTRAP_ROUNDS = 2000


def read_results(path: str | Path) -> list[dict]:
    source = Path(path)
    if source.is_dir():
        source = source / RESULTS_FILE
    if not source.is_file():
        raise FileNotFoundError(f"평가 결과를 찾을 수 없습니다: {source}")
    rows = {}
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row  # a later line for the same question replaces the earlier one
    return list(rows.values())


def collect_row(row: dict, target: dict | None) -> dict:
    """The row with the service's answer filled in (asking the service when there is none yet)."""
    result = {**row, "latency_s": row.get("latency_s"), "first_token_s": row.get("first_token_s"), "error": "",
              "measures": dict(row.get("measures") or {})}
    if target is not None and not row.get("answer"):
        reply = ask_target(target, row["question"])
        result["answer"] = reply["answer"]
        result["latency_s"] = round(reply["latency_s"], 3)
        if reply.get("first_token_s") is not None:
            result["first_token_s"] = round(reply["first_token_s"], 3)
        result["error"] = reply["error"]
        result["measures"] = reply.get("measures") or {}
        if reply["contexts"]:
            result["contexts"] = reply["contexts"]
        if reply.get("context_ids"):
            result["context_ids"] = reply["context_ids"]
    return result


def judge_row(collected: dict, judge, metrics: list[str], embed=None) -> dict:
    """Scores for one answered row. Metrics already scored on the row are kept."""
    result = {**collected, "scores": dict(collected.get("scores") or {}),
              "details": dict(collected.get("details") or {}), "judge_errors": {}}
    if result.get("error") or not metrics:
        return result
    if not result.get("answer"):
        result["error"] = "답변이 비어 있습니다."
        return result
    result["contexts_truncated"] = contexts_truncated(result.get("contexts") or [])
    for name in applicable_metrics(result, metrics):
        if name in result["details"] or name not in METRIC_FUNCTIONS:
            continue  # scored already, or scored elsewhere (ragas_*)
        if judge is None and name in JUDGED_METRICS:
            continue
        try:
            outcome = METRIC_FUNCTIONS[name](judge, result, embed)
        except JudgeError as error:
            result["judge_errors"][name] = str(error)
            continue
        except Exception as error:  # a failed model request must not lose the whole run
            result["judge_errors"][name] = f"{type(error).__name__}: {error}"
            continue
        result["scores"][name] = outcome["score"]
        result["details"][name] = outcome["detail"]
    relevancy = result["details"].get("answer_relevancy")
    if relevancy is not None:
        result["declined"] = bool(relevancy.get("noncommittal"))
        if not result.get("answerable", True):
            # Declining is the right behavior here, so relevancy does not apply.
            result["scores"].pop("answer_relevancy", None)
    correctness = result["details"].get("answer_correctness")
    if correctness is not None and "contradicted" in correctness:
        result["contradicts"] = bool(correctness["contradicted"])
    return result


def add_ragas_scores(result: dict, wanted: list[str], scored: dict[str, dict]) -> dict:
    """Put what ragas returned for this row into it; a score that did not come back is noted as missing."""
    for name in wanted:
        if name in result["details"]:
            continue
        record = scored.get(name) or {}
        if record.get("score") is not None:
            result["scores"][name] = record["score"]
            result["details"][name] = {"method": "ragas", "reason": str(record.get("reason") or ""),
                                       "notes": [str(note) for note in record.get("notes") or []]}
        else:
            result["judge_errors"][name] = str(record.get("error") or "ragas가 점수를 돌려주지 않았습니다.")
    return result


def _read_lines(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def run_evaluation(
    rows: list[dict],
    out_dir: Path,
    *,
    judge,
    metrics: list[str],
    target: dict | None = None,
    parallel: int = 4,
    service_parallel: int = 16,
    progress=None,
    embed=None,
    retry_failed: bool = False,
    ragas=None,
    prepare=None,
) -> list[dict]:
    """Collect the answers, then judge them.

    The service is asked ``service_parallel`` questions at a time (sixteen by
    default: one at a time a whole question set takes too long; response
    times are then those under that load, and the run says so); judging
    runs ``parallel`` at a time. Every finished step is written down, so an
    interrupted run continues where it stopped.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / RESULTS_FILE
    answers_path = out_dir / ANSWERS_FILE
    finished = _read_lines(results_path)
    collected = _read_lines(answers_path)
    attempts: dict[str, int] = {}
    if retry_failed:
        for identifier, row in list(finished.items()):
            if row.get("error"):
                attempts[identifier] = int(row.get("attempts") or 1) + 1
                del finished[identifier]
                collected.pop(identifier, None)
            elif row.get("judge_errors"):
                collected[identifier] = finished.pop(identifier)  # keep the answer and the scores that worked
    # A finished row that lacks a score now asked for (a metric added since) gets only that score: its answer
    # and the scores it has are kept, and the service is not asked again.
    for identifier, row in list(finished.items()):
        if row.get("error") or not row.get("answer"):
            continue
        have = {**(row.get("details") or {}), **(row.get("judge_errors") or {})}
        lacking = [name for name in applicable_metrics(row, metrics) if name not in have
                   and not (judge is None and name in JUDGED_METRICS)
                   and not (ragas is None and name.startswith(RAGAS_PREFIX))]
        if lacking:
            collected[identifier] = finished.pop(identifier)
    pending = [row for row in rows if row["id"] not in finished]
    lock = threading.Lock()

    def tell(stage: str, done: int, total: int, row: dict) -> None:
        if progress:
            progress(stage, done, total, row)

    to_collect = [row for row in pending if row["id"] not in collected]
    asked = 0

    def collect(row: dict) -> None:
        nonlocal asked
        result = collect_row(row, target)
        if row["id"] in attempts:
            result["attempts"] = attempts[row["id"]]
        with lock:
            collected[row["id"]] = result
            if target is not None:
                with answers_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            asked += 1
            if target is not None and not row.get("answer"):
                tell("답변 수집", asked, len(to_collect), result)

    if to_collect:
        with ThreadPoolExecutor(max_workers=max(1, service_parallel if target is not None else parallel)) as pool:
            list(pool.map(collect, to_collect))

    done_count = len(rows) - len(pending)
    if prepare is not None and pending:  # e.g. trace what the service brought back to the source documents
        prepare([collected[row["id"]] for row in pending])

    # ragas scores every row in one separate run, before the row-by-row judging below.
    ragas_wanted: dict[str, list[str]] = {}
    ragas_scores: dict[str, dict[str, dict]] = {}
    ragas_names = [name for name in metrics if name.startswith(RAGAS_PREFIX)]
    if ragas is not None and ragas_names:
        jobs = []
        for row in pending:
            answered = collected[row["id"]]
            if answered.get("error") or not answered.get("answer"):
                continue
            names = [name for name in applicable_metrics(answered, ragas_names)
                     if name not in (answered.get("details") or {})]
            if names:
                ragas_wanted[row["id"]] = names
                jobs.append({**answered, "metrics": names})
        if jobs:
            ragas_scores = ragas(jobs)

    def work(row: dict) -> dict:
        nonlocal done_count
        result = judge_row(collected[row["id"]], judge, metrics, embed)
        if row["id"] in ragas_wanted:
            add_ragas_scores(result, ragas_wanted[row["id"]], ragas_scores.get(row["id"], {}))
        with lock:
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            done_count += 1
            tell("판정" if judge is not None or ragas_wanted else "기록", done_count, len(rows), result)
        return result

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            for result in pool.map(work, pending):
                finished[result["id"]] = result
    return [finished[row["id"]] for row in rows if row["id"] in finished]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]


def bootstrap_interval(values: list[float], seed: int = 7) -> tuple[float, float] | None:
    """95% range for the mean, by resampling the rows."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    count = len(values)
    means = sorted(sum(rng.choices(values, k=count)) / count for _ in range(BOOTSTRAP_ROUNDS))
    return means[int(0.025 * BOOTSTRAP_ROUNDS)], means[int(0.975 * BOOTSTRAP_ROUNDS) - 1]


def _rate(flags: list[bool]) -> dict:
    return {"n": len(flags), "count": sum(flags), "rate": (sum(flags) / len(flags)) if flags else None}


def summarize(results: list[dict]) -> dict:
    metrics = {}
    for name in METRIC_LABELS:
        values = [row["scores"][name] for row in results if row.get("scores", {}).get(name) is not None]
        if not values:
            continue
        interval = bootstrap_interval(values)
        by_embedding = name == "answer_relevancy" and any(
            (row.get("details") or {}).get(name, {}).get("method") == "embedding" for row in results)
        metrics[name] = {
            "n": len(values),
            "by_embedding": by_embedding,
            "lower_is_better": name in LOWER_IS_BETTER,
            "mean": mean(values),
            "low": interval[0] if interval else None,
            "high": interval[1] if interval else None,
            "weak_share": sum(1 for value in values if (value > 0.5 if name in LOWER_IS_BETTER else value < 0.5))
            / len(values),
        }
    categories: dict[str, dict] = {}
    for row in results:
        bucket = categories.setdefault(row.get("category") or "(분류 없음)", {})
        for name, value in row.get("scores", {}).items():
            if value is not None:
                bucket.setdefault(name, []).append(value)
    answerable = [row for row in results if row.get("answerable", True) and not row.get("error")]
    unanswerable = [row for row in results if not row.get("answerable", True) and not row.get("error")]
    latencies = [row["latency_s"] for row in results if row.get("latency_s") is not None and not row.get("error")]
    first_tokens = [row["first_token_s"] for row in results
                    if row.get("first_token_s") is not None and not row.get("error")]
    answered = [row for row in results if row.get("answer") and not row.get("error")]
    custom: dict[str, float | None] = {}
    for name in sorted({name for row in answered for name in (row.get("measures") or {})}):
        numbers = [row["measures"][name] for row in answered if name in (row.get("measures") or {})]
        custom[f"{name}_mean"] = mean(numbers)
        custom[f"{name}_p95"] = percentile(numbers, 0.95)
    return {
        "rows": len(results),
        "metrics": metrics,
        "categories": {
            name: {"n": max(len(values) for values in bucket.values()) if bucket else 0,
                   **{metric: mean(values) for metric, values in bucket.items()}}
            for name, bucket in sorted(categories.items())
        },
        "service": {
            "errors": _rate([bool(row.get("error")) for row in results]),
            "declined": _rate([row["declined"] for row in answerable if "declined" in row]),
            "contradicts": _rate([row["contradicts"] for row in answerable if "contradicts" in row]),
            "unanswerable_declined": _rate([row["declined"] for row in unanswerable if "declined" in row]),
            "latency_p50": percentile(latencies, 0.5),
            "latency_p95": percentile(latencies, 0.95),
            "latency_n": len(latencies),
            "first_token_p50": percentile(first_tokens, 0.5),
            "first_token_p95": percentile(first_tokens, 0.95),
            "first_token_mean": mean(first_tokens),
            "first_token_n": len(first_tokens),
            "retried_ok": sum(1 for row in results if int(row.get("attempts") or 1) > 1 and not row.get("error")),
            "latency_mean": mean(latencies),
            "latency_max": max(latencies) if latencies else None,
            "answer_chars_mean": mean([float(len(row["answer"])) for row in answered]),
            "contexts_mean": mean([float(len(row.get("contexts") or [])) for row in answered]),
            "custom": custom,
        },
        "truncated_rows": sum(1 for row in results if row.get("contexts_truncated")),
        "embedding_rows": sum(
            1 for row in results
            if any(detail.get("method") == "embedding" for detail in (row.get("details") or {}).values())
        ),
        "judge_method_rows": sum(
            1 for row in results
            if any(detail.get("method") == "judge" for detail in (row.get("details") or {}).values())
        ),
        "judge_errors": sum(len(row.get("judge_errors") or {}) for row in results),
        "judge_error_reasons": judge_error_reasons(results),
        "ragas_rows": sum(
            1 for row in results
            if any(detail.get("method") == "ragas" for detail in (row.get("details") or {}).values())
        ),
    }


def overall_score(row: dict) -> float | None:
    """One number for sorting rows; correctness counts first when it exists."""
    scores = row.get("scores") or {}
    if not row.get("answerable", True) and "declined" in row:
        return 1.0 if row["declined"] else 0.0  # no answer exists: declining is the right reply
    for name in ("answer_coverage", "answer_correctness", "ragas_factual_recall", "ragas_answer_accuracy",
                 "ragas_answer_correctness", "ragas_factual_correctness", "faithfulness",
                 "ragas_faithfulness", "answer_relevancy", "key_facts"):
        if scores.get(name) is not None:
            return scores[name]
    return None


def compare_runs(first: list[dict], second: list[dict], *, margin: float = 0.05, seed: int = 7) -> dict:
    """Per-question differences (second minus first) on the questions both runs share."""
    by_id = {row["id"]: row for row in first}
    same_id = [(by_id[row["id"]], row) for row in second if row["id"] in by_id]
    pairs = [(a, b) for a, b in same_id if same_question(a, b)]
    mismatched = [b["id"] for a, b in same_id if not same_question(a, b)]
    rng = random.Random(seed)
    metrics = {}
    for name in METRIC_LABELS:
        both = [
            (a["scores"][name], b["scores"][name]) for a, b in pairs
            if a.get("scores", {}).get(name) is not None and b.get("scores", {}).get(name) is not None
        ]
        if not both:
            continue
        differences = [b - a for a, b in both]
        count = len(differences)
        low = high = None
        if count >= 2:
            means = sorted(sum(rng.choices(differences, k=count)) / count for _ in range(BOOTSTRAP_ROUNDS))
            low, high = means[int(0.025 * BOOTSTRAP_ROUNDS)], means[int(0.975 * BOOTSTRAP_ROUNDS) - 1]
        if low is None:
            verdict = "판단 불가"
        elif low > 0:
            verdict = "뒤쪽이 높음"
        elif high < 0:
            verdict = "앞쪽이 높음"
        elif low >= -margin and high <= margin:
            verdict = "비슷함"
        else:
            verdict = "판단 불가"
        metrics[name] = {
            "n": count,
            "first": mean([a for a, _ in both]),
            "second": mean([b for _, b in both]),
            "difference": mean(differences),
            "low": low,
            "high": high,
            "second_better": sum(1 for value in differences if value > 0.001),
            "first_better": sum(1 for value in differences if value < -0.001),
            "same": sum(1 for value in differences if abs(value) <= 0.001),
            "verdict": verdict,
        }
    return {"shared": len(pairs), "only_first": len(first) - len(same_id),
            "only_second": len(second) - len(same_id), "mismatched": mismatched,
            "margin": margin, "metrics": metrics}


def same_question(first: dict, second: dict) -> bool:
    def squash(row: dict) -> str:
        return re.sub(r"[\s?.!,·]+", "", str(row.get("question") or "")).lower()

    return squash(first) == squash(second)


def judge_stability(results: list[dict], judge, embed=None, count: int = 10, parallel: int = 4, seed: int = 7,
                    ragas=None) -> dict:
    """Judge the same answers a second time and see how far the scores move.

    ``ragas`` is a scorer that has nothing stored yet, so it scores the sample anew.
    """
    scored = [row for row in results if row.get("answer") and not row.get("error")
              and any(value is not None for value in (row.get("scores") or {}).values())]
    random.Random(seed).shuffle(scored)
    sample = scored[:count]

    def again(row: dict) -> dict:
        bare = {key: value for key, value in row.items() if key not in ("scores", "details", "judge_errors")}
        names = [name for name in row["scores"] if name in JUDGED_METRICS] if judge is not None else []
        return judge_row(bare, judge, names, embed)

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        repeated = list(pool.map(again, sample))
    ragas_names: list[str] = []
    if ragas is not None:
        wanted = {row["id"]: [name for name in row["scores"] if name.startswith(RAGAS_PREFIX)] for row in sample}
        ragas_names = sorted({name for names in wanted.values() for name in names})
        jobs = [{**row, "metrics": wanted[row["id"]]} for row in sample if wanted[row["id"]]]
        scored = ragas(jobs) if jobs else {}
        for row in repeated:
            add_ragas_scores(row, wanted[row["id"]], scored.get(row["id"], {}))
    metrics = {}
    for name in [*JUDGED_METRICS, *ragas_names]:
        pairs = [(a["scores"][name], b["scores"][name]) for a, b in zip(sample, repeated, strict=True)
                 if a["scores"].get(name) is not None and b.get("scores", {}).get(name) is not None]
        if not pairs:
            continue
        gaps = [abs(first - second) for first, second in pairs]
        metrics[name] = {
            "n": len(pairs),
            "row_gap": mean(gaps),
            "row_gap_max": max(gaps),
            "moved": sum(1 for gap in gaps if gap > 0.001),
            "mean_first": mean([first for first, _ in pairs]),
            "mean_second": mean([second for _, second in pairs]),
        }
    return {"rows": len(sample), "metrics": metrics}


def pairwise_preference(first: list[dict], second: list[dict], judge, *, parallel: int = 4, progress=None) -> dict:
    """Ask the judge which answer is better, once in each order. A side wins a
    question only when it is preferred in both orders."""
    by_id = {row["id"]: row for row in first}
    pairs = [(by_id[row["id"]], row) for row in second
             if row["id"] in by_id and by_id[row["id"]].get("answer") and row.get("answer")
             and same_question(by_id[row["id"]], row)]
    lock = threading.Lock()
    done = 0

    def work(pair: tuple[dict, dict]) -> dict:
        nonlocal done
        a, b = pair
        outcome = "tie"
        try:
            forward = compare_answers(judge, a["question"], a.get("ground_truth", ""), a["answer"], b["answer"])
            backward = compare_answers(judge, a["question"], a.get("ground_truth", ""), b["answer"], a["answer"])
            if forward == "first" and backward == "second":
                outcome = "first"
            elif forward == "second" and backward == "first":
                outcome = "second"
            elif forward != "tie" and forward == backward:
                outcome = "order"  # the judge picked whichever answer was shown in that position
        except Exception:
            outcome = "error"
        with lock:
            done += 1
            if progress:
                progress(done, len(pairs))
        return {"id": a["id"], "outcome": outcome}

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        rows = list(pool.map(work, pairs))
    counts = {name: sum(1 for row in rows if row["outcome"] == name)
              for name in ("first", "second", "tie", "order", "error")}
    return {"n": len(rows), **counts, "rows": rows}


# Metrics that compare an answer with the expected answer and need nothing else.
CONTROL_METRICS = ("answer_coverage", "answer_correctness", "ragas_factual_recall", "ragas_answer_accuracy",
                   "ragas_answer_correctness", "ragas_factual_correctness")
# These compare the two texts both ways, so what an answer says beyond the expected one lowers them by design:
# the padded control shows by how much, and is not counted as a miss for them.
LENGTH_SENSITIVE = ("answer_correctness", "ragas_answer_correctness", "ragas_factual_correctness")
RIGHT, WRONG, PADDED = "정답 그대로", "다른 질문의 정답", "정답에 다른 내용을 덧붙임"


def control_rows(rows: list[dict], count: int = 20, seed: int = 7) -> list[dict]:
    """Answers whose right score is known without a person: the expected answer itself (must score high),
    the expected answer of another question (must score low), and the expected answer followed by that of
    another question (right, but longer than the expected one: must still score high on a metric that is
    to be used for a service that answers at length)."""
    usable = [row for row in rows if row.get("ground_truth") and row.get("answerable", True)]
    random.Random(seed).shuffle(usable)
    sample = usable[:count]
    made = []
    for index, row in enumerate(sample):
        other = sample[(index + 1) % len(sample)]
        base = {"question": row["question"], "ground_truth": row["ground_truth"], "contexts": [], "context_ids": [],
                "category": row.get("category", ""), "must_include": [], "reference_docs": [], "answerable": True}
        made.append({**base, "id": f"{row['id']}#right", "source_id": row["id"], "control": RIGHT,
                     "answer": row["ground_truth"]})
        if other["ground_truth"].strip() != row["ground_truth"].strip():
            made.append({**base, "id": f"{row['id']}#wrong", "source_id": row["id"], "control": WRONG,
                         "answer": other["ground_truth"]})
            made.append({**base, "id": f"{row['id']}#padded", "source_id": row["id"], "control": PADDED,
                         "answer": f"{row['ground_truth']}\n\n참고로 덧붙이면, {other['ground_truth']}"})
    return made


def judge_check(controls: list[dict], judge, metrics: list[str], embed=None, parallel: int = 4, ragas=None) -> dict:
    """Score the control answers and count how many land on the side they must."""
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        scored = list(pool.map(lambda row: judge_row(row, judge, metrics, embed), controls))
    ragas_names = [name for name in metrics if name.startswith(RAGAS_PREFIX)]
    if ragas is not None and ragas_names:
        returned = ragas([{**row, "metrics": ragas_names} for row in controls])
        for row in scored:
            add_ragas_scores(row, ragas_names, returned.get(row["id"], {}))
    outcome = {}
    for name in metrics:
        right = [(row, row["scores"][name]) for row in scored if row["control"] == RIGHT and row["scores"].get(name) is not None]
        wrong = [(row, row["scores"][name]) for row in scored if row["control"] == WRONG and row["scores"].get(name) is not None]
        padded = [(row, row["scores"][name]) for row in scored if row["control"] == PADDED and row["scores"].get(name) is not None]
        if not right and not wrong:
            continue
        counted = [] if name in LENGTH_SENSITIVE else padded
        missed = ([row for row, score in right if score < 0.5] + [row for row, score in wrong if score >= 0.5]
                  + [row for row, score in counted if score < 0.5])
        total = len(right) + len(wrong) + len(counted)
        outcome[name] = {
            "right_n": len(right), "right_mean": mean([score for _, score in right]),
            "right_ok": sum(1 for _, score in right if score >= 0.5),
            "wrong_n": len(wrong), "wrong_mean": mean([score for _, score in wrong]),
            "wrong_ok": sum(1 for _, score in wrong if score < 0.5),
            "padded_n": len(padded), "padded_mean": mean([score for _, score in padded]) if padded else None,
            "padded_ok": sum(1 for _, score in padded if score >= 0.5),
            "length_sensitive": name in LENGTH_SENSITIVE,
            "accuracy": (total - len(missed)) / total,
            "missed": [{"id": row["source_id"], "control": row["control"], "score": row["scores"][name],
                        "question": row["question"], "answer": row["answer"]} for row in missed],
            "failed": sum(1 for row in scored if name in (row.get("judge_errors") or {})),
        }
    return {"controls": len(controls), "questions": len({row["source_id"] for row in controls}), "metrics": outcome,
            "error_reasons": judge_error_reasons(scored), "rows": scored}


def judge_error_reasons(rows: list[dict], top: int = 3) -> list[dict]:
    """Why scores are missing, most frequent first: [{"reason", "count"}]."""
    counts: dict[str, int] = {}
    for row in rows:
        for reason in (row.get("judge_errors") or {}).values():
            text = " ".join(str(reason).split())[:200]
            counts[text] = counts.get(text, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: -item[1])[:top]
    return [{"reason": reason, "count": count} for reason, count in ordered]


def needs_judge(metrics: list[str]) -> bool:
    return any(name in JUDGED_METRICS for name in metrics)
