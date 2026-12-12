"""Check the judge against people: a sheet to fill in, and the agreement afterwards."""
from __future__ import annotations

import csv
import random
from pathlib import Path

from anvil_code.qa_eval.runner import overall_score

HUMAN_COLUMN = "사람 판정(O/X)"
JUDGE_COLUMN = "판정 모델 점수"
YES = {"o", "ㅇ", "1", "y", "yes", "true", "맞음", "정답", "○"}
NO = {"x", "0", "n", "no", "false", "틀림", "오답", "×"}


def write_sheet(results: list[dict], path: Path, count: int = 30, seed: int = 7) -> int:
    """Half the sample from the lowest scores, half at random from the rest,
    so both the judge's "bad" and "good" calls get checked."""
    scored = sorted(((overall_score(row), row) for row in results if overall_score(row) is not None),
                    key=lambda item: item[0])
    low = [row for _, row in scored[: count // 2]]
    rest = [row for _, row in scored[count // 2:]]
    random.Random(seed).shuffle(rest)
    chosen = low + rest[: count - len(low)]
    random.Random(seed).shuffle(chosen)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "질문", "기준 답변", "답변", HUMAN_COLUMN, "메모", JUDGE_COLUMN])
        for row in chosen:
            writer.writerow([row["id"], row["question"], row.get("ground_truth", ""), row.get("answer", ""),
                             "", "", f"{overall_score(row):.2f}"])
    return len(chosen)


def agreement(path: Path, threshold: float = 0.5) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    both_yes = both_no = judge_only = human_only = 0
    disagreements = []
    for row in rows:
        mark = str(row.get(HUMAN_COLUMN) or "").strip().lower()
        if mark not in YES and mark not in NO:
            continue
        try:
            judged = float(row.get(JUDGE_COLUMN) or "") >= threshold
        except ValueError:
            continue
        human = mark in YES
        if human and judged:
            both_yes += 1
        elif not human and not judged:
            both_no += 1
        else:
            judge_only += judged
            human_only += human
            disagreements.append(row.get("id", ""))
    total = both_yes + both_no + judge_only + human_only
    return {
        "n": total,
        "agreement": (both_yes + both_no) / total if total else None,
        "both_yes": both_yes,
        "both_no": both_no,
        "judge_only": judge_only,  # judge said fine, the person said wrong
        "human_only": human_only,  # person said fine, judge said wrong
        "disagreements": disagreements,
        "threshold": threshold,
    }
