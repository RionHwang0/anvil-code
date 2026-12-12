"""Plain-language reports (Markdown and a self-contained HTML page)."""
from __future__ import annotations

import html
from math import comb

from anvil_code.qa_eval.dataset import doc_key
from anvil_code.qa_eval.metrics import METRIC_HELP, METRIC_LABELS
from anvil_code.qa_eval.runner import overall_score

CAVEATS = [
    "점수는 판정 모델이 매긴 것입니다. 판정이 믿을 만한지는 `qa-eval judge-check`(점수를 미리 아는 답변으로 점검)와 "
    "`qa-eval stability`(같은 답변을 다시 판정)로 먼저 보세요.",
    "정답 일치도는 기준 답변에 없는 내용을 덧붙였다고 감점하지 않습니다(빠진 내용과 어긋난 내용만 감점). "
    "ragas 패키지의 정답 일치도·사실 정확도는 덧붙인 내용도 감점하므로 길게 답하는 서비스는 낮게 나옵니다.",
    "판정 모델이 평가 대상 서비스와 같은 모델이면 자기 답에 후한 경향이 있습니다.",
    "내장 지표는 RAGAS와 같은 계산 방식을 따르지만 판정 문구가 달라 ragas 패키지의 수치와 똑같지는 않습니다. "
    "[ragas] 표시가 붙은 지표는 ragas 패키지가 직접 채점한 값입니다.",
    "질문 수가 적으면 평균이 크게 흔들립니다. 표의 범위(95%)가 넓으면 결론을 내리기 어렵습니다.",
]


def number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.0f}%"


def weak_text(item: dict) -> str:
    """Share of rows under 0.5; not shown where 0.5 means nothing (embedding similarity)."""
    if item.get("by_embedding"):
        return "-"
    return percent(item["weak_share"]) + (" (0.5 초과)" if item.get("lower_is_better") else "")


def interval(low: float | None, high: float | None) -> str:
    return "-" if low is None or high is None else f"{low:.2f} ~ {high:.2f}"


def _rate_text(item: dict) -> str:
    if not item.get("n"):
        return "-"
    return f"{percent(item['rate'])} ({item['count']}/{item['n']})"


def service_lines(summary: dict) -> list[tuple[str, str, str]]:
    service = summary["service"]
    lines = [
        ("정답과 어긋난 답변", _rate_text(service["contradicts"]), "기준 답변과 숫자·조건·가부가 다른 답. 낮을수록 좋음"),
        ("답을 피한 비율", _rate_text(service["declined"]), "답이 있는 질문에 모르겠다고 한 비율. 낮을수록 좋음"),
        ("답이 없는 질문을 가려낸 비율", _rate_text(service["unanswerable_declined"]),
         "자료에 답이 없는 질문에 지어내지 않고 모른다고 한 비율. 높을수록 좋음"),
        ("호출 실패", _rate_text(service["errors"]), "서비스가 오류를 내거나 시간 안에 답하지 못한 비율"),
    ]
    lines = [line for line in lines if line[1] != "-"]      # a rate nothing was measured for is not shown
    if service["latency_n"]:
        lines.append(("응답 시간", f"보통 {service['latency_p50']:.1f}초 / 느린 경우 {service['latency_p95']:.1f}초"
                               f" / 최대 {service['latency_max']:.1f}초",
                      f"{service['latency_n']}건의 중간값, 95번째 값, 최댓값"
                      + (f" (서비스에 한 번에 {summary['service_parallel']}건씩 물었을 때)"
                         if int(summary.get("service_parallel") or 0) > 1 else "")))
    if service.get("first_token_n"):
        lines.append(("첫 글자까지 걸린 시간", f"보통 {service['first_token_p50']:.1f}초 / 느린 경우 "
                      f"{service['first_token_p95']:.1f}초", "답변이 화면에 나오기 시작할 때까지의 시간 (흘려보내는 응답만)"))
    if service.get("retried_ok"):
        lines.append(("다시 시도해 성공", f"{service['retried_ok']}건", "처음에는 실패했다가 --retry-failed 로 성공한 질문"))
    if service.get("answer_chars_mean") is not None:
        lines.append(("답변 길이", f"평균 {service['answer_chars_mean']:.0f}자", "너무 길거나 짧아지는지 보는 용도"))
        lines.append(("근거 조각 수", f"평균 {service['contexts_mean']:.1f}개", "질문마다 검색해 온 근거의 수"))
    for name, value in (service.get("custom") or {}).items():
        if value is not None:
            lines.append((name, f"{value:,.2f}", "서비스 응답에서 꺼낸 값 (설정의 measures)"))
    return lines


def goal_value(item: dict, value: float | None = None) -> str:
    value = item["value"] if value is None else value
    if value is None:
        return "-"
    return f"{value:.2f}" if abs(value) < 100 else f"{value:,.0f}"


def goal_rows(goals: list[dict], previous: dict | None = None) -> list[list[str]]:
    """Goal name, target, value, change since the last run, verdict."""
    rows = []
    for item in goals:
        amount = goal_value(item, item["target"])
        target = {"min": f"{amount} 이상", "max": f"{amount} 이하",
                  "max_drop": f"직전보다 {amount} 넘게 떨어지지 않기",
                  "max_rise": f"직전보다 {amount} 넘게 오르지 않기"}[item["kind"]]
        before = (previous or {}).get(item["name"])
        change = "-" if before is None or item["value"] is None else f"{item['value'] - before:+.2f}"
        if item["ok"] is None:
            verdict = "직전 평가 없음" if item["value"] is not None and item["kind"].startswith("max_") else "잴 수 없음"
        else:
            verdict = "달성" if item["ok"] else "미달"
        rows.append([item["label"], target, goal_value(item), change, verdict])
    return rows


def goals_markdown(goals: list[dict], previous: dict | None = None) -> list[str]:
    if not goals:
        return []
    missed = sum(1 for item in goals if item["ok"] is False)
    lines = ["## 목표 달성", "", f"목표 {len(goals)}개 중 미달 {missed}개" + (" (직전 평가와 비교)" if previous else ""), "",
             "| 항목 | 목표 | 이번 값 | 직전 대비 | 결과 |", "|---|---|---|---|---|"]
    lines += ["| " + " | ".join(row) + " |" for row in goal_rows(goals, previous)]
    return lines + [""]


def run_line(summary: dict) -> str:
    parts = [f"질문 {summary['rows']}건"]
    if summary.get("service_name"):
        parts.append(f"서비스 {summary['service_name']}")
    if summary.get("dataset"):
        parts.append(f"질문지 {summary['dataset']} (판 {summary.get('dataset_version', '')})")
    if summary.get("time"):
        parts.append(summary["time"])
    return " · ".join(parts)


def weakest_rows(results: list[dict], count: int = 10) -> list[dict]:
    scored = [(overall_score(row), row) for row in results]
    failed = [row for row in results if row.get("error")]
    ranked = sorted((item for item in scored if item[0] is not None), key=lambda item: item[0])
    return failed[:count] + [row for _, row in ranked[: max(0, count - len(failed))]]


def _row_notes(row: dict) -> list[str]:
    notes = []
    if row.get("error"):
        notes.append(f"호출 실패: {row['error']}")
    details = row.get("details") or {}
    unsupported = [item["statement"] for item in details.get("faithfulness", {}).get("statements", [])
                   if not item.get("supported")]
    if unsupported:
        notes.append("근거에 없는 주장: " + " / ".join(unsupported[:3]))
    correctness = details.get("answer_correctness", {})
    if correctness.get("contradicted"):
        notes.append("정답과 어긋남: " + " / ".join(correctness["contradicted"][:3]))
    if correctness.get("missing"):
        notes.append("빠진 내용: " + " / ".join(correctness["missing"][:3]))
    for name, detail in details.items():
        for note in (detail.get("notes") or [] if isinstance(detail, dict) else []):
            notes.append(f"{METRIC_LABELS.get(name, name)} · {note}")
    docs = retrieval_detail(row)
    if docs and docs["missing"]:
        notes.append("찾지 못한 정답 문서: " + ", ".join(docs["missing"][:5]))
    if docs and docs["extra"]:
        notes.append(f"정답 문서가 아닌데 가져온 문서 {len(docs['extra'])}개: " + ", ".join(docs["extra"][:5]))
    if details.get("key_facts", {}).get("missing"):
        notes.append("빠진 필수 표현: " + ", ".join(details["key_facts"]["missing"]))
    if row.get("declined") and row.get("answerable", True):
        notes.append("답을 피했습니다.")
    if row.get("declined") is False and not row.get("answerable", True):
        notes.append("자료에 답이 없는 질문인데 답을 만들어 냈습니다.")
    return notes


DOC_METRICS = ("doc_recall", "doc_precision", "doc_mrr", "doc_ndcg")


def retrieval_detail(row: dict) -> dict | None:
    """What the row says about the documents it brought: the expected ones it missed and the ones it brought beside
    them. None when the row was not scored on documents (no expected documents, or the service named none)."""
    if (row.get("scores") or {}).get("doc_recall") is None:
        return None
    wanted = {doc_key(name) for name in row.get("reference_docs") or []}
    returned = list(dict.fromkeys(str(name).strip() for name in row.get("context_ids") or [] if str(name).strip()))
    keys = {doc_key(name) for name in returned}
    return {"missing": [name for name in row.get("reference_docs") or [] if doc_key(name) not in keys],
            "extra": [name for name in returned if doc_key(name) not in wanted], "returned": len(returned)}


def retrieval_markdown(results: list[dict]) -> list[str]:
    """The retrieval part of a report: the four document-based scores (no model judges them) and, question by
    question, which expected documents were missed and which other documents came along."""
    scored = [(row, retrieval_detail(row)) for row in results]
    scored = [(row, detail) for row, detail in scored if detail is not None]
    unscored = len(results) - len(scored)
    lines = ["## 검색 품질 (정답 문서 기준, 모델 판정 없음)", ""]
    if not scored:
        return lines + ["잴 수 없습니다: 질문지에 정답문서(reference_docs)가 없거나 서비스가 찾아온 문서 이름(contextIds)을 돌려주지 않습니다.", ""]
    lines += ["| 지표 | 평균 | 0.5 미만 | 건수 | 뜻 |", "|---|---|---|---|---|"]
    for name in DOC_METRICS:
        values = [row["scores"][name] for row, _ in scored if (row.get("scores") or {}).get(name) is not None]
        if values:
            lines.append(f"| {METRIC_LABELS[name]} ({name}) | {number(sum(values) / len(values))} | "
                         f"{sum(1 for value in values if value < 0.5)}건 | {len(values)} | {METRIC_HELP[name]} |")
    missed = [(row, detail) for row, detail in scored if detail["missing"]]
    noisy = sorted(((row, detail) for row, detail in scored if detail["extra"]), key=lambda item: -len(item[1]["extra"]))
    lines += ["", f"- 정답 문서를 하나라도 찾지 못한 질문: {len(missed)}건 / {len(scored)}건",
              f"- 정답 문서가 아닌 문서를 함께 가져온 질문: {len(noisy)}건 / {len(scored)}건"]
    if unscored:
        lines.append(f"- 정답문서가 적혀 있지 않거나 문서 이름이 오지 않아 재지 못한 질문: {unscored}건")
    traced = [row["doc_match"] for row in results if row.get("doc_match")]
    if traced:
        left = sum(len(item["left_out"]) for item in traced)
        lines.append(f"- 찾아온 근거 {sum(item['items'] for item in traced)}개를 원천문서와 맞춰 계산했습니다 "
                     f"(이름으로 {sum(item['name'] for item in traced)}, 글자 겹침으로 {sum(item['content'] for item in traced)}, "
                     f"이름 대응표로 {sum(item['learned'] for item in traced)}). "
                     f"어느 원천문서인지 알 수 없어 계산에서 뺀 근거: {left}개 (질문 {sum(1 for item in traced if item['left_out'])}건)")
    if missed:
        lines += ["", "### 정답 문서를 찾지 못한 질문", ""]
        lines += [f"- [{row['id']}] {str(row['question'])[:70]} → 못 찾은 문서: {', '.join(detail['missing'])}" for row, detail in missed]
    if noisy:
        lines += ["", "### 정답이 아닌 문서를 많이 가져온 질문 (많은 순, 10건까지)", ""]
        lines += [f"- [{row['id']}] 가져온 문서 {detail['returned']}개 중 {len(detail['extra'])}개: {', '.join(detail['extra'][:4])}"
                  + (" 등" if len(detail["extra"]) > 4 else "") for row, detail in noisy[:10]]
    lines += ["", "순위 지표(MRR, nDCG)는 서비스가 문서를 돌려준 순서로 계산합니다. 서비스가 관련도 순으로 돌려주지 않으면 재현율과 정밀도를 보세요.", ""]
    return lines


def markdown_report(label: str, summary: dict, results: list[dict],
                    goals: list[dict] | None = None, previous: dict | None = None) -> str:
    lines = [f"# QnA 평가 결과: {label}", "", run_line(summary), "", *goals_markdown(goals or [], previous),
             "## 지표", "",
             "| 지표 | 평균 | 범위(95%) | 0.5 미만 | 건수 | 뜻 |", "|---|---|---|---|---|---|"]
    for name, item in summary["metrics"].items():
        lines.append(f"| {METRIC_LABELS[name]} ({name}) | {number(item['mean'])} | "
                     f"{interval(item['low'], item['high'])} | {weak_text(item)} | {item['n']} | "
                     f"{METRIC_HELP[name]} |")
    lines += ["", "## 서비스 품질", "", "| 항목 | 값 | 뜻 |", "|---|---|---|"]
    lines += [f"| {name} | {value} | {meaning} |" for name, value, meaning in service_lines(summary)]
    lines += ["", *retrieval_markdown(results)]
    if len(summary["categories"]) > 1:
        names = list(summary["metrics"])
        lines += ["", "## 분류별 평균", "", "| 분류 | 건수 | " + " | ".join(METRIC_LABELS[n] for n in names) + " |",
                  "|---|---|" + "---|" * len(names)]
        for category, item in summary["categories"].items():
            lines.append(f"| {category} | {item['n']} | " + " | ".join(number(item.get(n)) for n in names) + " |")
    lines += ["", "## 먼저 볼 질문 (점수가 낮은 순)", ""]
    for row in weakest_rows(results):
        scores = ", ".join(f"{METRIC_LABELS[name]} {number(value)}" for name, value in row.get("scores", {}).items()
                           if value is not None)
        lines.append(f"- **[{row['id']}] {row['question']}**: {scores or '점수 없음'}")
        lines += [f"  - {note}" for note in _row_notes(row)]
    if summary["judge_errors"]:
        lines += ["", f"판정 모델이 답을 제대로 내지 못해 빠진 점수가 {summary['judge_errors']}개 있습니다."]
        lines += [f"- 이유 ({item['count']}개): {item['reason']}" for item in summary.get("judge_error_reasons") or []]
    lines += ["", "## 읽을 때 주의", ""] + [f"- {text}" for text in [*filter(None, [method_note(summary)]), *CAVEATS]]
    return "\n".join(lines) + "\n"


def sign_test(wins: int, losses: int) -> float | None:
    """Chance of a split at least this uneven if the two were really equal."""
    total = wins + losses
    if total == 0:
        return None
    tail = sum(comb(total, k) for k in range(0, min(wins, losses) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def markdown_comparison(first: str, second: str, comparison: dict, preference: dict | None) -> str:
    lines = [f"# QnA 비교: {first} → {second}", "",
             f"두 결과에 모두 있는 질문 {comparison['shared']}건으로 비교했습니다. "
             f"(앞쪽에만 {comparison['only_first']}건, 뒤쪽에만 {comparison['only_second']}건)", "",
             f"| 지표 | {first} | {second} | 차이 | 차이의 범위(95%) | 뒤쪽이 나은 질문 | 앞쪽이 나은 질문 | 판단 |",
             "|---|---|---|---|---|---|---|---|"]
    if comparison.get("mismatched"):
        lines[2] += (f" id는 같지만 질문 글이 다른 {len(comparison['mismatched'])}건은 뺐습니다: "
                     f"{', '.join(comparison['mismatched'][:10])}")
    for name, item in comparison["metrics"].items():
        lines.append(f"| {METRIC_LABELS[name]} | {number(item['first'])} | {number(item['second'])} | "
                     f"{item['difference']:+.2f} | {interval(item['low'], item['high'])} | "
                     f"{item['second_better']} | {item['first_better']} | {item['verdict']} |")
    lines += ["", f"판단 기준: 차이의 범위가 0보다 완전히 위/아래면 한쪽이 높다고 보고, "
                  f"범위가 ±{comparison['margin']:.2f} 안이면 비슷하다고 봅니다. 그 밖은 질문 수가 부족해 판단할 수 없습니다."]
    if preference:
        chance = sign_test(preference["first"], preference["second"])
        lines += ["", "## 답변 맞대결", "",
                  f"같은 질문의 두 답변을 순서를 바꿔 두 번 보여 주고 어느 쪽이 나은지 물었습니다 ({preference['n']}건).", "",
                  f"- {second} 승: {preference['second']}건",
                  f"- {first} 승: {preference['first']}건",
                  f"- 비김: {preference['tie']}건",
                  f"- 순서에 따라 판정이 바뀜: {preference['order']}건 (승패에서 제외)"]
        if preference["error"]:
            lines.append(f"- 판정 실패: {preference['error']}건")
        if chance is not None:
            lines.append(f"- 두 서비스가 실제로 같다면 이만큼 갈릴 가능성: {chance * 100:.1f}% "
                         "(5%보다 작으면 우연으로 보기 어렵습니다)")
    lines += ["", "## 읽을 때 주의", ""] + [f"- {text}" for text in CAVEATS]
    return "\n".join(lines) + "\n"


PAGE_STYLE = """
body{font-family:-apple-system,"Malgun Gothic","Apple SD Gothic Neo",sans-serif;margin:0;background:#f6f7f9;color:#1c2430;line-height:1.55}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:36px 0 10px}
.sub{color:#5b6675;margin:0 0 20px}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dfe3e8;font-size:14px}
th,td{padding:8px 10px;border-bottom:1px solid #eceff3;text-align:left;vertical-align:top}
th{background:#f0f2f5;font-weight:600;white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{height:8px;background:#e6e9ee;border-radius:4px;min-width:120px}
.bar i{display:block;height:8px;border-radius:4px;background:#2f6fde}
.bar i.weak{background:#c9541f}
.hint{color:#5b6675;font-size:13px}
details{background:#fff;border:1px solid #dfe3e8;margin:0 0 8px;padding:8px 12px}
summary{cursor:pointer;font-weight:600}
pre{white-space:pre-wrap;word-break:break-word;background:#f6f7f9;padding:8px;font:13px/1.5 inherit;margin:6px 0}
ul{margin:6px 0;padding-left:20px}
.scroll{overflow-x:auto}
.bad{color:#c9541f}.good{color:#1f8a4c}
svg{display:block}.chart{background:#fff;border:1px solid #dfe3e8;padding:10px 12px;margin:0 0 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:10px}
@media (prefers-color-scheme:dark){body{background:#14181d;color:#e4e8ee}table,details{background:#1c222a;border-color:#2c3440}
th{background:#232a33}th,td{border-color:#2c3440}.chart{background:#1c222a;border-color:#2c3440}.bar{background:#2c3440}pre{background:#14181d}.sub,.hint{color:#9aa5b4}}
"""


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
            f"<style>{PAGE_STYLE}</style></head><body><main>{body}</main></body></html>")


def _table(headers: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    head = "".join(f"<th>{html.escape(text)}</th>" for text in headers)
    body = "".join(
        "<tr>" + "".join(f'<td class="num">{cell}</td>' if index in numeric else f"<td>{cell}</td>"
                         for index, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _bar(value: float | None) -> str:
    if value is None:
        return ""
    width = max(0.0, min(1.0, value)) * 100
    return f'<div class="bar"><i class="{"weak" if value < 0.5 else ""}" style="width:{width:.0f}%"></i></div>'


def _caveats() -> str:
    items = "".join(f"<li>{html.escape(text.replace('`', ''))}</li>" for text in CAVEATS)
    return f"<h2>읽을 때 주의</h2><ul>{items}</ul>"


def html_report(label: str, summary: dict, results: list[dict],
                goals: list[dict] | None = None, previous: dict | None = None) -> str:
    esc = html.escape
    parts = [f"<h1>QnA 평가 결과: {esc(label)}</h1>", f'<p class="sub">{esc(run_line(summary))}</p>']
    if goals:
        missed = sum(1 for item in goals if item["ok"] is False)
        parts.append(f"<h2>목표 달성 <span class='hint'>목표 {len(goals)}개 중 미달 {missed}개</span></h2>")
        parts.append(_table(["항목", "목표", "이번 값", "직전 대비", "결과"], [
            [esc(row[0]), esc(row[1]), row[2], row[3],
             f"<b class='{'bad' if row[4] == '미달' else 'good' if row[4] == '달성' else ''}'>{row[4]}</b>"]
            for row in goal_rows(goals, previous)], {1, 2, 3}))
    parts.append("<h2>지표</h2>")
    parts.append(_table(
        ["지표", "평균", "", "범위(95%)", "0.5 미만", "건수", "뜻"],
        [[f"{esc(METRIC_LABELS[name])}<div class='hint'>{name}</div>", number(item["mean"]), _bar(item["mean"]),
          interval(item["low"], item["high"]), weak_text(item), str(item["n"]),
          f"<span class='hint'>{esc(METRIC_HELP[name])}</span>"] for name, item in summary["metrics"].items()],
        {1, 3, 4, 5},
    ))
    parts.append("<h2>서비스 품질</h2>")
    parts.append(_table(["항목", "값", "뜻"], [[esc(name), esc(value), f"<span class='hint'>{esc(meaning)}</span>"]
                                           for name, value, meaning in service_lines(summary)], {1}))
    if len(summary["categories"]) > 1:
        names = list(summary["metrics"])
        parts.append("<h2>분류별 평균</h2>")
        parts.append(_table(
            ["분류", "건수"] + [METRIC_LABELS[name] for name in names],
            [[esc(category), str(item["n"])] + [number(item.get(name)) for name in names]
             for category, item in summary["categories"].items()],
            set(range(1, len(names) + 2)),
        ))
    parts.append("<h2>먼저 볼 질문 (점수가 낮은 순)</h2>")
    for row in weakest_rows(results):
        scores = " · ".join(f"{METRIC_LABELS[name]} {number(value)}" for name, value in row.get("scores", {}).items()
                            if value is not None)
        notes = "".join(f"<li>{esc(note)}</li>" for note in _row_notes(row))
        contexts = "".join(f"<pre>[{index}] {esc(text[:1500])}</pre>"
                           for index, text in enumerate(row.get("contexts") or [], 1))
        parts.append(
            f"<details><summary>[{esc(row['id'])}] {esc(row['question'])} "
            f"<span class='hint'>{esc(scores or '점수 없음')}</span></summary>"
            f"<ul>{notes}</ul><div class='hint'>답변</div><pre>{esc(row.get('answer') or '(없음)')}</pre>"
            + (f"<div class='hint'>기준 답변</div><pre>{esc(row['ground_truth'])}</pre>" if row.get("ground_truth") else "")
            + (f"<div class='hint'>검색된 근거</div>{contexts}" if contexts else "")
            + "</details>"
        )
    if summary["judge_errors"]:
        parts.append(f"<p class='hint'>판정 모델이 답을 제대로 내지 못해 빠진 점수가 {summary['judge_errors']}개 있습니다.</p>")
        parts += [f"<p class='hint'>이유 ({item['count']}개): {esc(item['reason'])}</p>"
                  for item in summary.get("judge_error_reasons") or []]
    if method_note(summary):
        parts.append(f"<p class='hint'>{esc(method_note(summary))}</p>")
    parts.append(_caveats())
    return _page(f"QnA 평가 결과: {label}", "".join(parts))


def html_comparison(first: str, second: str, comparison: dict, preference: dict | None) -> str:
    esc = html.escape
    parts = [f"<h1>QnA 비교: {esc(first)} → {esc(second)}</h1>",
             f'<p class="sub">두 결과에 모두 있는 질문 {comparison["shared"]}건으로 비교했습니다.'
             + (f' id는 같지만 질문 글이 다른 {len(comparison["mismatched"])}건은 뺐습니다.'
                if comparison.get("mismatched") else "") + "</p>"]
    parts.append(_table(
        ["지표", first, second, "차이", "차이의 범위(95%)", "뒤쪽이 나은 질문", "앞쪽이 나은 질문", "판단"],
        [[esc(METRIC_LABELS[name]), number(item["first"]), number(item["second"]), f"{item['difference']:+.2f}",
          interval(item["low"], item["high"]), str(item["second_better"]), str(item["first_better"]),
          f"<b>{esc(item['verdict'])}</b>"] for name, item in comparison["metrics"].items()],
        {1, 2, 3, 4, 5, 6},
    ))
    parts.append(f"<p class='hint'>차이의 범위가 0보다 완전히 위/아래면 한쪽이 높다고 보고, 범위가 "
                 f"±{comparison['margin']:.2f} 안이면 비슷하다고 봅니다. 그 밖은 질문 수가 부족해 판단할 수 없습니다.</p>")
    if preference:
        chance = sign_test(preference["first"], preference["second"])
        rows = [[f"{esc(second)} 승", str(preference["second"])], [f"{esc(first)} 승", str(preference["first"])],
                ["비김", str(preference["tie"])], ["순서에 따라 판정이 바뀜 (승패에서 제외)", str(preference["order"])]]
        if chance is not None:
            rows.append(["두 서비스가 실제로 같다면 이만큼 갈릴 가능성", f"{chance * 100:.1f}%"])
        parts.append("<h2>답변 맞대결</h2>")
        parts.append(_table(["결과", "건수"], rows, {1}))
    parts.append(_caveats())
    return _page(f"QnA 비교: {first} → {second}", "".join(parts))


def method_note(summary: dict) -> str:
    """Says how question fit and correctness were computed, and what the judge could not see."""
    return " ".join(filter(None, [_method_text(summary), _ragas_text(summary), _truncation_text(summary)]))


def _ragas_text(summary: dict) -> str:
    if not summary.get("ragas_rows"):
        return ""
    version = summary.get("ragas_version") or ""
    return (f"[ragas] 지표는 ragas 패키지{f' {version}' if version else ''}가 채점했습니다 "
            f"({summary['ragas_rows']}건). "
            + ("판정 문구는 한글 번역본을 썼습니다." if summary.get("ragas_language") == "korean"
               else "판정 문구는 ragas의 영어 원문입니다."))


def _truncation_text(summary: dict) -> str:
    count = summary.get("truncated_rows", 0)
    if not count:
        return ""
    return (f"근거가 길어 판정 모델에 일부만 보여 준 질문이 {count}건 있습니다 (조각당 6,000자, 전체 60,000자까지). "
            "이 질문들은 근거 충실도와 검색 재현율이 실제보다 낮게 나올 수 있습니다.")


def _method_text(summary: dict) -> str:
    embedded, judged = summary.get("embedding_rows", 0), summary.get("judge_method_rows", 0)
    if embedded and judged:
        return (f"계산 방식이 섞여 있습니다: {embedded}건은 임베딩 모델, {judged}건은 판정 모델로 계산했습니다. "
                "한 가지 방식으로 맞추려면 --fresh 로 다시 실행하세요.")
    if embedded:
        model = summary.get("embedding_model") or ""
        return (f"질문 적합도와 정답 일치도는 임베딩 모델{f'({model})' if model else ''}로 계산했습니다 "
                "(RAGAS 방식: 적합도는 질문 간 유사도 평균, 정답 일치도는 사실 일치 75% + 뜻 유사도 25%). "
                "유사도 값의 높낮이는 임베딩 모델마다 다르므로, 질문 적합도는 절대값보다 서비스 간 차이로 보세요.")
    if judged:
        return ("임베딩 모델이 설정되지 않아 질문 적합도와 정답 일치도를 판정 모델만으로 계산했습니다. "
                "EMBEDDING_BASE_URL, EMBEDDING_MODEL, EMBEDDING_API_KEY 를 설정하면 RAGAS 방식으로 계산합니다.")
    return ""


def _trend_chart(name: str, label: str, points: list[tuple[str, float | None, str]], goal: dict | None) -> str:
    """Small line chart of one measure over runs; the dashed line is the goal."""
    values = [value for _, value, _ in points if value is not None]
    if not values:
        return ""
    width, height, pad = 300, 90, 8
    extremes = values + ([goal["target"]] if goal else [])
    low, high = min(extremes), max(extremes)
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    span = high - low

    def x(index: int) -> float:
        return pad + (width - 2 * pad) * (index / max(1, len(points) - 1))

    def y(value: float) -> float:
        return height - pad - (height - 2 * pad) * ((value - low) / span)

    marks = [(x(index), y(value), when, value, version)
             for index, (when, value, version) in enumerate(points) if value is not None]
    line = " ".join(f"{px:.1f},{py:.1f}" for px, py, *_ in marks)
    dots = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="#2f6fde"><title>{html.escape(when)}: {value:.2f} '
        f"(질문지 판 {html.escape(version)})</title></circle>" for px, py, when, value, version in marks)
    goal_line = ""
    if goal:
        gy = y(goal["target"])
        goal_line = (f'<line x1="{pad}" x2="{width - pad}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="#c9541f" '
                     f'stroke-dasharray="4 3"/>')
    latest = values[-1]
    goal_text = ""
    if goal:
        goal_text = f" · 목표 {goal['target']:.2f} {'이상' if goal['kind'] == 'min' else '이하'}"
    return (f'<div class="chart"><b>{html.escape(label)}</b> <span class="hint">{html.escape(name)} · 최근 '
            f"{latest:.2f}{goal_text}</span>"
            f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">{goal_line}'
            f'<polyline points="{line}" fill="none" stroke="#2f6fde" stroke-width="2"/>{dots}</svg></div>')


def history_table(entries: list[dict], names: list[str], label_of) -> tuple[list[str], list[list[str]]]:
    headers = ["일시", "서비스", "질문지(판)", "건수"] + [label_of(name) for name in names] + ["미달"]
    rows = []
    for entry in entries:
        missed = [goal["label"] for goal in entry.get("goals") or [] if goal.get("ok") is False]
        rows.append([entry.get("time", ""), entry.get("service") or entry.get("label", ""),
                     f"{entry.get('dataset') or '-'} ({entry.get('dataset_version') or '-'})", str(entry.get("rows", "")),
                     *[goal_value({"value": entry.get("measures", {}).get(name)}) for name in names],
                     ", ".join(missed) or "-"])
    return headers, rows


def markdown_history(entries: list[dict], names: list[str], label_of) -> str:
    headers, rows = history_table(entries, names, label_of)
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def html_history(title: str, entries: list[dict], names: list[str], goals: dict, label_of) -> str:
    charts = []
    for name in names:
        points = [(entry.get("time", ""), entry.get("measures", {}).get(name), entry.get("dataset_version") or "-")
                  for entry in entries]
        rule = goals.get(name) if isinstance(goals.get(name), dict) else None
        goal = None
        if rule:
            kind = "min" if "min" in rule else "max" if "max" in rule else ""
            goal = {"kind": kind, "target": float(rule[kind])} if kind else None
        charts.append(_trend_chart(name, label_of(name), points, goal))
    headers, rows = history_table(entries, names, label_of)
    versions = {entry.get("dataset_version") for entry in entries}
    note = ""
    if len(versions) > 1:
        note = ("<p class='hint'>기간 중 질문지가 바뀌었습니다. 판이 다른 평가끼리는 수치를 그대로 비교하기 어렵습니다 "
                "(점에 마우스를 올리면 판이 보입니다).</p>")
    body = (f"<h1>{html.escape(title)}</h1><p class='sub'>평가 {len(entries)}회 · 점선은 목표</p>{note}"
            f"<div class='grid'>{''.join(charts)}</div><h2>평가 기록</h2>"
            + _table(headers, [[html.escape(cell) for cell in row] for row in rows], set(range(3, len(headers) - 1))))
    return _page(title, body)
