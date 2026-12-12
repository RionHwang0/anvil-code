"""RAGAS-style metrics judged by a language model, plus checks that need no model.

Three families share one table of names:
  built-in judged metrics   faithfulness, answer_relevancy, ... (this file)
  model-free checks         key_facts, doc_recall, doc_precision, doc_mrr, doc_ndcg (this file)
  ragas_*                   scored by the ragas package in a separate Python (ragas_engine.py)

Every metric returns ``{"score": float | None, "detail": {...}}``. ``None``
means the metric could not be computed for this row.
"""
from __future__ import annotations

import json
import math
import re

from anvil_code.qa_eval.dataset import doc_key
from anvil_code.qa_eval.embeddings import cosine

THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
MAX_CONTEXT_CHARS = 6000
MAX_CONTEXTS_TOTAL_CHARS = 60000
FACT_WEIGHT = 0.75
SIMILARITY_WEIGHT = 0.25
JSON_ONLY = "\n\n설명 없이 JSON 하나만 출력하세요."

METRIC_LABELS = {
    "faithfulness": "근거 충실도",
    "answer_relevancy": "질문 적합도",
    "context_precision": "검색 정밀도",
    "context_recall": "검색 재현율",
    "answer_correctness": "정답 일치도",
    "answer_coverage": "정답 포함률",
    "key_facts": "핵심 사실 포함률",
    "doc_recall": "정답 문서 재현율",
    "doc_precision": "정답 문서 정밀도",
    "doc_mrr": "첫 정답 문서 순위(MRR)",
    "doc_ndcg": "정답 문서 순위 점수(nDCG)",
}
RAGAS_PREFIX = "ragas_"
# name -> (label, what the row must have, help). The same names are known to ragas_bridge.py.
RAGAS_METRICS = {
    "ragas_faithfulness": ("근거 충실도 [ragas]", ("question", "answer", "contexts"),
                           "ragas Faithfulness: 답변의 주장 가운데 검색된 근거로 확인되는 비율."),
    "ragas_answer_relevancy": ("질문 적합도 [ragas]", ("question", "answer"),
                               "ragas AnswerRelevancy: 답변에서 거꾸로 만든 질문과 실제 질문의 유사도. 임베딩 모델이 필요합니다."),
    "ragas_context_precision": ("검색 정밀도 [ragas]", ("question", "contexts"),
                                "ragas ContextPrecision: 쓸모 있는 근거가 앞 순위에 놓인 정도 (기준 답변이 없으면 답변을 기준으로 봄)."),
    "ragas_context_recall": ("검색 재현율 [ragas]", ("question", "contexts", "ground_truth"),
                             "ragas ContextRecall: 기준 답변의 내용이 검색된 근거에 들어 있는 비율."),
    "ragas_answer_correctness": ("정답 일치도 [ragas]", ("question", "answer", "ground_truth"),
                                 "ragas AnswerCorrectness: 사실 일치 75% + 뜻 유사도 25% (임베딩 모델이 없으면 사실 일치만)."),
    "ragas_factual_correctness": ("사실 정확도 [ragas]", ("answer", "ground_truth"),
                                  "ragas FactualCorrectness: 답변과 기준 답변을 주장 단위로 맞춰 본 F1. "
                                  "기준 답변에 없는 내용도 감점하므로 길게 답하는 서비스는 낮게 나옵니다."),
    "ragas_factual_recall": ("사실 재현율 [ragas]", ("answer", "ground_truth"),
                             "ragas FactualCorrectness(recall): 기준 답변의 주장 가운데 답변에 들어 있는 비율. "
                             "답변이 기준 답변보다 길어도 감점하지 않습니다."),
    "ragas_context_entity_recall": ("근거 개체 재현율 [ragas]", ("contexts", "ground_truth"),
                                    "ragas ContextEntityRecall: 기준 답변의 이름·숫자 등이 근거에 들어 있는 비율."),
    "ragas_noise_sensitivity": ("잡음 민감도 [ragas] (낮을수록 좋음)", ("question", "answer", "contexts", "ground_truth"),
                                "ragas NoiseSensitivity: 근거 때문에 틀린 주장을 한 비율. 낮을수록 좋습니다."),
    "ragas_response_groundedness": ("근거 밀착도 [ragas]", ("answer", "contexts"),
                                    "ragas ResponseGroundedness: 답변이 근거에 얼마나 붙어 있는지 (0, 0.5, 1)."),
    "ragas_context_relevance": ("근거 관련도 [ragas]", ("question", "contexts"),
                                "ragas ContextRelevance: 검색된 근거가 질문과 관련 있는 정도 (0, 0.5, 1)."),
    "ragas_answer_accuracy": ("정답 정확도 [ragas]", ("question", "answer", "ground_truth"),
                              "ragas AnswerAccuracy: 답변이 기준 답변과 맞는 정도 (0, 0.5, 1)."),
    "ragas_semantic_similarity": ("뜻 유사도 [ragas]", ("answer", "ground_truth"),
                                  "ragas SemanticSimilarity: 답변과 기준 답변의 임베딩 유사도. 임베딩 모델이 필요합니다."),
}
# What "--engine ragas" scores unless --metrics names others.
RAGAS_DEFAULT_METRICS = ("ragas_context_recall", "ragas_context_precision", "ragas_faithfulness", "ragas_factual_recall")
RAGAS_NEEDS_EMBEDDING = ("ragas_answer_relevancy", "ragas_semantic_similarity")
LOWER_IS_BETTER = ("ragas_noise_sensitivity",)
# What a plain run scores (decided with the user 2026-12-11: the measures most used outside, two for the search and
# two for the answer, and nothing else unless asked):
#   search - Context Recall (is the reference answer in what was brought?), Context Precision (is what was brought of use?)
#   answer - Faithfulness (does the answer keep to what was brought?), Factual Correctness by recall (are the facts of
#            the reference answer in the answer? what the answer adds is not marked down) = answer_coverage here
DEFAULT_METRICS = ("context_recall", "context_precision", "faithfulness", "answer_coverage")
# "--metrics all": every metric this program scores itself.
ALL_BUILTIN_METRICS = tuple(METRIC_LABELS)
MODEL_FREE_METRICS = ("key_facts", "doc_recall", "doc_precision", "doc_mrr", "doc_ndcg")
METRIC_LABELS.update({name: item[0] for name, item in RAGAS_METRICS.items()})
METRIC_HELP = {
    "faithfulness": "답변의 주장 가운데 검색된 근거로 확인되는 비율. 낮으면 지어낸 내용이 있다는 뜻입니다.",
    "answer_relevancy": "답변이 질문이 물은 것에 답하고 있는 정도. 회피성 답변은 0점입니다.",
    "context_precision": "검색된 근거 중 쓸모 있는 것이 앞 순위에 놓인 정도.",
    "context_recall": "기준 답변의 내용이 검색된 근거 안에 들어 있는 비율. 낮으면 검색이 놓친 것입니다.",
    "answer_correctness": "답변과 기준 답변의 사실이 서로 맞는 정도 (빠진 것과 군더더기 모두 감점).",
    "answer_coverage": "기준 답변의 내용 가운데 답변에 맞게 들어 있는 비율. 답변이 기준 답변보다 길고 자세해도 감점하지 않습니다 "
                       "(정답 일치도와 같은 판정에서 계산).",
    "key_facts": "질문지에 적어 둔 필수 표현이 답변에 들어 있는 비율 (모델 판정 없이 글자 비교).",
    "doc_recall": "질문지에 적어 둔 정답 문서 가운데 서비스가 찾아온 비율 (모델 판정 없이 문서 이름 비교).",
    "doc_precision": "서비스가 찾아온 문서 가운데 정답 문서인 비율.",
    "doc_mrr": "찾아온 문서 중 첫 정답 문서의 순위를 뒤집은 값 (1위면 1, 2위면 0.5, 없으면 0).",
    "doc_ndcg": "정답 문서가 앞 순위에 몰려 있을수록 1에 가까운 값.",
    **{name: item[2] for name, item in RAGAS_METRICS.items()},
}
METRIC_NEEDS = {
    "faithfulness": ("answer", "contexts"),
    "answer_relevancy": ("answer",),
    "context_precision": ("contexts",),
    "context_recall": ("contexts", "ground_truth"),
    "answer_correctness": ("answer", "ground_truth"),
    "answer_coverage": ("answer", "ground_truth"),
    "key_facts": ("answer", "must_include"),
    "doc_recall": ("context_ids", "reference_docs"),
    "doc_precision": ("context_ids", "reference_docs"),
    "doc_mrr": ("context_ids", "reference_docs"),
    "doc_ndcg": ("context_ids", "reference_docs"),
    **{name: item[1] for name, item in RAGAS_METRICS.items()},
}
JUDGED_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness",
                  "answer_coverage")


class JudgeError(Exception):
    pass


def parse_json_reply(text: str) -> dict:
    cleaned = THINK_RE.sub("", text or "")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            value, _end = decoder.raw_decode(cleaned[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise JudgeError("판정 모델의 답에서 JSON을 찾지 못했습니다.")


def ask_json(judge, prompt: str, required: str) -> dict:
    """Ask the judge; one more try with a firmer instruction if the reply is unusable."""
    problem = ""
    for attempt in range(2):
        reply = judge(prompt + JSON_ONLY + (f'\n반드시 "{required}" 키를 포함하세요.' if attempt else ""))
        try:
            data = parse_json_reply(reply)
        except JudgeError as error:
            problem = str(error)
            continue
        if required in data:
            return data
        problem = f'판정 모델의 답에 "{required}" 항목이 없습니다.'
    raise JudgeError(problem)


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))


def format_contexts(contexts: list[str]) -> str:
    parts = []
    used = 0
    for index, context in enumerate(contexts, 1):
        text = context if len(context) <= MAX_CONTEXT_CHARS else context[:MAX_CONTEXT_CHARS] + " …(이하 생략)"
        if used + len(text) > MAX_CONTEXTS_TOTAL_CHARS:
            parts.append(f"[{index}] (분량 초과로 생략)")
            continue
        used += len(text)
        parts.append(f"[{index}] {text}")
    return "\n\n".join(parts)


def contexts_truncated(contexts: list[str]) -> bool:
    """Whether the judge saw less than the service retrieved."""
    return (any(len(context) > MAX_CONTEXT_CHARS for context in contexts)
            or sum(min(len(context), MAX_CONTEXT_CHARS) for context in contexts) > MAX_CONTEXTS_TOTAL_CHARS)


def _strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _numbered_verdicts(value: object, key: str, count: int) -> dict[int, dict]:
    verdicts: dict[int, dict] = {}
    for position, item in enumerate(value if isinstance(value, list) else [], 1):
        if not isinstance(item, dict) or key not in item:
            continue
        try:
            number = int(item.get("n", position))
        except (TypeError, ValueError):
            number = position
        if 1 <= number <= count:
            verdicts[number] = item
    return verdicts


def _truthy(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1", "y", "예")
    return bool(value)


def faithfulness(judge, row: dict, embed=None) -> dict:
    data = ask_json(judge, (
        "다음 답변을 사실 주장 단위로 나누세요. 각 주장은 혼자 읽어도 뜻이 통하는 한 문장으로 쓰고 "
        "(대명사 대신 실제 대상을 쓸 것), 답변에 없는 내용을 더하지 마세요. "
        "인사말, 안내 문구, 모르겠다는 말은 주장이 아닙니다. "
        "질문에 적힌 사실(날짜, 금액, 번호, 처한 상황)을 그대로 되풀이한 것과, 무엇을 확인해 보라는 권고도 "
        "주장이 아니므로 넣지 마세요.\n\n"
        f"질문: {row['question']}\n\n답변: {row['answer']}\n\n"
        '형식: {"statements": ["주장1", "주장2"]}'
    ), "statements")
    statements = _strings(data.get("statements"))
    if not statements:
        return {"score": None, "detail": {"note": "답변에 확인할 주장이 없습니다."}}
    data = ask_json(judge, (
        "아래 근거만 보고 각 주장이 근거에서 직접 확인되는지 판정하세요. "
        "상식으로는 맞더라도 근거에 없으면 false입니다.\n\n"
        f"근거:\n{format_contexts(row['contexts'])}\n\n주장:\n{_numbered(statements)}\n\n"
        '형식: {"verdicts": [{"n": 1, "supported": true, "reason": "짧은 이유"}]}'
    ), "verdicts")
    verdicts = _numbered_verdicts(data.get("verdicts"), "supported", len(statements))
    if not verdicts:
        raise JudgeError("근거 충실도 판정 결과가 비어 있습니다.")
    judged = [
        {"statement": statements[number - 1], "supported": _truthy(item["supported"]),
         "reason": str(item.get("reason") or "")}
        for number, item in sorted(verdicts.items())
    ]
    supported = sum(1 for item in judged if item["supported"])
    return {"score": supported / len(judged), "detail": {"statements": judged}}


def answer_relevancy(judge, row: dict, embed=None) -> dict:
    data = ask_json(judge, (
        "아래 답변만 보고, 사용자가 무엇을 물었기에 이런 답변이 나왔을지 추정해 질문을 3개 만드세요. "
        "각 질문은 답변 전체가 그 답이 되도록 쓰고 (답변의 한 문장만 겨냥하지 말 것), 표현만 서로 다르게 하세요. "
        "그리고 답변이 실질 내용 없이 피하는 답(모르겠다, 확인할 수 없다, 자료에 없다, 담당 부서에 문의하라 등)"
        "인지 판정하세요. 내용을 답한 뒤 덧붙인 문의 안내는 피하는 답이 아닙니다. "
        "문서나 기준마다 답이 다르다고 하면서 각 문서의 답(가능 여부, 값, 조건)을 구체적으로 나란히 적은 답변도 "
        "피하는 답이 아닙니다. 무엇이 어떻게 다른지 적지 않고 \"경우에 따라 다르다\"고만 하면 피하는 답입니다.\n\n"
        f"답변: {row['answer']}\n\n"
        '형식: {"questions": ["질문1", "질문2", "질문3"], "noncommittal": false}'
    ), "questions")
    noncommittal = _truthy(data.get("noncommittal"))
    questions = _strings(data.get("questions"))[:5]
    if noncommittal or not questions:
        return {"score": 0.0, "detail": {"noncommittal": True, "generated_questions": questions}}
    if embed is not None:
        # RAGAS: mean cosine similarity between the real question and the questions
        # the answer appears to be answering.
        vectors = embed([row["question"], *questions])
        similarities = [cosine(vectors[0], vector) for vector in vectors[1:]]
        return {"score": max(0.0, sum(similarities) / len(similarities)),
                "detail": {"noncommittal": False, "generated_questions": questions, "method": "embedding",
                           "similarities": [round(value, 4) for value in similarities]}}
    data = ask_json(judge, (
        "원래 질문과 각 후보 질문이 같은 정보를 구하는지 판정하세요. 표현이나 자세한 정도가 달라도 됩니다.\n"
        "2 = 같은 정보를 구한다 (후보가 원래 질문을 포함해 조금 더 넓게 묻는 경우도 2)\n"
        "1 = 같은 대상을 다루지만 구하는 정보가 다르다\n"
        "0 = 다른 대상을 묻는다\n\n"
        f"원래 질문: {row['question']}\n\n후보 질문:\n{_numbered(questions)}\n\n"
        '형식: {"scores": [{"n": 1, "score": 2}]}'
    ), "scores")
    verdicts = _numbered_verdicts(data.get("scores"), "score", len(questions))
    if not verdicts:
        raise JudgeError("질문 적합도 판정 결과가 비어 있습니다.")
    points = []
    for item in verdicts.values():
        try:
            points.append(min(2.0, max(0.0, float(item["score"]))) / 2)
        except (TypeError, ValueError):
            continue
    if not points:
        raise JudgeError("질문 적합도 점수를 읽지 못했습니다.")
    return {"score": sum(points) / len(points),
            "detail": {"noncommittal": False, "generated_questions": questions, "method": "judge"}}


def context_precision(judge, row: dict, embed=None) -> dict:
    reference = row["ground_truth"] or row["answer"]
    if not reference:
        return {"score": None, "detail": {"note": "기준 답변도 답변도 없습니다."}}
    contexts = row["contexts"]
    data = ask_json(judge, (
        "아래 질문에 기준 답변처럼 답하려 할 때, 각 근거 조각이 실제로 쓸모가 있는지 판정하세요. "
        "주제만 비슷하고 답에 필요한 내용이 없으면 false입니다.\n\n"
        f"질문: {row['question']}\n\n기준 답변: {reference}\n\n근거 조각:\n{format_contexts(contexts)}\n\n"
        '형식: {"verdicts": [{"n": 1, "useful": true, "reason": "짧은 이유"}]}'
    ), "verdicts")
    verdicts = _numbered_verdicts(data.get("verdicts"), "useful", len(contexts))
    if not verdicts:
        raise JudgeError("검색 정밀도 판정 결과가 비어 있습니다.")
    useful = [_truthy(verdicts[number]["useful"]) if number in verdicts else False
              for number in range(1, len(contexts) + 1)]
    hits = 0
    total = 0.0
    for position, flag in enumerate(useful, 1):
        if flag:
            hits += 1
            total += hits / position
    return {"score": total / hits if hits else 0.0,
            "detail": {"useful": useful, "reference": "ground_truth" if row["ground_truth"] else "answer"}}


def context_recall(judge, row: dict, embed=None) -> dict:
    data = ask_json(judge, (
        "기준 답변을 사실 문장 단위로 나누고, 각 문장의 내용이 아래 근거에서 확인되는지 판정하세요.\n\n"
        f"기준 답변: {row['ground_truth']}\n\n근거:\n{format_contexts(row['contexts'])}\n\n"
        '형식: {"statements": [{"statement": "문장", "attributed": true}]}'
    ), "statements")
    items = [item for item in data.get("statements") or [] if isinstance(item, dict) and "attributed" in item]
    if not items:
        raise JudgeError("검색 재현율 판정 결과가 비어 있습니다.")
    judged = [{"statement": str(item.get("statement") or ""), "attributed": _truthy(item["attributed"])}
              for item in items]
    return {"score": sum(1 for item in judged if item["attributed"]) / len(judged),
            "detail": {"statements": judged}}


def answer_correctness(judge, row: dict, embed=None) -> dict:
    data = ask_json(judge, (
        "답변과 기준 답변을 사실 주장 단위로 비교해 네 묶음으로 나누세요.\n"
        "- matched: 답변에 있고 기준 답변과 일치하는 주장\n"
        "- extra: 답변에 있지만 기준 답변에는 없는 주장 (틀렸다는 뜻은 아님)\n"
        "- missing: 기준 답변에 있지만 답변에서 빠진 주장\n"
        "- contradicted: 답변이 기준 답변과 서로 어긋나는 주장 (숫자, 기한, 조건, 가능 여부가 다름). "
        "어긋나는 주장은 extra에 넣지 말고 여기에만 넣으세요.\n"
        "규칙: 한 주장은 한 묶음에만 넣습니다. 뜻이 같으면 표현이 달라도 matched입니다. "
        "질문에 나온 대상을 답변이 되풀이한 것(주어를 다시 쓴 것), 인사말, 안내 문구는 주장이 아니므로 "
        "어느 묶음에도 넣지 않습니다. extra는 기준 답변에 없는 새로운 사실일 때만 씁니다.\n"
        "문서마다 답이 다른 경우: 답변이 \"문서마다 다르다\"고 밝히고 문서별 답을 나란히 적었으며 그 가운데 한쪽이 "
        "기준 답변과 일치하면, 일치하는 쪽의 주장은 matched에 넣고 다른 문서의 답으로 밝혀 적은 쪽은 extra에 넣습니다 "
        "(contradicted가 아님). 어느 문서의 답인지 밝히지 않고 기준 답변과 다른 결론을 답변 자신의 결론으로 내면 "
        "contradicted입니다. 나란히 적은 답 가운데 기준 답변과 일치하는 쪽이 없으면 기준 답변의 주장은 missing입니다.\n\n"
        f"질문: {row['question']}\n\n답변: {row['answer']}\n\n기준 답변: {row['ground_truth']}\n\n"
        '형식: {"matched": [], "extra": [], "missing": [], "contradicted": []}'
    ), "matched")
    groups = {name: _strings(data.get(name)) for name in ("matched", "extra", "missing", "contradicted")}
    groups["extra"] = [item for item in groups["extra"] if not _only_restates(item, row["question"], groups["matched"])]
    hit = len(groups["matched"])
    # A claim the reference does not have is not marked down (decided 2026-12-11): a thorough answer adds procedure,
    # papers and cautions the short reference never lists. It stays in the detail for the reader. Unlike RAGAS here.
    wrong = len(groups["contradicted"])
    lost = len(groups["missing"]) + len(groups["contradicted"])
    if hit + wrong + lost == 0:
        return {"score": None, "detail": {"note": "비교할 주장이 없습니다."}}
    factual = hit / (hit + 0.5 * (wrong + lost))
    if embed is None:
        return {"score": factual, "detail": {**groups, "factual": factual, "method": "judge"}}
    # RAGAS: 75% agreement of facts, 25% similarity of meaning between the two texts.
    first, second = embed([row["answer"], row["ground_truth"]])
    similarity = max(0.0, cosine(first, second))
    return {"score": FACT_WEIGHT * factual + SIMILARITY_WEIGHT * similarity,
            "detail": {**groups, "factual": factual, "similarity": round(similarity, 4), "method": "embedding"}}


def answer_coverage(judge, row: dict, embed=None) -> dict:
    """How much of the expected answer the answer holds. What the answer says beyond it is not counted
    against it, so a long, thorough answer is not marked down the way answer_correctness marks it.
    Uses the comparison answer_correctness already made for the row; asks for it only when there is none."""
    groups = (row.get("details") or {}).get("answer_correctness") or {}
    if "matched" not in groups:
        groups = answer_correctness(judge, row, None)["detail"]
    hit = len(groups.get("matched") or [])
    lost = len(groups.get("missing") or []) + len(groups.get("contradicted") or [])
    if hit + lost == 0:
        return {"score": None, "detail": {"note": "비교할 주장이 없습니다."}}
    return {"score": hit / (hit + lost), "detail": {"matched": hit, "missing": len(groups.get("missing") or []),
                                                     "contradicted": len(groups.get("contradicted") or [])}}


def _only_restates(claim: str, question: str, matched: list[str]) -> bool:
    """True when an "extra" claim adds nothing: once the matched claims are
    taken out of it, all that is left is wording from the question itself
    (judges often list the repeated subject of the question as an extra fact)."""
    def squash(text: str) -> str:
        return re.sub(r"[\s?.!,·]+", "", text).lower()

    rest = squash(claim)
    for item in sorted(matched, key=len, reverse=True):
        rest = rest.replace(squash(item), "")
    return rest in squash(question)


def _plain(text: str) -> str:
    return re.sub(r"[\s,]+", "", text).lower()


def key_facts(_judge, row: dict, embed=None) -> dict:
    answer = _plain(row["answer"])
    found = []
    missing = []
    for spellings in row["must_include"]:
        (found if any(_plain(item) in answer for item in spellings) else missing).append(spellings[0])
    return {"score": len(found) / len(row["must_include"]), "detail": {"found": found, "missing": missing}}


_doc_key = doc_key


def _doc_ranking(row: dict) -> tuple[list[str], set[str]]:
    """The documents the service returned, each once and in order, and the documents that count as right."""
    ranking: list[str] = []
    for name in row["context_ids"]:
        key = _doc_key(name)
        if key and key not in ranking:  # several passages of one document count as that document once
            ranking.append(key)
    return ranking, {_doc_key(name) for name in row["reference_docs"] if _doc_key(name)}


def _doc_detail(row: dict) -> dict:
    ranking, _wanted = _doc_ranking(row)
    extra = list(dict.fromkeys(str(name).strip() for name in row["context_ids"] if _doc_key(name) and _doc_key(name) not in _wanted))
    return {"found": [name for name in row["reference_docs"] if _doc_key(name) in ranking],
            "missing": [name for name in row["reference_docs"] if _doc_key(name) not in ranking],
            "extra": extra,          # returned, but not one of the expected documents
            "retrieved": len(ranking)}


def doc_recall(_judge, row: dict, embed=None) -> dict:
    ranking, wanted = _doc_ranking(row)
    return {"score": len(wanted & set(ranking)) / len(wanted), "detail": _doc_detail(row)}


def doc_precision(_judge, row: dict, embed=None) -> dict:
    ranking, wanted = _doc_ranking(row)
    return {"score": len(wanted & set(ranking)) / len(ranking), "detail": _doc_detail(row)}


def doc_mrr(_judge, row: dict, embed=None) -> dict:
    ranking, wanted = _doc_ranking(row)
    first = next((position for position, name in enumerate(ranking, 1) if name in wanted), 0)
    return {"score": 1 / first if first else 0.0, "detail": {"first_rank": first or None}}


def doc_ndcg(_judge, row: dict, embed=None) -> dict:
    ranking, wanted = _doc_ranking(row)
    gained = sum(1 / math.log2(position + 1) for position, name in enumerate(ranking, 1) if name in wanted)
    ideal = sum(1 / math.log2(position + 1) for position in range(1, min(len(wanted), len(ranking)) + 1))
    return {"score": gained / ideal if ideal else 0.0, "detail": {}}


METRIC_FUNCTIONS = {
    "faithfulness": faithfulness,
    "answer_relevancy": answer_relevancy,
    "context_precision": context_precision,
    "context_recall": context_recall,
    "answer_correctness": answer_correctness,
    "answer_coverage": answer_coverage,
    "key_facts": key_facts,
    "doc_recall": doc_recall,
    "doc_precision": doc_precision,
    "doc_mrr": doc_mrr,
    "doc_ndcg": doc_ndcg,
}


def applicable_metrics(row: dict, wanted: list[str]) -> list[str]:
    """Metrics this row has the data for. A question with no answer in the
    material is only checked for whether the service declined to answer."""
    if not row.get("answerable", True):
        return [name for name in wanted if name == "answer_relevancy" and row.get("answer")]
    found = [name for name in wanted if all(row.get(field) for field in METRIC_NEEDS[name])]
    if "ragas_context_precision" in found and not (row.get("ground_truth") or row.get("answer")):
        found.remove("ragas_context_precision")
    return found


def compare_answers(judge, question: str, ground_truth: str, first: str, second: str) -> str:
    """Which of two answers serves the user better: "first", "second" or "tie"."""
    reference = f"기준 답변: {ground_truth}\n\n" if ground_truth else ""
    data = ask_json(judge, (
        "같은 질문에 대한 두 답변 중 어느 쪽이 직원에게 더 도움이 되는지 판정하세요. "
        "정확성을 가장 먼저 보고, 그다음 빠진 내용이 없는지, 마지막으로 읽기 쉬운지를 봅니다. "
        "길다는 이유만으로 더 좋게 보지 마세요. 차이가 뚜렷하지 않으면 tie입니다.\n\n"
        f"질문: {question}\n\n{reference}답변 A: {first}\n\n답변 B: {second}\n\n"
        '형식: {"reason": "짧은 이유", "winner": "A" | "B" | "tie"}'
    ), "winner")
    winner = str(data.get("winner") or "").strip().upper()
    return {"A": "first", "B": "second"}.get(winner, "tie")
