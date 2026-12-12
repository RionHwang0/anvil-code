"""Score answers with the ragas package.

This file runs on its own, in a Python that has ragas installed. The
evaluator starts it as a separate program, so the main program never has to
carry ragas and its dependencies.

    python ragas_bridge.py --check
    python ragas_bridge.py --input rows.jsonl --output scores.jsonl [--parallel 4]

Input, one JSON object per line:
    {"id", "question", "answer", "contexts": [...], "ground_truth", "metrics": ["ragas_faithfulness", ...]}
Output, one line per (id, metric), written as each finishes:
    {"id", "metric", "score": number | null, "error": "", "reason": ""}

Connection settings come from the environment:
    QA_RAGAS_BASE_URL, QA_RAGAS_API_KEY, QA_RAGAS_MODEL   the judging model (OpenAI-compatible)
    QA_RAGAS_LANGUAGE     korean (default) or english: the language of the judging prompts
    QA_RAGAS_PROMPTS      the Korean prompt file (default: ragas_prompts_ko.json next to this file)
    QA_RAGAS_MODE         english only: how structured replies are requested (json, md_json, tools, json_schema)
    QA_RAGAS_OPTIONS      JSON object of extra request options for the judging model (korean only)
    QA_RAGAS_TIMEOUT      seconds per request (default 300)

Korean: ragas keeps its scoring logic, but every prompt it sends is replaced by the
translation in the prompt file (instruction, examples and the surrounding wording),
and the request is sent by this file so that nothing in English is added on the way.
Each translation records a fingerprint of the English prompt it was made from; when
the installed ragas words that prompt differently, the metric is refused instead of
being scored with a translation that no longer matches.
    EMBEDDING_BASE_URL, EMBEDDING_MODEL, EMBEDDING_API_KEY   needed by some metrics
"""
from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import math
import os
import re
import sys

PREFIX = "ragas_"

# name -> (ragas class, constructor options, what the row must have, needs embeddings)
# "needs" uses the evaluator's field names; ARGUMENTS maps them to the names ragas uses.
METRICS = {
    "faithfulness": ("Faithfulness", {}, ("question", "answer", "contexts"), False),
    "answer_relevancy": ("AnswerRelevancy", {}, ("question", "answer"), True),
    "context_precision": ("", {}, ("question", "contexts"), False),  # class chosen per row, see below
    "context_recall": ("ContextRecall", {}, ("question", "contexts", "ground_truth"), False),
    "answer_correctness": ("AnswerCorrectness", {}, ("question", "answer", "ground_truth"), False),
    "factual_correctness": ("FactualCorrectness", {}, ("answer", "ground_truth"), False),
    # the same ragas metric in its "recall" mode: only whether the expected answer's claims are in the answer,
    # so an answer longer than the expected one is not marked down
    "factual_recall": ("FactualCorrectness", {"mode": "recall"}, ("answer", "ground_truth"), False),
    "context_entity_recall": ("ContextEntityRecall", {}, ("contexts", "ground_truth"), False),
    "noise_sensitivity": ("NoiseSensitivity", {}, ("question", "answer", "contexts", "ground_truth"), False),
    "response_groundedness": ("ResponseGroundedness", {}, ("answer", "contexts"), False),
    "context_relevance": ("ContextRelevance", {}, ("question", "contexts"), False),
    "answer_accuracy": ("AnswerAccuracy", {}, ("question", "answer", "ground_truth"), False),
    "semantic_similarity": ("SemanticSimilarity", {}, ("answer", "ground_truth"), True),
}
ARGUMENTS = {"question": "user_input", "answer": "response", "contexts": "retrieved_contexts",
             "ground_truth": "reference"}


# What the judging model answered while one score was being worked out (one list per score).
STEPS: contextvars.ContextVar = contextvars.ContextVar("steps", default=None)
NOTE_ITEMS = 5


def _short(text: object, limit: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def explain(name: str, steps: list[dict]) -> list[str]:
    """Why the score is what it is, in a few lines, from the judging model's own answers."""
    def gather(pick) -> list[str]:
        found: list[str] = []
        for step in steps:
            for text in pick(step):
                if text and text not in found:
                    found.append(text)
        return found[:NOTE_ITEMS]

    def line(title: str, items: list[str]) -> list[str]:
        return [f"{title}: " + " / ".join(items)] if items else []

    def unverified(step: dict) -> list[str]:
        return [_short(item.get("statement", "")) for item in step.get("statements") or []
                if isinstance(item, dict) and not item.get("verdict")]

    if name == "faithfulness":
        return line("근거에서 확인되지 않은 주장", gather(unverified))
    if name == "factual_correctness":
        return line("답변과 기준 답변 사이에 서로 확인되지 않은 주장", gather(unverified))
    if name == "factual_recall":
        return line("기준 답변의 내용 중 답변에서 확인되지 않은 것", gather(unverified))
    if name == "context_recall":
        return line("검색된 근거에서 찾지 못한 기준 답변 내용", gather(
            lambda step: [_short(item.get("statement", "")) for item in step.get("classifications") or []
                          if not item.get("attributed")]))
    if name == "answer_correctness":
        def group(key: str):
            return lambda step: [_short(item.get("statement", "")) for item in step.get(key) or []]
        return line("기준 답변과 맞지 않는 주장", gather(group("FP"))) + line("답변에 빠진 내용", gather(group("FN")))
    if name == "context_precision":
        return line("쓸모없다고 본 근거의 판정 이유", gather(
            lambda step: [_short(step.get("reason", ""))] if "verdict" in step and not step.get("verdict") else []))
    if name in ("response_groundedness", "context_relevance", "answer_accuracy"):
        ratings = [str(step["rating"]) for step in steps if "rating" in step]
        top = "4" if name == "answer_accuracy" else "2"
        return [f"판정 모델이 준 점수 (0~{top}): " + ", ".join(ratings)] if ratings else []
    return []


FREE_TEMPERATURE_NOTE = ("[ragas] 판정 모델이 temperature 0 을 받지 않아 모델 기본값으로 판정합니다. "
                         "같은 답변도 점수가 조금씩 달라질 수 있습니다.")
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


class PromptMismatch(Exception):
    pass


def language() -> str:
    return (os.environ.get("QA_RAGAS_LANGUAGE") or "korean").strip().lower()


def load_pack() -> dict:
    path = os.environ.get("QA_RAGAS_PROMPTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ragas_prompts_ko.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _prompt_key(prompt) -> str:
    kind = type(prompt)
    return kind.__module__.replace("ragas.", "", 1) + ":" + kind.__name__


def _fingerprint(prompt, probes: list[dict]) -> str:
    """Identifies the English prompt as ragas would send it for a few fixed inputs."""
    text = "\n".join(prompt.to_string(prompt.input_model(**probe)) for probe in probes)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _plain_schema(value, inside_properties: bool = False):
    """The output schema without its English titles and descriptions."""
    if isinstance(value, dict):
        return {key: _plain_schema(item, key in ("properties", "$defs"))
                for key, item in value.items()
                if inside_properties or key not in ("title", "description")}
    if isinstance(value, list):
        return [_plain_schema(item) for item in value]
    return value


def _prompts_of(metric) -> dict:
    from ragas.prompt.metrics.base_prompt import BasePrompt

    return {name: value for name, value in vars(metric).items() if isinstance(value, BasePrompt)}


def use_korean_prompts(metric, pack: dict) -> None:
    """Replace every prompt of this metric by its translation, or raise PromptMismatch."""
    scaffold = pack["scaffold"]
    for prompt in _prompts_of(metric).values():
        key = _prompt_key(prompt)
        entry = pack["prompts"].get(key)
        if entry is None:
            raise PromptMismatch(f"한글 번역본에 없는 판정 문구입니다: {key}")
        if entry.get("source") != _fingerprint(prompt, entry["probes"]):
            raise PromptMismatch(f"설치된 ragas의 판정 문구가 한글 번역본을 만들 때와 다릅니다: {key}")

        def build(items, prompt=prompt):
            return [(prompt.input_model(**item["input"]), prompt.output_model(**item["output"])) for item in items]

        examples = build(entry["examples"])
        example_sets = {name: build(items) for name, items in (entry.get("example_sets") or {}).items()}
        schema = json.dumps(_plain_schema(prompt.output_model.model_json_schema()), ensure_ascii=False)

        def to_string(data, entry=entry, examples=examples, example_sets=example_sets, schema=schema):
            chosen = examples
            if example_sets:
                chosen = example_sets.get(f"{getattr(data, 'atomicity', 'low')}|{getattr(data, 'coverage', 'low')}", examples)
            shown = "\n\n".join(
                f"{scaffold['example']} {number}\n{scaffold['input']}: {given.model_dump_json(indent=4)}\n"
                f"{scaffold['output']}: {wanted.model_dump_json(indent=4)}"
                for number, (given, wanted) in enumerate(chosen, 1))
            return (f"{entry['instruction']}\n{scaffold['schema']}\n{schema}\n{scaffold['quotes']}\n\n"
                    f"{scaffold['examples']}\n{shown}\n-----------------------------\n\n"
                    f"{scaffold['now']}\n{scaffold['input']}: {data.model_dump_json(indent=4, exclude_none=True)}\n"
                    f"{scaffold['output']}: ")

        prompt.instruction = entry["instruction"]
        prompt.examples = examples
        prompt.language = "korean"
        prompt.to_string = to_string


def first_json(text: str) -> dict:
    cleaned = THINK_RE.sub("", text or "")
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            value, _end = decoder.raw_decode(cleaned[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("판정 모델의 답에서 JSON을 찾지 못했습니다.")


def plain_llm(client, model: str, scaffold: dict, options: dict):
    """A model object for ragas that sends the prompt as it is: no wording is added on the way."""
    from ragas.llms.base import InstructorBaseRagasLLM

    fixed = {"temperature": 0}

    async def ask(messages):
        try:
            return await client.chat.completions.create(model=model, messages=messages, **{**options, **fixed})
        except Exception as error:
            # Some models take only their own temperature: judging goes on without the fixed one, and says so once.
            text = str(error).lower()
            refused = "temperature" in text and any(
                word in text for word in ("unsupported", "not support", "invalid", "only the default"))
            if not refused:
                raise
            if fixed.pop("temperature", None) is not None:
                print(FREE_TEMPERATURE_NOTE, file=sys.stderr, flush=True)
            return await client.chat.completions.create(model=model, messages=messages, **options)

    class PlainLLM(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model):
            return asyncio.run(self.agenerate(prompt, response_model))

        async def agenerate(self, prompt, response_model):
            messages = [{"role": "system", "content": scaffold["system"]}, {"role": "user", "content": prompt}]
            problem: Exception = ValueError("no reply")
            for _attempt in range(3):
                reply = await ask(messages)
                text = str(reply.choices[0].message.content or "")
                try:
                    parsed = response_model.model_validate(first_json(text))
                    steps = STEPS.get()
                    if steps is not None:
                        steps.append(parsed.model_dump())
                    return parsed
                except Exception as error:  # unreadable or incomplete: show the reply back and ask once more
                    problem = error
                    messages = [*messages[:2], {"role": "assistant", "content": text},
                                {"role": "user", "content": scaffold["retry"]}]
            raise problem

    return PlainLLM()


def _write(handle, record: dict) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def check() -> int:
    try:
        import ragas
    except Exception as error:  # not installed, or one of its dependencies is broken
        print(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}", "python": sys.executable}))
        return 3
    report = {"ok": True, "ragas": getattr(ragas, "__version__", ""), "python": sys.executable,
              "metrics": [PREFIX + name for name in METRICS], "language": language()}
    if language() == "korean":
        report["prompt_problems"] = korean_prompt_problems()
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _all_metric_objects():
    """One object of every metric class, built without any connection, to look at its prompts."""
    from unittest.mock import MagicMock

    import ragas.metrics.collections as collections
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    llm, embeddings = MagicMock(spec=InstructorBaseRagasLLM), MagicMock(spec=BaseRagasEmbedding)
    names = {item[0] for item in METRICS.values() if item[0]} | {"ContextPrecisionWithReference", "ContextPrecisionWithoutReference"}
    for class_name in sorted(names):
        kind = getattr(collections, class_name)
        if class_name == "SemanticSimilarity":
            yield class_name, kind(embeddings=embeddings)
        elif class_name == "AnswerRelevancy":
            yield class_name, kind(llm=llm, embeddings=embeddings)
        elif class_name == "AnswerCorrectness":
            yield class_name, kind(llm=llm, weights=[1.0, 0.0])
        else:
            yield class_name, kind(llm=llm)


def korean_prompt_problems() -> list[str]:
    """Metrics whose English prompts no longer match the translation, as readable lines."""
    try:
        pack = load_pack()
    except (OSError, ValueError) as error:
        return [f"한글 번역본을 읽지 못했습니다: {error}"]
    problems = []
    for class_name, metric in _all_metric_objects():
        try:
            use_korean_prompts(metric, pack)
        except PromptMismatch as error:
            problems.append(f"{class_name}: {error}")
    return problems


def stamp(path: str) -> int:
    """Record the fingerprint of each English prompt in the translation file (run when the translation is updated)."""
    import ragas

    with open(path, encoding="utf-8") as handle:
        pack = json.load(handle)
    seen = set()
    for _class_name, metric in _all_metric_objects():
        for prompt in _prompts_of(metric).values():
            key = _prompt_key(prompt)
            seen.add(key)
            if key in pack["prompts"]:
                pack["prompts"][key]["source"] = _fingerprint(prompt, pack["prompts"][key]["probes"])
            else:
                print("번역본에 없음:", key, file=sys.stderr)
    for key in set(pack["prompts"]) - seen:
        print("ragas에 없음:", key, file=sys.stderr)
    pack["ragas_version"] = getattr(ragas, "__version__", "")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(pack, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    return 0


def _clients(pack: dict | None):
    from openai import AsyncOpenAI

    timeout = float(os.environ.get("QA_RAGAS_TIMEOUT") or 300)
    client = AsyncOpenAI(base_url=os.environ.get("QA_RAGAS_BASE_URL") or None,
                         api_key=os.environ.get("QA_RAGAS_API_KEY") or "not-needed", timeout=timeout, max_retries=1)
    if pack is not None:
        try:
            options = json.loads(os.environ.get("QA_RAGAS_OPTIONS") or "{}")
        except ValueError:
            options = {}
        llm = plain_llm(client, os.environ["QA_RAGAS_MODEL"], pack["scaffold"], options if isinstance(options, dict) else {})
    else:
        import instructor
        from ragas.llms import llm_factory

        mode = getattr(instructor.Mode, (os.environ.get("QA_RAGAS_MODE") or "json").upper())
        llm = llm_factory(os.environ["QA_RAGAS_MODEL"], provider="openai", client=client, mode=mode, temperature=0)
    embeddings = None
    base_url = (os.environ.get("EMBEDDING_BASE_URL") or "").rstrip("/")
    model = os.environ.get("EMBEDDING_MODEL") or ""
    if base_url and model:
        from ragas.embeddings import OpenAIEmbeddings

        if base_url.endswith("/embeddings"):
            base_url = base_url[: -len("/embeddings")]
        embeddings = OpenAIEmbeddings(
            client=AsyncOpenAI(base_url=base_url, api_key=os.environ.get("EMBEDDING_API_KEY") or "not-needed",
                               timeout=timeout, max_retries=1),
            model=model,
        )
    return llm, embeddings


def _metric(name: str, row: dict, llm, embeddings, made: dict, pack: dict | None = None):
    """The ragas metric object for this row, and the reason it cannot be built ("" when it can)."""
    import ragas.metrics.collections as collections

    class_name, options, _needs, needs_embeddings = METRICS[name]
    if name == "context_precision":
        class_name = "ContextPrecisionWithReference" if row.get("ground_truth") else "ContextPrecisionWithoutReference"
    if needs_embeddings and embeddings is None:
        return None, "임베딩 모델이 설정되지 않았습니다 (EMBEDDING_BASE_URL, EMBEDDING_MODEL)."
    key = class_name + json.dumps(options, sort_keys=True)  # one class can serve two metrics with different options
    if key not in made:
        kind = getattr(collections, class_name)
        if name == "semantic_similarity":
            made[key] = kind(embeddings=embeddings, **options)
        elif name == "answer_relevancy":
            made[key] = kind(llm=llm, embeddings=embeddings, **options)
        elif name == "answer_correctness":
            # ragas: 75% agreement of facts + 25% similarity of meaning. Without an
            # embedding model only the facts can be compared.
            extra = {"embeddings": embeddings} if embeddings is not None else {"weights": [1.0, 0.0]}
            made[key] = kind(llm=llm, **extra, **options)
        else:
            made[key] = kind(llm=llm, **options)
        if pack is not None:
            try:
                use_korean_prompts(made[key], pack)
            except PromptMismatch as error:
                made[key] = error
    if isinstance(made[key], PromptMismatch):
        return None, f"{made[key]} (ragas 판이 바뀌었으면 한글 번역본을 새로 맞춰야 합니다.)"
    return made[key], ""


def _arguments(name: str, row: dict) -> tuple[dict, str]:
    needs = METRICS[name][2]
    if name == "context_precision":
        needs = ("question", "contexts", "ground_truth") if row.get("ground_truth") else ("question", "answer", "contexts")
    missing = [field for field in needs if not row.get(field)]
    if missing:
        return {}, "필요한 값이 없습니다: " + ", ".join(missing)
    return {ARGUMENTS[field]: row[field] for field in needs}, ""


async def _score(name: str, row: dict, llm, embeddings, made: dict, pack: dict | None = None) -> dict:
    record = {"id": row["id"], "metric": PREFIX + name, "score": None, "error": "", "reason": ""}
    arguments, problem = _arguments(name, row)
    metric = None
    if not problem:
        metric, problem = _metric(name, row, llm, embeddings, made, pack)
    if problem:
        record["error"] = problem
        return record
    steps: list[dict] = []
    STEPS.set(steps)  # each score runs as its own task, so this list belongs to this score only
    try:
        result = await metric.ascore(**arguments)
        value = float(result.value)
        if math.isnan(value):
            record["error"] = "ragas가 점수를 내지 못했습니다 (판정 모델의 답을 읽지 못함)."
        else:
            record["score"] = value
            record["reason"] = str(getattr(result, "reason", "") or "")[:2000]
            record["notes"] = explain(name, steps)
    except Exception as error:  # one failed question must not stop the rest
        record["error"] = f"{type(error).__name__}: {error}"[:500]
    return record


async def run(input_path: str, output_path: str, parallel: int) -> int:
    rows = [json.loads(line) for line in open(input_path, encoding="utf-8") if line.strip()]
    jobs = []
    unknown = set()
    for row in rows:
        for full_name in row.get("metrics") or []:
            name = full_name[len(PREFIX):] if full_name.startswith(PREFIX) else full_name
            if name in METRICS:
                jobs.append((name, row))
            else:
                unknown.add(full_name)
    if unknown:
        print("모르는 ragas 지표: " + ", ".join(sorted(unknown)), file=sys.stderr, flush=True)
    pack = load_pack() if language() == "korean" else None
    llm, embeddings = _clients(pack)
    made: dict = {}
    gate = asyncio.Semaphore(max(1, parallel))
    done = 0
    with open(output_path, "a", encoding="utf-8") as handle:

        async def work(name: str, row: dict) -> None:
            nonlocal done
            async with gate:
                record = await _score(name, row, llm, embeddings, made, pack)
            _write(handle, record)
            done += 1
            state = "실패: " + record["error"] if record["error"] else "완료"
            print(f"[ragas {done}/{len(jobs)}] {row['id']} {record['metric']} {state}", file=sys.stderr, flush=True)

        await asyncio.gather(*(work(name, row) for name, row in jobs))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stamp", default="", help="translation file to record the English prompt fingerprints in")
    parser.add_argument("--input", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.stamp:
        return stamp(args.stamp)
    if not (args.input and args.output):
        parser.error("--input 과 --output 이 필요합니다.")
    if check_quietly() != 0:
        return 3
    return asyncio.run(run(args.input, args.output, args.parallel))


def check_quietly() -> int:
    try:
        import ragas  # noqa: F401
    except Exception as error:
        print(f"ragas를 불러오지 못했습니다: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
