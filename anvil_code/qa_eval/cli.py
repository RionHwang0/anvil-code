"""The ``qa-eval`` command."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from anvil_code.qa_eval.dataset import DatasetError, load_dataset, write_templates
from anvil_code.qa_eval.embeddings import EmbeddingError, embedder_from_env
from anvil_code.qa_eval import ragas_engine
from anvil_code.qa_eval.embeddings import embedding_settings
from anvil_code.qa_eval.metrics import (
    ALL_BUILTIN_METRICS,
    DEFAULT_METRICS,
    METRIC_LABELS,
    MODEL_FREE_METRICS,
    RAGAS_DEFAULT_METRICS,
    RAGAS_METRICS,
    RAGAS_NEEDS_EMBEDDING,
    RAGAS_PREFIX,
)
from anvil_code.qa_eval.report import (
    html_comparison,
    html_report,
    interval,
    markdown_comparison,
    markdown_report,
    number,
    percent,
    service_lines,
)
from anvil_code.qa_eval.review import HUMAN_COLUMN, agreement, write_sheet
from anvil_code.qa_eval.runner import (
    SUMMARY_FILE,
    compare_runs,
    needs_judge,
    pairwise_preference,
    read_results,
    run_evaluation,
    summarize,
)
from anvil_code.qa_eval import store
from anvil_code.qa_eval.report import goal_rows, html_history, markdown_history
from anvil_code.qa_eval.target import TargetError, check_target, load_target

DEFAULT_OUT = "qa-eval-results"

GUIDE = """QnA 서비스 평가 (qa-eval)

LLM + RAG 방식의 질의응답 서비스를 질문지로 평가하고, 목표와 이력을 관리합니다.
지표는 두 가지 방식으로 계산할 수 있습니다. 판정은 어느 쪽이든 지금 연결된 모델이 합니다.
   내장 방식 (기본)   RAGAS와 같은 계산을 추가 패키지 없이 합니다.
   ragas 방식        ragas 패키지가 직접 채점합니다 (--engine ragas, 아래 7번).

평가 폴더 (기본 ./qa-eval, 바꾸려면 --home 폴더 또는 환경 변수 QA_EVAL_HOME)
   config.json              부를 서비스(services)와 목표(goals)
   datasets/<이름>.jsonl     관리하는 질문지 (한 줄에 한 문항)
   runs/                    평가 결과
   history.jsonl            평가할 때마다 한 줄씩 쌓이는 이력

0) 평가 순서와 보고 양식은 {cmd} manual 에 있습니다 (평가를 맡으면 먼저 읽으세요. 평가 폴더의 MANUAL.md 와 같은 글).

1) 처음 한 번
   {cmd} init                       평가 폴더와 config.json 예시를 만듭니다.
   config.json 의 services 에 서비스 호출 방법을, goals 에 목표를 적습니다.
   {cmd} connect http://서버:포트      평가 설정을 알려 주는 서비스(Anvil Code 등, GET /api/eval/setup)는 이 명령 하나로
                                    호출 방법·근거·문서 이름 경로·목표가 config.json 에 들어갑니다. 직접 적지 않아도 됩니다.

2) 질문지 관리 (파일을 직접 고치지 말고 이 명령을 쓰세요. 변경 기록과 판 번호가 남습니다)
   {cmd} dataset import 파일 --name 이름 [--draft]   csv/xlsx/jsonl 을 넣거나 합칩니다 (id가 같으면 수정)
   {cmd} dataset list                                질문지 목록
   {cmd} dataset check 이름                          중복, 빠진 기준 답변 등 점검
   {cmd} dataset show 이름 [--id a,b] [--status draft] [--category 분류] [--find 글자] [--full]
   {cmd} dataset add 이름 --question "..." --ground-truth "..." [--category 분류]
         [--must-include "표현1|다른표기;표현2"] [--reference-docs "문서A;문서B"]
         [--unanswerable] [--source 출처] [--note 메모] [--draft]
   {cmd} dataset update 이름 --id q012 [--question ...] [--ground-truth ...] [--answerable Y|N] ...
   {cmd} dataset approve 이름 --id a,b | --all       검토 전 문항을 평가에 쓰도록 승인
   {cmd} dataset retire 이름 --id a,b --note 이유     평가에서 제외 (지우지 않음), 되살리기는 restore
   {cmd} dataset export 이름 파일.csv                 엑셀에서 고칠 수 있게 내보내기
   {cmd} dataset log 이름 [--id q012] [--full]        변경 기록 (바뀌기 전·후 내용 포함)
   {cmd} reference-docs 이름 --docs 원천문서폴더      질문마다 정답 문서를 원천문서 폴더에서 찾아 질문지에 적습니다 (아래 2-1)
   문항 상태: active(사용 중)만 평가에 쓰입니다. draft(검토 전)는 사람이 승인해야 쓰입니다.
   어시스턴트가 넣거나 질문·정답을 고친 문항은 자동으로 검토 전이 됩니다. 출처(--source)를 적으세요.
   승인(approve)과 되살리기(restore)는 사람이 확인하고 실행합니다.

   질문지 열 (열 이름은 한글도 됩니다)
   question(질문) 필수 · ground_truth(정답) · category(분류) · must_include(핵심사실)
   reference_docs(정답문서: 이 질문에 답하려면 찾아와야 하는 문서의 이름이나 id, 여러 개는 ; 로 구분)
   answerable(답변가능, N이면 자료에 답이 없는 질문) · status(상태) · source(출처) · note(메모)
   평가용 파일에만 쓰는 열: answer(답변), contexts(근거), context_ids(검색문서: 찾아온 문서의 이름이나 id),
                          latency_s(응답시간, 초), first_token_s(첫응답시간, 초)

2-1) 정답 문서 찾기 (검색 품질을 재려면 질문마다 정답 문서가 있어야 합니다)
   {cmd} reference-docs 이름 --docs 원천문서폴더
   원천문서를 한 폴더에 모아 두면(하위 폴더 포함. txt, md, csv, json, html, docx, xlsx, pptx, pdf), 질문마다 답이 들어 있는
   문서를 찾아 reference_docs(정답문서)에 파일 이름으로 적습니다. 그다음 run 을 하면 정답 문서 재현율·정밀도·MRR·nDCG 가 나옵니다.
   찾는 방법: 질문·기준 답변과 글이 가까운 문서를 후보로 고르고, 판정 모델이 후보를 읽어 답이 적혀 있는지 판정하며,
             판정 모델이 근거로 든 문장이 그 문서에 실제로 있을 때만 정답 문서로 넣습니다.
             답이 다 적힌 문서를 정답 문서로 삼고, 답의 일부만 적힌 문서는 답이 다 적힌 문서가 하나도 없을 때만 넣습니다.
   옵션: --id a,b  --limit N  --candidates 8(질문마다 읽을 후보 문서 수, 0이면 모든 문서)  --redo(이미 적힌 문항도 다시)
         --fresh(전에 받아 둔 판정을 쓰지 않고 판정 모델에 다시 물음. 없으면 질문·문서가 그대로인 문항은 다시 묻지 않습니다)
         --dry-run(질문지는 고치지 않고 결과만)  --parallel 4  --judge-model 이름  --no-embedding
   결과: 평가 폴더의 reference-docs/이름.csv 에 문항마다 읽은 문서, 판정, 근거 문장이 남습니다.
         틀린 것은 dataset update 이름 --id q012 --reference-docs "문서A;문서B" 로 고칩니다.
   이미 정답 문서가 적힌 문항과 답이 없는 질문(answerable=N)은 건너뜁니다. 폴더는 config.json 의 "docs" 에 적어 둘 수도 있습니다.
   문서 이름 비교: 파일 이름으로 비교하며 폴더와 확장자, 띄어쓰기, 대소문자는 무시합니다 ("자료/규정.pdf" = "규정.pdf" = "규정").

2-2) 서비스마다 문서 이름이 다를 때 (근거 글을 원천문서와 맞추기)
   {cmd} run 이름 --service new --docs 원천문서폴더      (config.json 에 "docs": "폴더" 를 적어 두면 --docs 없이도 됩니다)
   서비스가 문서를 번호(doc_0132)나 제목으로 부르면 이름만으로는 정답 문서인지 알 수 없습니다. 원천문서 폴더를 주면
   서비스가 찾아온 근거 글이 어느 원천문서에 들어 있는지를 글자로 맞춰, 그 원천문서 이름으로 검색 점수를 계산합니다.
   맞추는 순서: ① 서비스가 준 이름이 원천문서 파일 이름과 같으면 그 문서  ② 근거 글이 원천문서에 그대로 들어 있으면 그 문서
               ③ 그대로는 없어도 글자가 60% 이상 겹치면 그 문서 (기준은 config.json 의 "docOverlap": 0.6)
               ④ 같은 글이 여러 문서에 있으면, 그 가운데 서비스가 준 이름과 파일 이름이 뚜렷이 가까운 문서
               ⑤ 글로 정하지 못하면, 같은 이름으로 온 다른 근거들이 가리킨 문서 (이름 대응표)
   어느 원천문서인지 알 수 없는 근거(원천문서에서 찾지 못함, 같은 글이 여러 문서에 있음)는 틀린 문서로 세지 않고
   검색 점수에서 빼며, 몇 개를 뺐는지 알려 줍니다. 뺀 근거가 많으면 검색 점수를 그대로 믿기 어렵습니다.
   이름 대응표: 평가 폴더의 doc-names/서비스이름.json 에 "서비스가 부르는 이름 → 원천문서 파일"이 쌓입니다.
               틀린 대응은 그 파일의 fixed 에 바르게 적으면 그쪽이 먼저 쓰입니다. 근거 글을 돌려주지 않는 서비스는
               fixed 에 대응을 직접 적어야 합니다.
   조건: 서비스 설정의 contexts(근거 글)와 contextIds(문서 이름)가 같은 순서, 같은 개수로 와야 이름 대응표가 만들어집니다.
        개수가 다르면 근거 글만으로 맞춥니다.
   끝난 평가를 다시 맞춰 보려면: {cmd} retrieval 결과폴더 --docs 원천문서폴더 [--service 이름]

3) 평가
   {cmd} run 이름 --service new                      관리하는 질문지로 config 의 서비스를 평가
   {cmd} run answers.csv --label 기존서비스           받아 둔 답변 파일을 평가 (직접 부를 수 없는 서비스)
   {cmd} run questions.csv --target target.json      질문지 파일과 호출 설정 파일을 직접 지정
   {cmd} run 이름 --answers 기존답변.csv --label 기존서비스   받아 둔 답변을 관리 질문지에 붙여 평가
         (빈 답변표는 dataset export 이름 파일.csv --blank-answers 로 만듭니다)
   옵션: --metrics a,b  --limit N  --collect-only(답변만 수집)  --judge-model 이름  --out 폴더
         --parallel 4(판정 동시 수)  --service-parallel N(서비스에 한 번에 묻는 질문 수, 기본 16)
         --retry-failed(실패한 호출과 빠진 판정만 다시)  --fresh(처음부터)
         --no-embedding  --no-history  --gate(목표 미달이면 종료 코드 1)
         --engine builtin|ragas|both(채점 방식, 기본 builtin 또는 config.json 의 engine)
   먼저 서비스에서 답변을 모으고(answers.jsonl), 그다음 판정합니다(results.jsonl).
   서비스에는 한 번에 16건씩 묻습니다. 바꾸려면 --service-parallel N, 또는 config.json 의 "serviceParallel": N
   (서비스마다 다르게 하려면 services.<이름> 안에 "parallel": N). 응답 시간은 동시에 그만큼 물을 때의 값이므로,
   한 건씩 물을 때의 응답 시간을 재려면 1로 둡니다. 서비스가 동시 요청을 못 받으면(오류·시간 초과가 늘면) 줄이세요.
   결과 폴더에 summary.json, report.md, report.html 이 생깁니다.
   끊기면 같은 --out 으로 다시 실행해 이어 합니다. 질문 전체를 평가했을 때만 이력에 남습니다.

4) 목표와 이력
   {cmd} goals                      지금 목표와, 목표로 쓸 수 있는 항목 이름
   {cmd} retrieval 결과폴더          검색 품질만 따로: 정답 문서 재현율·정밀도·MRR·nDCG 와, 질문별로 못 찾은 정답 문서·
                                    함께 가져온 다른 문서 (모델을 부르지 않습니다. 평가가 끝난 결과에 바로 씁니다)
   {cmd} history [--service new] [--dataset 이름] [--last 20]    추이 표와 그림(history.html)
   config.json 의 goals 예: {{"answer_correctness": {{"min": 0.8, "max_drop": 0.05}}, "latency_p95": {{"max": 15}},
                              "answer_correctness@퇴직연금": {{"min": 0.85}}}}
   min 이상 / max 이하 / max_drop 직전보다 이만큼 넘게 떨어지면 미달 / max_rise 직전보다 이만큼 넘게 오르면 미달
   항목 뒤에 @분류 를 붙이면 그 분류의 평균에 목표를 겁니다.
   평가할 때마다 목표 달성 여부와 직전 평가 대비 변화를 보여 줍니다.
   질문지가 바뀌면 판 번호가 달라지고, 판이 다른 평가는 그대로 비교하기 어렵다고 알려 줍니다.

5) 두 서비스 비교 (교체 여부 판단)
   {cmd} compare 기존결과폴더 새결과폴더 [--pairwise] [--margin 0.05]

6) 판정 모델을 믿어도 되는지 확인
   {cmd} sheet 결과폴더 --n 30      사람이 O/X를 적을 표(review.csv)
   {cmd} agreement review.csv       사람 판정과 판정 모델의 일치율
   {cmd} stability 결과폴더 --n 10  같은 답변을 한 번 더 판정해 점수가 얼마나 흔들리는지 (ragas 점수 포함)
   {cmd} judge-check 이름 --n 20 --engine both
                                    사람 없이 판정이 맞는지 점검: 질문지의 기준 답변을 그대로 답변으로 넣으면 높게,
                                    다른 질문의 기준 답변을 넣으면 낮게 나오는지 지표별로 봅니다 (질문과 기준 답변만 필요)

7) ragas 패키지로 채점하기
   {cmd} ragas-check                     ragas가 설치된 파이썬을 찾았는지, 어떤 판인지 확인
   {cmd} run 이름 --service new --engine ragas    ragas 지표로 채점 (모델 판정이 필요 없는 지표는 함께 계산)
   {cmd} run 이름 --service new --engine both     내장 지표와 ragas 지표를 나란히 계산 (두 방식 비교용)
   ragas는 이 프로그램에 들어 있지 않습니다. ragas를 설치한 파이썬을 따로 두고 그 경로를 알려 줍니다:
      python -m venv ragas-env && ragas-env/bin/pip install ragas
      환경 변수 QA_EVAL_RAGAS_PYTHON=.../ragas-env/bin/python  또는 config.json 의 "ragas": {{"python": "..."}}
   판정 문구는 한글입니다. ragas가 모델에 보내는 지시문과 예시를 모두 한글 번역본으로 바꿔 보냅니다
      (채점 계산은 ragas 그대로). 번역본은 ragas 0.4.4 기준이며, 설치된 ragas의 문구가 그와 다르면
      그 지표는 채점하지 않고 알려 줍니다 (ragas-check 로 미리 확인).
   config.json 의 "ragas" 에 적을 수 있는 것: python, metrics(--engine ragas 가 기본으로 잴 지표 목록),
      language(korean 기본 | english: ragas의 영어 원문 그대로), mode(english 일 때만: json|md_json|tools|json_schema)
   --engine ragas 가 기본으로 재는 것: ragas_context_recall, ragas_context_precision, ragas_faithfulness,
      ragas_factual_recall(사실 재현율 = Factual Correctness 의 recall 방식)
   --metrics 로 골라 잴 수 있는 것: ragas_answer_relevancy, ragas_answer_accuracy, ragas_answer_correctness(덧붙인 내용도 감점),
      ragas_factual_correctness(사실 정확도 F1), ragas_context_entity_recall,
      ragas_noise_sensitivity(낮을수록 좋음), ragas_response_groundedness, ragas_context_relevance, ragas_semantic_similarity
   ragas_answer_relevancy 와 ragas_semantic_similarity 는 임베딩 모델이 있어야 계산됩니다.
   답을 피한 비율·정답과 어긋난 비율은 내장 지표에서 나오므로 --engine ragas 만으로는 나오지 않습니다 (both 사용).

기본으로 재는 네 가지와 목표 (ragas 패키지가 채점합니다. 이것만 잽니다)
   검색  Context Recall     ragas_context_recall     0.80 이상: 기준 답변의 내용이 가져온 근거에 들어 있는가
         Context Precision  ragas_context_precision  0.80 이상: 가져온 근거 중 쓸모 있는 것이 앞에 있는가
   답변  Faithfulness       ragas_faithfulness       0.90 이상: 답변의 주장이 가져온 근거로 확인되는가
         Factual Correctness (recall)  ragas_factual_recall  0.80 이상: 기준 답변의 사실이 답변에 들어 있는가
                            (답변이 덧붙인 내용은 감점하지 않음)
   ragas가 설치된 파이썬이 필요합니다 (QA_EVAL_RAGAS_PYTHON 또는 config.json 의 ragas.python, 확인은 ragas-check).
   ragas를 쓸 수 없는 곳에서는 --engine builtin: 같은 네 가지를 이 프로그램이 채점합니다
      (context_recall, context_precision, faithfulness, answer_coverage. 수치는 ragas와 조금 다르고 목표 이름도 이쪽 이름).
   다른 지표는 --metrics all 또는 --metrics 이름,이름 으로 따로 잴 때만 나옵니다.
   호출 실패와 응답 시간은 지표가 아니라 실행 정보로 보고서에 함께 나옵니다.

따로 잴 수 있는 항목 (괄호 안은 goals 에 쓰는 이름)
   근거 충실도(faithfulness)  질문 적합도(answer_relevancy)  검색 정밀도(context_precision)
   검색 재현율(context_recall)  정답 일치도(answer_correctness)  핵심 사실 포함률(key_facts)
   정답 포함률(answer_coverage): 기준 답변의 내용이 답변에 들어 있는 비율. 답변이 기준 답변보다 길고 자세한 서비스는
      이 값과 정답과 어긋난 답변 비율을 함께 보세요. 정답 일치도도 기준 답변에 없는 내용을 덧붙였다고 감점하지
      않습니다(빠진 것·어긋난 것만 감점). ragas_ 로 시작하는 정답 일치도는 덧붙인 내용도 감점합니다.
   정답 문서 기준 검색 지표 (모델 판정 없음. 질문지의 정답문서와 서비스가 찾아온 문서 이름을 비교):
      정답 문서 재현율(doc_recall)  정답 문서 정밀도(doc_precision)  첫 정답 문서 순위(doc_mrr)  순위 점수(doc_ndcg)
   정답과 어긋난 답변 비율(contradicts_rate)  답을 피한 비율(declined_rate)
   답 없는 질문을 가려낸 비율(unanswerable_declined_rate)  호출 실패율(error_rate)
   응답 시간(latency_p50, latency_p95, latency_mean, latency_max)
   첫 글자까지 걸린 시간(first_token_p50, first_token_p95, first_token_mean): 흘려보내는 응답만
   답변 길이(answer_chars_mean)  근거 조각 수(contexts_mean)
   서비스가 응답에 실어 주는 값(<이름>_mean, <이름>_p95): 서비스 설정의 measures 에 경로를 적습니다.

서비스 호출 설정 (config.json 의 services.<이름>, 또는 --target 파일)
   http    : url, method, headers, body 안의 "{{question}}"이 질문으로 바뀝니다.
             answer / contexts 에는 응답 JSON에서 값을 꺼낼 경로를 적습니다 (예: "data.sources[*].text").
             contextIds 에는 찾아온 문서의 이름이나 id를 꺼낼 경로를 적습니다 (예: "data.sources[*].doc_id").
             질문지에 정답문서가 있으면 이 값으로 정답 문서 기준 검색 지표를 계산합니다.
             measures 에는 숫자 값을 꺼낼 경로를 적습니다 (예: {{"tokens": "usage.total_tokens"}}).
             "${{환경변수}}"는 환경 변수 값으로 바뀝니다 (토큰은 파일에 적지 마세요).
             글자를 흘려보내는 응답(SSE, 한 줄에 JSON 하나)은 "stream": true 를 적습니다.
             조각 글의 경로는 delta 에 적습니다 (없으면 choices[0].delta.content, delta, token, text 순으로 찾음).
             url 안의 "{{question}}"은 주소용으로 바꿔 넣습니다 (GET 방식).
   openai  : baseUrl, model, apiKeyEnv, system  (근거 없이 모델만 부를 때)
   command : command (예: ["python", "ask.py", "{{question}}"]), 출력은 JSON 또는 글.
             셸을 거치지 않습니다. 파이프가 필요하면 ["sh", "-c", "... \"$1\"", "_", "{{question}}"] 처럼 쓰세요.

임베딩 모델 (환경 변수 또는 .env): EMBEDDING_BASE_URL, EMBEDDING_MODEL, EMBEDDING_API_KEY
   설정하면 질문 적합도는 질문 간 유사도로, 정답 일치도는 사실 일치 75% + 뜻 유사도 25%로
   계산합니다 (RAGAS 방식). 없으면 판정 모델만으로 계산하고 보고서에 그렇게 적습니다.
"""


def guide_text(command: str = "anvil qa-eval") -> str:
    return GUIDE.format(cmd=command)


def usage_hint(argv: list[str], command: str) -> str:
    """The part of the guide for the command that was mistyped."""
    text = guide_text(command)
    part = {"dataset": ("2) 질문지 관리", "   질문지 열"), "run": ("3) 평가", "4) 목표와 이력"),
            "reference-docs": ("2-1) 정답 문서 찾기", "2-2) 서비스마다"),
            "history": ("4) 목표와 이력", "5) 두 서비스 비교"), "goals": ("4) 목표와 이력", "5) 두 서비스 비교")}
    for word in argv:
        if word in part:
            start, end = part[word]
            return "\n올바른 사용법:\n" + text[text.index(start):text.index(end)].rstrip()
    return f"\n사용법 전체: {command} guide"


def _say(text: str = "") -> None:
    print(text, flush=True)


def _note(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _label_of(path: str) -> str:
    source = Path(path)
    folder = source if source.is_dir() else source.parent
    summary = folder / SUMMARY_FILE
    if summary.is_file():
        try:
            return str(json.loads(summary.read_text(encoding="utf-8")).get("label") or folder.name)
        except ValueError:
            pass
    return folder.name


def _print_summary(label: str, summary: dict) -> None:
    _say(f"\nQnA 평가 결과: {label} (질문 {summary['rows']}건)")
    for name, item in summary["metrics"].items():
        _say(f"  {METRIC_LABELS[name]:<10} {number(item['mean'])}  "
             f"(범위 {interval(item['low'], item['high'])}"
             + ("" if item.get("by_embedding") else
                f", 0.5 {'초과' if item.get('lower_is_better') else '미만'} {percent(item['weak_share'])}")
             + f", {item['n']}건)")
    for name, value, _meaning in service_lines(summary):
        if value != "-":
            _say(f"  {name}: {value}")
    if summary["judge_errors"]:
        _say(f"  판정 실패로 빠진 점수: {summary['judge_errors']}개")
        for item in summary.get("judge_error_reasons") or []:
            _say(f"    이유 ({item['count']}개): {item['reason']}")


def _checked_embedder():
    """The embedding model, asked once first: a wrong address or key stops here with its reason, not on every row."""
    embed = embedder_from_env()
    if embed is not None:
        embed(["연결 확인"])
    return embed


def _free_temperature_note(*judges) -> None:
    if any(getattr(judge, "free_temperature", False) for judge in judges):
        _note("판정 모델이 temperature 0 을 받지 않아 모델 기본값으로 판정했습니다. 같은 답변도 점수가 조금씩 달라질 수 있습니다 "
              "(얼마나 달라지는지는 stability 로 확인).")


def _ragas_setup(config: dict, judge_factory, out_dir: Path, *, judge_model: str = "", python: str = "",
                 parallel: int = 4, no_embedding: bool = False) -> dict:
    """Check the Python that has ragas and return {"scorer", "version", "language", "model"}; RagasError when it cannot be used."""
    settings = config.get("ragas") if isinstance(config.get("ragas"), dict) else {}
    python = python or ragas_engine.find_python(config)
    language = str(settings.get("language") or "korean").lower()
    if language not in ragas_engine.LANGUAGES:
        raise ragas_engine.RagasError(f"config.json 의 ragas.language 는 {', '.join(ragas_engine.LANGUAGES)} 중 하나여야 합니다.")
    mode = str(settings.get("mode") or "json").lower()
    if mode not in ragas_engine.MODES:
        raise ragas_engine.RagasError(f"config.json 의 ragas.mode 는 {', '.join(ragas_engine.MODES)} 중 하나여야 합니다.")
    checked = ragas_engine.check(python, language)
    for problem in checked.get("prompt_problems") or []:
        _note(f"한글 판정 문구를 쓸 수 없는 지표가 있습니다 (채점하지 않음): {problem}")
    connection = dict(getattr(judge_factory, "connection", lambda _model: {})(judge_model))
    if not connection.get("model"):
        raise ragas_engine.RagasError("ragas가 쓸 판정 모델을 알 수 없습니다 (OPENAI_MODEL 또는 --judge-model).")
    connection["no_embedding"] = no_embedding
    version = str(checked.get("ragas") or "")
    _note(f"ragas {version} · 판정 모델 {connection['model']} · 판정 문구 "
          + ("한글" if language == "korean" else f"영어 원문 (형식 요청 방식 {mode})"))
    return {"scorer": ragas_engine.make_scorer(python, out_dir, connection, mode=mode, language=language,
                                               parallel=parallel, note=_note),
            "version": version, "language": language, "model": str(connection["model"])}


def _run(args, judge_factory) -> int:
    home = store.home_dir(args.home)
    config = store.load_config(home)
    dataset_name = dataset_version = ""
    if not Path(args.dataset).is_file() and args.dataset in store.list_datasets(home):
        managed = store.read_dataset(home, args.dataset)
        rows = store.evaluation_rows(managed)
        dataset_name, dataset_version = args.dataset, store.dataset_version(managed)
        if not rows:
            _note(f"'{args.dataset}' 질문지에 사용 중인 질문이 없습니다 (검토 전 문항은 dataset approve 로 승인).")
            return 2
        if args.answers:
            rows, used = store.join_answers(rows, load_dataset(args.answers, with_flags=True))
            _note(f"받아 둔 답변 {used}건을 질문 {len(rows)}건에 붙였습니다 (id, 없으면 질문 글로 맞춤).")
    elif args.answers:
        _note("--answers 는 관리하는 질문지 이름과 함께 씁니다 (예: run 퇴직연금 --answers 기존답변.csv).")
        return 2
    else:
        rows = load_dataset(args.dataset)
    if args.limit:
        rows = rows[: args.limit]
    target = load_target(args.target) if args.target else None
    if args.service:
        services = config.get("services") or {}
        if args.service not in services:
            _note(f"'{args.service}' 서비스가 {home / 'config.json'} 에 없습니다. (있는 서비스: {', '.join(services) or '없음'})")
            return 2
        target = check_target(services[args.service])
    ragas_settings = config.get("ragas") if isinstance(config.get("ragas"), dict) else {}
    engine = (args.engine or str(config.get("engine") or "ragas")).strip().lower()
    if engine not in ("builtin", "ragas", "both"):
        _note(f"engine 은 builtin, ragas, both 중 하나여야 합니다 (지금: {engine}).")
        return 2
    ragas_default = [name if name.startswith(RAGAS_PREFIX) else RAGAS_PREFIX + name
                     for name in (ragas_settings.get("metrics") or RAGAS_DEFAULT_METRICS)]
    full_set = {"builtin": list(DEFAULT_METRICS), "ragas": list(ragas_default),
                "both": [*DEFAULT_METRICS, *ragas_default]}[engine]
    if args.metrics == "all":      # every metric, not only the four a plain run scores
        full_set = ([*MODEL_FREE_METRICS, *RAGAS_METRICS] if engine == "ragas"
                    else [*ALL_BUILTIN_METRICS, *(RAGAS_METRICS if engine == "both" else [])])
    metrics = list(full_set) if args.metrics in ("", "core", "all") else [
        name.strip() for name in args.metrics.split(",") if name.strip()
    ]
    unknown = [name for name in metrics if name not in METRIC_LABELS]
    if unknown:
        _note(f"모르는 지표입니다: {', '.join(unknown)} (가능: {', '.join(METRIC_LABELS)})")
        return 2
    missing_answers = sum(1 for row in rows if not row["answer"])
    if missing_answers == len(rows) and target is None:
        _note("답변이 하나도 없습니다. --target 으로 대상 서비스 설정을 주거나 답변 열을 채워 주세요.")
        return 2
    if missing_answers and target is None:
        _note(f"답변이 비어 있는 질문 {missing_answers}건은 실패로 셉니다.")
    label = args.label or args.service or Path(args.answers or args.dataset).stem
    managed_home = (home / "config.json").is_file()
    runs_dir = home / "runs" if managed_home else Path(DEFAULT_OUT)
    if args.out:
        out_dir = Path(args.out)
    else:
        stem = f"{label}-{time.strftime('%Y%m%d-%H%M%S')}"
        out_dir = runs_dir / stem
        extra = 1
        while out_dir.exists():  # two runs in the same second must not share a folder
            extra += 1
            out_dir = runs_dir / f"{stem}-{extra}"
    results_path = out_dir / "results.jsonl"
    if args.fresh:
        for stale in (results_path, out_dir / "answers.jsonl", out_dir / ragas_engine.SCORES_FILE):
            if stale.exists():
                stale.unlink()
    judge = None
    made: list = []
    if not args.collect_only and needs_judge(metrics):

        def judge(prompt: str) -> str:  # connect to the model only when a row actually needs judging
            if not made:
                made.append(judge_factory(args.judge_model))
            return made[0](prompt)

    if args.collect_only:
        metrics = []

    def progress(stage: str, done: int, total: int, result: dict) -> None:
        state = "실패: " + result["error"] if result.get("error") else "완료"
        _note(f"[{stage} {done}/{total}] {result['id']} {state}")

    embed = None
    if not args.collect_only and not args.no_embedding:
        embed = embedder_from_env()
        if embed is not None:
            embed(["연결 확인"])  # fail now, with a clear message, rather than on every question
            _note(f"임베딩 모델: {embed.model}")
        elif {"answer_relevancy", "answer_correctness"} & set(metrics):   # only these two use it
            _note("임베딩 모델이 설정되지 않아 질문 적합도·정답 일치도를 판정 모델만으로 계산합니다 "
                  "(EMBEDDING_BASE_URL, EMBEDDING_MODEL, EMBEDDING_API_KEY).")
    ragas_scorer = None
    ragas_version = ragas_model = ragas_language = ""
    if any(name.startswith(RAGAS_PREFIX) for name in metrics):
        if args.no_embedding or embedding_settings() is None:
            skipped = [name for name in metrics if name in RAGAS_NEEDS_EMBEDDING]
            if skipped:
                metrics = [name for name in metrics if name not in skipped]
                full_set = [name for name in full_set if name not in skipped]
                _note(f"임베딩 모델이 없어 재지 않는 ragas 지표: {', '.join(skipped)}")
        prepared = _ragas_setup(config, judge_factory, out_dir, judge_model=args.judge_model, python=args.ragas_python,
                                parallel=args.parallel, no_embedding=args.no_embedding)
        ragas_scorer, ragas_version = prepared["scorer"], prepared["version"]
        ragas_model, ragas_language = prepared["model"], prepared["language"]
    service_parallel = service_parallel_of(args.service_parallel, target, config)
    _note(f"질문 {len(rows)}건을 평가합니다. 결과 폴더: {out_dir}")
    if target is not None and any(not row.get("answer") for row in rows):
        _note(f"서비스에 한 번에 {service_parallel}건씩 묻습니다 (바꾸려면 --service-parallel N)."
              + (" 응답 시간은 동시에 그만큼 물을 때의 값입니다." if service_parallel > 1 else ""))
    trace, trace_report = (None, None) if args.collect_only else _doc_tracer(home, config, args.docs, args.service or label)
    results = run_evaluation(rows, out_dir, judge=judge if metrics else None, metrics=metrics,
                             target=target, parallel=args.parallel, progress=progress, embed=embed,
                             service_parallel=service_parallel, retry_failed=args.retry_failed,
                             ragas=ragas_scorer, prepare=trace)
    if args.collect_only:
        _say(f"답변 {sum(1 for row in results if row.get('answer'))}건을 모았습니다: {results_path}")
        _say("이 파일을 run 의 질문지로 주면 평가만 따로 할 수 있습니다.")
        return 0
    summary = summarize(results)
    judge_model = args.judge_model or (getattr(made[0], "model", "") if judge is not None and made else "") or ragas_model
    old_summary = out_dir / SUMMARY_FILE
    if not judge_model and old_summary.is_file():  # nothing was judged this time: keep what the run recorded
        try:
            judge_model = str(json.loads(old_summary.read_text(encoding="utf-8")).get("judge_model") or "")
        except ValueError:
            pass
    summary.update({"label": label, "service_name": args.service, "dataset": dataset_name,
                    "dataset_version": dataset_version, "time": store.now(), "judge_model": judge_model,
                    "embedding_model": embed.model if embed is not None else "",
                    "engine": engine, "ragas_version": ragas_version,
                    "ragas_language": ragas_language if ragas_scorer is not None else "",
                    "service_parallel": service_parallel if target is not None else 0})
    measures = store.flat_measures(summary)
    earlier = [entry for entry in store.read_history(home, dataset=dataset_name)
               if (entry.get("service") or entry.get("label")) == (args.service or label)
               and entry.get("run_dir") != str(out_dir)]
    previous = earlier[-1] if earlier else None
    before = previous.get("measures") if previous else None
    goals = store.check_goals(config.get("goals") or {}, measures, before)
    summary["goals"] = goals
    (out_dir / SUMMARY_FILE).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(markdown_report(label, summary, results, goals, before), encoding="utf-8")
    (out_dir / "report.html").write_text(html_report(label, summary, results, goals, before), encoding="utf-8")
    _print_summary(label, summary)
    if trace_report is not None:
        trace_report()
    for text in unmeasured_notes(results, metrics):
        _note(text)
    if goals:
        missed = [item for item in goals if item["ok"] is False]
        _say(f"\n목표 {len(goals)}개 중 미달 {len(missed)}개" + (f" (직전 평가 {previous['time']} 와 비교)" if previous else ""))
        for row in goal_rows(goals, before):
            _say(f"  [{row[4]}] {row[0]}: {row[2]} (목표 {row[1]}, 직전 대비 {row[3]})")
        for item in goals:
            if not item["known"]:
                _note(f"목표의 '{item['name']}' 은 이 평가에서 나오지 않는 항목입니다. 이름을 확인하세요.")
    for text in changed_conditions(previous, {"dataset_version": dataset_version, "judge_model": judge_model,
                                              "embedding_model": summary["embedding_model"],
                                              "ragas_version": ragas_version,
                                              "service_parallel": summary["service_parallel"]}):
        _say(f"  직전 평가 이후 {text} 바뀌었습니다. 수치를 그대로 비교하기는 어렵습니다.")
    _free_temperature_note(*made)
    failed = sum(1 for row in results if row.get("error"))
    unjudged = sum(1 for row in results if row.get("judge_errors"))
    if failed or unjudged:
        _say(f"  호출 실패 {failed}건, 판정이 빠진 질문 {unjudged}건이 있습니다. "
             f"같은 --out {out_dir} 에 --retry-failed 를 붙여 실행하면 그 질문만 다시 합니다.")
    partial = bool(args.limit) or set(metrics) != set(full_set)
    if managed_home and not args.no_history and not partial:
        store.append_history(home, {
            "time": summary["time"], "label": label, "service": args.service, "dataset": dataset_name,
            "dataset_version": dataset_version, "rows": summary["rows"], "judge_model": judge_model,
            "embedding_model": summary["embedding_model"], "engine": engine, "ragas_version": ragas_version,
            "service_parallel": summary["service_parallel"], "measures": measures, "goals": goals,
            "run_dir": str(out_dir),
        })
    elif managed_home and partial and not args.no_history:
        _say("  일부만 평가한 실행이라 이력에는 남기지 않았습니다.")
    _say(f"\n보고서: {out_dir / 'report.html'}\n요약(글): {out_dir / 'report.md'}")
    return 1 if args.gate and any(item["ok"] is False for item in goals) else 0


def changed_conditions(previous: dict | None, current: dict) -> list[str]:
    """What differs from the last evaluation besides the service itself."""
    if not previous:
        return []
    changed = []
    if (previous.get("dataset_version") or "") != (current.get("dataset_version") or ""):
        changed.append("질문지가")
    before, now = previous.get("judge_model") or "", current.get("judge_model") or ""
    if before and now and before != now:  # older records did not note the judge
        changed.append("판정 모델이")
    if (previous.get("embedding_model") or "") != (current.get("embedding_model") or ""):
        changed.append("임베딩 모델이")
    before, now = previous.get("ragas_version") or "", current.get("ragas_version") or ""
    if before and now and before != now:
        changed.append("ragas 판이")
    # asked several at a time a service answers more slowly: older records (asked one at a time) did not note it
    before, now = int(previous.get("service_parallel") or 1), int(current.get("service_parallel") or 0)
    if now and before != now:
        changed.append(f"서비스에 한 번에 묻는 질문 수가({before}건 → {now}건, 응답 시간에 영향)")
    return changed


FIELD_NAMES = {"contexts": "근거 글(서비스 설정의 contexts)", "context_ids": "찾아온 문서 이름(서비스 설정의 contextIds)",
               "reference_docs": "질문지의 정답문서(reference_docs)", "must_include": "질문지의 핵심사실(must_include)",
               "ground_truth": "질문지의 정답(ground_truth)", "answer": "답변"}


def unmeasured_notes(results: list[dict], metrics: list[str]) -> list[str]:
    """Why a metric that was asked for has no score at all: what it needs that no row has. Said by the program, so
    nobody has to guess (a judging model at fault is a different thing: that is counted under judge errors)."""
    from anvil_code.qa_eval.metrics import METRIC_NEEDS

    answered = [row for row in results if row.get("answer") and row.get("answerable", True)]
    by_field: dict[str, list[str]] = {}
    for name in metrics:
        if not answered or any((row.get("scores") or {}).get(name) is not None for row in results):
            continue
        lacking = [field for field in METRIC_NEEDS.get(name, ()) if not any(row.get(field) for row in answered)]
        for field in lacking[:1]:
            by_field.setdefault(field, []).append(METRIC_LABELS.get(name, name))
    return [f"재지 못한 지표: {', '.join(names)} — {FIELD_NAMES.get(field, field)}이(가) 한 건도 없습니다. 판정 모델의 문제가 아닙니다."
            for field, names in by_field.items()]


SETUP_PATH, ASK_PATH = "/api/eval/setup", "/api/eval/ask"


def reached(service_url: str, base: str, ask_path: str = ASK_PATH) -> str:
    """The address a question is sent to, seen from where the settings were reached (``base``). A service behind a
    gateway does not know the name and the path in front that the gateway gives it, and tells its own; what
    reached the settings reaches the question route beside them, so that is what is kept."""
    import urllib.parse

    path = urllib.parse.urlsplit(service_url).path
    return base + ask_path if path.endswith(ask_path) else service_url


def probe(service: dict, ask=None) -> dict:
    """Ask the question route with nothing to answer (an empty body): it costs the service no model call. Returns
    ``{ok, said}``: ok when the service itself replied that a question is missing (HTTP 400 in its own JSON)."""
    from anvil_code.qa_eval import target

    def default_ask() -> None:
        with target._open(str(service["url"]), str(service.get("method") or "POST"), dict(target.fill(service.get("headers") or {}, "")), {}, 30, service) as reply:
            raw = reply.read().decode("utf-8", errors="replace")
        raise target.TargetError(target.told(200, raw[:2000]) if target.page(raw) else "빈 질문에 오류 없이 답했습니다. 평가용 주소가 맞는지 확인하세요.")
    try:
        (ask or default_ask)()
    except target.TargetError as error:
        said = str(error)
        return {"ok": "HTTP 400" in said and "서비스가 오류를 돌려줬습니다" in said, "said": said}
    return {"ok": False, "said": "빈 질문에 오류 없이 답했습니다."}


def connect(address: str, home: Path, fetch=None, headers: dict | None = None, insecure: bool = False, ca_file: str = "",
            proxy: bool | None = None, check=None) -> dict:
    """Take a service's own evaluation settings (``GET <address>/api/eval/setup``: how to ask it, where its answer,
    grounds and document names are, its goals) into ``config.json``. Services and goals of the same name are replaced;
    the rest stays. The question address is the one the settings were reached by; ``headers`` (a sign-in a gateway
    asks for), the certificate settings and the proxy setting are kept on every service. The question route is
    then tried once with an empty body. Returns ``{services, config, url, moved, probe}``."""
    from anvil_code.qa_eval import target

    url = address.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    for tail in (SETUP_PATH, ASK_PATH):          # either address of the two may be pasted
        if url.endswith(tail):
            url = url[:-len(tail)]
    base, url = url, url + SETUP_PATH
    extra = {key: value for key, value in (("headers", dict(headers or {})), ("insecure", bool(insecure)), ("caFile", ca_file)) if value}
    if proxy is not None:
        extra["proxy"] = bool(proxy)

    def default_fetch(asked: str) -> str:
        with target._open(asked, "GET", dict(target.fill(headers or {}, "")), None, 30, extra) as reply:
            return reply.read().decode("utf-8", errors="replace")
    try:
        raw = (fetch or default_fetch)(url)
        if target.page(raw):
            raise DatasetError(target.told(200, raw[:2000]))
        given = json.loads(raw)
    except DatasetError:
        raise
    except Exception as error:  # noqa: BLE001 - said to the person as it is
        raise DatasetError(f"{url} 에서 평가 설정을 받지 못했습니다: {error}") from error
    services = given.get("services") if isinstance(given, dict) else None
    if not isinstance(services, dict) or not services:
        raise DatasetError(f"{url} 의 응답에 services 가 없습니다. 이 서비스에 구조화가 끝난 주제가 있는지 확인하세요.")
    told_url = next((str(value.get("url", "")) for value in services.values() if isinstance(value, dict)), "")
    services = {name: ({**value, **extra, "headers": {**(value.get("headers") or {}), **extra.get("headers", {})},
                        "url": reached(str(value.get("url", "")), base, str(given.get("ask_path") or ASK_PATH))}
                       if isinstance(value, dict) and value.get("type", "http") == "http" else value)
                for name, value in services.items()}
    for value in services.values():
        if isinstance(value, dict) and not value.get("headers"):
            value.pop("headers", None)
    first = next((value for value in services.values() if isinstance(value, dict) and value.get("type", "http") == "http"), None)
    tried = (check or probe)(first) if first else {"ok": True, "said": ""}
    store.init_home(home)
    config = store.load_config(home)
    kept = {name: value for name, value in (config.get("services") or {}).items()
            if not (isinstance(value, dict) and str(value.get("url", "")).startswith("http://localhost:8000/api/ask"))}  # the example
    config["services"] = {**kept, **services}
    config["goals"] = {**(config.get("goals") or {}), **(given.get("goals") or {})}   # the service knows what it can meet (its response time)
    for key in ("engine", "ragas"):
        config.setdefault(key, given.get(key))
    path = home / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"services": list(services), "config": path, "url": first["url"] if first else "",
            "moved": told_url if first and told_url and told_url != first["url"] else "", "probe": tried}


MANUAL_FILE = "MANUAL.md"


def manual_text(command: str) -> str:
    """The manual the assistant follows when it evaluates (``manual_ko.md`` beside this file), with the command
    as it is typed here."""
    return (Path(__file__).with_name("manual_ko.md")).read_text(encoding="utf-8").replace("{cmd}", command)


def write_manual(home: Path, command: str) -> Path | None:
    """The manual in the evaluation folder, for a person to read too. Written when missing or out of date."""
    path, text = home / MANUAL_FILE, manual_text(command)
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return None
    home.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


SERVICE_PARALLEL = 16


def service_parallel_of(asked: int, target: dict | None, config: dict) -> int:
    """How many questions the service is asked at a time: the command line, the service's own setting
    (``parallel``), the folder's (``serviceParallel``), else ``SERVICE_PARALLEL``."""
    for value in (asked, (target or {}).get("parallel"), (config or {}).get("serviceParallel")):
        try:
            if int(value or 0) > 0:
                return min(int(value), 32)
        except (TypeError, ValueError):
            continue
    return SERVICE_PARALLEL


def _short(value: object, width: int = 70) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return (text[:width] + "…") if len(text) > width else (text or "(없음)")


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _dataset(args) -> int:
    home = store.home_dir(args.home)
    action = args.action
    if action in (None, "list"):
        names = store.list_datasets(home)
        if not names:
            _say(f"{home / 'datasets'} 에 질문지가 없습니다. dataset import 파일 --name 이름 으로 만드세요.")
            return 0
        for name in names:
            rows = store.read_dataset(home, name)
            report = store.check_dataset(rows)
            counts = report["counts"]
            changes = store.read_changes(home, name)
            _say(f"{name}: 사용 중 {counts['active']}건, 검토 전 {counts['draft']}건, 제외 {counts['retired']}건 "
                 f"· 판 {report['version']} · 마지막 변경 {changes[-1]['time'] if changes else '-'}")
        return 0
    if action == "import":
        outcome = store.import_rows(home, args.name, args.file, "draft" if args.draft else "active", args.note)
        _say(f"'{args.name}' 질문지: 추가 {len(outcome['added'])}건, 수정 {len(outcome['updated'])}건, "
             f"그대로 {outcome['unchanged']}건 · 전체 {outcome['total']}건 · 판 {outcome['version']}")
        if outcome["held"]:
            _say(f"  어시스턴트가 넣거나 고친 {len(outcome['held'])}건은 '검토 전'으로 두었습니다. "
                 f"사람이 확인한 뒤 dataset approve 로 승인해야 평가에 쓰입니다: {', '.join(outcome['held'][:20])}")
        if outcome["dropped_answers"]:
            _say(f"  답변·근거가 들어 있던 {outcome['dropped_answers']}건은 질문과 기준 답변만 가져왔습니다 "
                 "(답변은 서비스의 출력이라 질문지에 두지 않습니다).")
        return _dataset_check(home, args.name, quiet_when_clean=True)
    args.name = args.name_option or args.name
    if action == "export" and args.name and not args.file and args.name_option == "":
        _note("사용법: dataset export 이름 파일.csv")
        return 2
    if action == "export" and not args.file:
        args.file = f"{args.name}.csv"
    if not args.name:
        names = store.list_datasets(home)
        if len(names) != 1:
            _note(f"질문지 이름을 주세요. (있는 질문지: {', '.join(names) or '없음'})")
            return 2
        args.name = names[0]
    if action == "add" and args.name not in store.list_datasets(home):
        rows = []  # the first question creates the set
    else:
        rows = store.read_dataset(home, args.name)
    if action == "check":
        return _dataset_check(home, args.name)
    if action == "show":
        chosen = [row for row in rows
                  if (not args.id or row["id"] in _split(args.id))
                  and (not args.status or row["status"] == args.status)
                  and (not args.category or row["category"] == args.category)
                  and (not args.find or args.find in row["question"] or args.find in row["ground_truth"])]
        if args.id or args.full:
            for row in chosen:
                _say(json.dumps(row, ensure_ascii=False, indent=2))
        else:
            for row in chosen:
                kind = "" if row["answerable"] else " (답 없음)"
                _say(f"{row['id']:<6} {store.STATUS_LABELS[row['status']]:<5} {row['category'] or '-':<8} "
                     f"{row['question'][:60]}{kind}")
        _say(f"({len(chosen)}건)")
        return 0
    if action == "add":
        row = store._clean_row({
            "id": args.id or store.next_id(rows), "question": args.question, "ground_truth": args.ground_truth,
            "category": args.category, "must_include": args.must_include, "reference_docs": args.reference_docs,
            "answerable": not args.unanswerable,
            "status": "draft" if args.draft or store.started_by_agent() else "active",
            "source": args.source, "note": args.note,
        })
        if not row["question"]:
            _note("--question 이 필요합니다.")
            return 2
        if any(item["id"] == row["id"] for item in rows):
            _note(f"id '{row['id']}' 가 이미 있습니다. 고치려면 dataset update 를 쓰세요.")
            return 2
        same = [item["id"] for item in rows if store._squash(item["question"]) == store._squash(row["question"])]
        if same:
            _note(f"같은 질문이 이미 있습니다: [{same[0]}]. 고치려면 dataset update --id {same[0]} 를 쓰세요.")
            return 2
        rows.append(row)
        version = store.write_dataset(home, args.name, rows, "add", [row["id"]], args.note, [
            {"id": row["id"], "field": field, "before": "", "after": row[field]}
            for field in ("question", "ground_truth")])
        _say(f"[{row['id']}] 추가했습니다 ({store.STATUS_LABELS[row['status']]}) · 판 {version}")
        if row["status"] == "draft" and not args.draft:
            _say("  어시스턴트가 넣은 문항이라 '검토 전'으로 두었습니다. 사람이 승인해야 평가에 쓰입니다.")
        return 0
    if action == "export" and args.blank_answers:
        count = store.export_answer_sheet(rows, args.file)
        _say(f"사용 중인 질문 {count}건을 {args.file} 에 적었습니다. answer 열(필요하면 contexts, latency_s)을 채운 뒤 "
             f"run {args.name} --answers {args.file} --label 서비스이름 으로 평가하세요.")
        return 0
    if action == "export":
        store.export_rows(rows, args.file)
        _say(f"{len(rows)}건을 {args.file} 에 적었습니다. 엑셀에서 고친 뒤 dataset import 로 다시 넣으면 id 기준으로 반영됩니다.")
        return 0
    if action == "log":
        for entry in store.read_changes(home, args.name)[-args.last:]:
            ids = ", ".join(entry["ids"][:8]) + (" …" if len(entry["ids"]) > 8 else "")
            who = "어시스턴트" if entry.get("by") == "assistant" else "사람"
            if args.id and not set(_split(args.id)) & set(entry["ids"]):
                continue
            _say(f"{entry['time']}  {entry['action']:<8} 판 {entry['version']}  사용 중 {entry['active']}건  "
                 f"{who}  {ids}  {entry.get('note', '')}")
            for item in entry.get("details") or []:
                if args.id and item["id"] not in _split(args.id):
                    continue
                if args.full or args.id:
                    _say(f"    [{item['id']}] {item['field']}: {_short(item['before'])} → {_short(item['after'])}")
        return 0
    listed = _split(args.id) + [part for value in getattr(args, "ids", []) for part in _split(value)]
    wanted = [row["id"] for row in rows] if getattr(args, "all", False) else listed
    chosen = [row for row in rows if row["id"] in wanted]
    missing = [identifier for identifier in wanted if identifier not in {row["id"] for row in rows}]
    if missing or not chosen:
        _note(f"없는 id입니다: {', '.join(missing) or '(id를 주지 않았습니다)'}")
        return 2
    if action == "update":
        if len(chosen) != 1:
            _note("update 는 한 번에 한 문항만 고칩니다.")
            return 2
        row = chosen[0]
        after = dict(row)
        for field, value in (("question", args.question), ("ground_truth", args.ground_truth),
                             ("category", args.category), ("source", args.source), ("note", args.note)):
            if value is not None:
                after[field] = value.strip()
        if args.must_include is not None:
            after["must_include"] = store.parse_must_include(args.must_include)
        if args.reference_docs is not None:
            after["reference_docs"] = store.parse_names(args.reference_docs)
        if args.answerable is not None:
            after["answerable"] = args.answerable.strip().lower() in ("y", "yes", "true", "1", "예")
        details = store._changes(row, after, [field for field in store.ROW_FIELDS if field not in ("id", "status", "updated")])
        if not details:
            _note("바뀐 내용이 없습니다 (--question, --ground-truth, --category, --must-include, --reference-docs, --answerable, --source, --note).")
            return 2
        row.update(after)
        row["updated"] = store.today()
        held = any(item["field"] in store.SCORING_FIELDS for item in details) and store.hold_for_review(row, details)
        fields = ", ".join(item["field"] for item in details if item["field"] != "status")
        version = store.write_dataset(home, args.name, rows, "update", [row["id"]], args.note or fields, details)
        _say(f"[{row['id']}] 고쳤습니다 ({fields}) · 판 {version}")
        if held:
            _say("  어시스턴트가 질문·정답을 고친 문항이라 '검토 전'으로 돌렸습니다. 사람이 승인해야 다시 평가에 쓰입니다.")
        return 0
    if action in ("approve", "retire", "restore"):
        status = {"approve": "active", "retire": "retired", "restore": "active"}[action]
        source_status = {"approve": "draft", "retire": None, "restore": "retired"}[action]
        touched = []
        details = []
        for row in chosen:
            if row["status"] != status and (source_status is None or row["status"] == source_status):
                details.append({"id": row["id"], "field": "status", "before": row["status"], "after": status})
                row["status"] = status
                row["updated"] = store.today()
                touched.append(row["id"])
        if not touched:
            _say("바뀐 문항이 없습니다.")
            return 0
        version = store.write_dataset(home, args.name, rows, action, touched, args.note, details)
        word = {"approve": "승인", "retire": "제외", "restore": "되살림"}[action]
        _say(f"{len(touched)}건 {word}: {', '.join(touched[:20])} · 판 {version}")
        return 0
    return 2


def _dataset_check(home: Path, name: str, quiet_when_clean: bool = False) -> int:
    report = store.check_dataset(store.read_dataset(home, name))
    counts = report["counts"]
    if not quiet_when_clean or report["errors"] or report["warnings"]:
        _say(f"'{name}' 점검: 사용 중 {counts['active']}건 (답 없는 질문 {report['unanswerable']}건), "
             f"검토 전 {counts['draft']}건, 제외 {counts['retired']}건 · 판 {report['version']}")
        if report["categories"]:
            _say("  분류: " + ", ".join(f"{name} {count}" for name, count in report["categories"].items()))
        for text in report["errors"]:
            _say(f"  [오류] {text}")
        for text in report["warnings"]:
            _say(f"  [주의] {text}")
        if not report["errors"] and not report["warnings"]:
            _say("  문제 없습니다.")
    return 1 if report["errors"] else 0


def _ragas_check(args) -> int:
    config = store.load_config(store.home_dir(args.home))
    python = ragas_engine.find_python(config)
    settings = config.get("ragas") if isinstance(config.get("ragas"), dict) else {}
    language = str(settings.get("language") or "korean").lower()
    found = ragas_engine.check(python, language)
    _say(f"ragas {found.get('ragas')} 을 쓸 수 있습니다.")
    _say(f"  파이썬: {found.get('python') or python}")
    if language == "korean":
        problems = found.get("prompt_problems") or []
        _say("  판정 문구: 한글" + (" (모든 지표의 번역본이 이 ragas 판과 맞습니다)" if not problems else ""))
        for problem in problems:
            _say(f"    [주의] {problem}")
        if problems:
            _say("    위 지표는 채점하지 않습니다. 설치된 ragas의 판정 문구가 번역본을 만든 판과 달라서입니다.")
    else:
        _say("  판정 문구: 영어 원문 (config.json 의 ragas.language 가 english)")
    if embedding_settings():
        try:
            _say(f"  임베딩 모델: {_checked_embedder().model} (연결 확인됨)")
        except EmbeddingError as error:
            _say(f"  임베딩 모델: 설정은 있으나 연결되지 않습니다. {error}")
    else:
        _say("  임베딩 모델: 없음 (ragas_answer_relevancy, ragas_semantic_similarity 는 재지 않음)")
    _say("  잴 수 있는 지표:")
    for name, item in RAGAS_METRICS.items():
        _say(f"    {name:<30} {item[0]}" + ("  (기본)" if name in RAGAS_DEFAULT_METRICS else ""))
    return 0


def _goals(args) -> int:
    home = store.home_dir(args.home)
    config = store.load_config(home)
    goals = config.get("goals") or {}
    if not goals:
        _say(f"{home / 'config.json'} 에 goals 가 없습니다. init 으로 예시를 만들 수 있습니다.")
        return 0
    _say(f"목표 ({home / 'config.json'} 의 goals)")
    for name, rule in goals.items():
        words = {"min": "{} 이상", "max": "{} 이하", "max_drop": "직전보다 {} 넘게 떨어지지 않기",
                 "max_rise": "직전보다 {} 넘게 오르지 않기"}
        parts = [words[kind].format(value) for kind, value in rule.items() if kind in words]
        _say(f"  {store.measure_label(name)} ({name}): {', '.join(parts)}")
    _say("\n목표로 쓸 수 있는 항목 이름")
    from anvil_code.qa_eval.metrics import METRIC_LABELS as labels

    for name in [*labels, *store.MEASURE_LABELS]:
        _say(f"  {name:<28} {store.measure_label(name)}")
    _say("  <이름>_mean, <이름>_p95       서비스 설정의 measures 로 꺼낸 값 (예: tokens_mean)")
    _say("  <항목>@<분류>                 분류별 지표 (예: answer_correctness@퇴직연금)")
    _say("\n목표 종류: min(이상), max(이하), max_drop(직전보다 이만큼 넘게 떨어지면 미달), "
         "max_rise(직전보다 이만큼 넘게 오르면 미달)")
    return 0


def _history(args) -> int:
    home = store.home_dir(args.home)
    entries = store.read_history(home, args.service, args.dataset)[-args.last:]
    if not entries:
        _say("평가 이력이 없습니다. 이력은 init 으로 만든 폴더에서 질문 전체를 평가했을 때 남습니다.")
        return 0
    goals = store.load_config(home).get("goals") or {}
    names = list(goals) or ["answer_correctness", "faithfulness", "error_rate", "latency_p95"]
    names = [name for name in names if any(entry.get("measures", {}).get(name) is not None for entry in entries)]
    _say(markdown_history(entries, names, store.measure_label))
    versions = {entry.get("dataset_version") for entry in entries}
    if len(versions) > 1:
        _say("\n기간 중 질문지가 바뀌었습니다. 판이 다른 평가끼리는 수치를 그대로 비교하기 어렵습니다.")
    for key, text in (("judge_model", "판정 모델"), ("embedding_model", "임베딩 모델")):
        seen = [entry.get(key) for entry in entries if entry.get(key)]
        if len(set(seen)) > 1:
            _say(f"기간 중 {text}이 바뀌었습니다 ({' → '.join(dict.fromkeys(seen))}). 그 전후의 수치는 그대로 비교하기 어렵습니다.")
    title = "QnA 평가 이력" + (f": {args.service}" if args.service else "")
    path = home / "history.html"
    path.write_text(html_history(title, entries, names, goals, store.measure_label), encoding="utf-8")
    _say(f"\n추이 그림: {path}")
    return 0


def _compare(args, judge_factory) -> int:
    first, second = read_results(args.first), read_results(args.second)
    first_label, second_label = _label_of(args.first), _label_of(args.second)
    comparison = compare_runs(first, second, margin=args.margin)
    if not comparison["shared"]:
        _note("두 결과에 같은 질문이 없습니다. 같은 질문지로 평가한 결과끼리 비교해 주세요.")
        return 2
    warnings = []
    if comparison["mismatched"]:
        warnings.append(f"id는 같지만 질문 글이 다른 {len(comparison['mismatched'])}건은 비교에서 뺐습니다.")
    one, two = _summary_of(args.first), _summary_of(args.second)
    for key, text in (("dataset_version", "질문지 판"), ("judge_model", "판정 모델"), ("embedding_model", "임베딩 모델")):
        if one.get(key) and two.get(key) and one[key] != two[key]:
            warnings.append(f"두 평가의 {text}이 다릅니다 ({one[key]} / {two[key]}). 차이가 서비스 때문이 아닐 수 있습니다.")
    preference = None
    if args.pairwise:
        judge = judge_factory(args.judge_model)
        preference = pairwise_preference(
            first, second, judge, parallel=args.parallel,
            progress=lambda done, total: _note(f"[맞대결 {done}/{total}]"),
        )
    out_dir = Path(args.out) if args.out else Path(DEFAULT_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"compare-{first_label}-vs-{second_label}".replace("/", "_")
    text = markdown_comparison(first_label, second_label, comparison, preference)
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    (out_dir / f"{stem}.html").write_text(
        html_comparison(first_label, second_label, comparison, preference), encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(
        json.dumps({"comparison": comparison, "pairwise": preference}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    _say(text)
    for warning in warnings:
        _say(f"[주의] {warning}")
    _say(f"보고서: {out_dir / (stem + '.html')}")
    return 0


def _summary_of(path: str) -> dict:
    source = Path(path)
    summary = (source if source.is_dir() else source.parent) / SUMMARY_FILE
    try:
        return json.loads(summary.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _retrieval(args) -> int:
    """The retrieval part of a finished evaluation, by itself. Nothing is asked of the service or of a model: a
    result that was not scored on documents is scored here from what it already holds."""
    from anvil_code.qa_eval.metrics import METRIC_FUNCTIONS
    from anvil_code.qa_eval.report import DOC_METRICS, retrieval_markdown

    results = read_results(args.results)
    home = store.home_dir(args.home)
    label = args.service or _label_of(args.results)
    trace, trace_report = _doc_tracer(home, store.load_config(home), args.docs, label) if args.docs else (None, None)
    if trace is not None:  # traced again from what the service said: the scores on documents are counted anew
        trace(results)
    for row in results:
        scores = row.setdefault("scores", {})
        for name in DOC_METRICS:
            if trace is not None:
                scores.pop(name, None)
            if row.get("reference_docs") and row.get("context_ids") and scores.get(name) is None:
                scores[name] = METRIC_FUNCTIONS[name](None, row)["score"]
    _say("\n".join(retrieval_markdown(results)))
    if trace_report is not None:
        trace_report()
    return 0


def _doc_tracer(home: Path, config: dict, folder: str, service: str):
    """What traces a service's passages back to the source documents, or None when no folder is set.
    Returns (prepare, report): ``prepare(rows)`` rewrites the rows, ``report()`` says what was done."""
    from anvil_code.qa_eval import source_docs

    folder = folder or str(config.get("docs") or "")
    if not folder:
        return None, None
    try:
        overlap = min(max(float(config.get("docOverlap") or source_docs.DEFAULT_OVERLAP), 0.1), 1.0)
    except (TypeError, ValueError):
        overlap = source_docs.DEFAULT_OVERLAP
    loaded = source_docs.load_folder(folder)
    path = source_docs.names_path(home, service)
    resolver = source_docs.Resolver(loaded, source_docs.read_names(path), overlap)
    totals: dict = {}

    def prepare(rows: list[dict]) -> None:
        for key, value in resolver.resolve_rows(rows).items():
            totals[key] = totals.get(key, 0) + value

    def report() -> None:
        if not totals.get("items"):
            return
        _say(f"\n찾아온 근거 {totals['items']}개를 원천문서 {len(loaded['documents'])}개와 맞췄습니다 "
             f"(글자 겹침 기준 {overlap:.0%}): 이름으로 {totals['name']}, 글자 겹침으로 {totals['content']}, "
             f"이름 대응표로 {totals['learned']}")
        left = totals["several"] + totals["unknown"]
        if left:
            _say(f"  어느 원천문서인지 알 수 없어 검색 점수에서 뺀 근거 {left}개 (질문 {totals['rows_with_left_out']}건): "
                 f"원천문서에서 찾지 못함 {totals['unknown']}, 같은 글이 여러 문서에 있음 {totals['several']}")
        if totals.get("unpaired_rows"):
            _say(f"  근거 글과 문서 이름의 개수가 달라 근거 글만으로 맞춘 질문 {totals['unpaired_rows']}건")
        if resolver.names["learned"] or resolver.names["fixed"]:
            if (home / "config.json").is_file():
                source_docs.write_names(path, resolver.names)
                _say(f"  서비스가 부르는 이름과 원천문서의 대응 {len(resolver.names['learned'])}건: {path}")

    return prepare, report


def _reference_docs(args, judge_factory) -> int:
    """Find, in a folder of source documents, the documents that answer each question, and write them into the
    question set as its expected documents."""
    from anvil_code.qa_eval import source_docs

    home = store.home_dir(args.home)
    folder = args.docs or str(store.load_config(home).get("docs") or "")
    if not folder:
        _note('원천문서 폴더를 주세요: --docs 폴더 (또는 config.json 의 "docs").')
        return 2
    rows = store.read_dataset(home, args.dataset)
    loaded = source_docs.load_folder(folder)
    documents = loaded["documents"]
    _say(f"원천문서 {len(documents)}개를 읽었습니다 ({loaded['root']}).")
    if loaded["skipped"]:
        _say(f"  읽지 못해 뺀 파일 {len(loaded['skipped'])}개:")
        for name, reason in loaded["skipped"][:10]:
            _say(f"    {name}: {reason}")
        if len(loaded["skipped"]) > 10:
            _say(f"    … 그 밖에 {len(loaded['skipped']) - 10}개")
    if loaded["same_name"]:
        _say("  [주의] 파일 이름이 같아 서로 구별할 수 없는 문서: " + ", ".join(loaded["same_name"][:10]))
    for identifier, names in list(source_docs.unknown_names(rows, loaded).items())[:10]:
        _say(f"  [주의] [{identifier}] 질문지에 적힌 정답 문서가 폴더에 없습니다: {', '.join(names)}")

    live = [row for row in rows if row["status"] != "retired" and (not args.id or row["id"] in _split(args.id))]
    todo = [row for row in live if row["answerable"] and (args.redo or not row["reference_docs"])]
    if args.limit > 0:
        todo = todo[:args.limit]
    skipped_filled = sum(1 for row in live if row["answerable"] and row["reference_docs"]) if not args.redo else 0
    if not todo:
        _say(f"찾을 문항이 없습니다 (이미 정답 문서가 적힌 문항 {skipped_filled}건. 다시 찾으려면 --redo).")
        return 0
    limit = source_docs.DEFAULT_CANDIDATES if args.candidates < 0 else args.candidates
    if limit >= len(documents):
        limit = 0
    embed = None if args.no_embedding else _checked_embedder()
    judge = judge_factory(args.judge_model)
    _say(f"{len(todo)}문항의 정답 문서를 찾습니다 · 판정 모델 {getattr(judge, 'model', '') or '(기본)'} · "
         f"문항마다 {'모든 문서' if limit <= 0 else f'후보 {limit}개'}를 읽습니다"
         + (f" · 임베딩 모델 {embed.model}" if embed is not None else " · 글자 겹침으로 후보를 고릅니다 (임베딩 모델 없음)"))
    known = {} if args.fresh else source_docs.read_records(home, args.dataset)

    def progress(done: int, total: int, record: dict) -> None:
        _note(f"  {done}/{total} [{record['id']}] " + (", ".join(record["docs"]) or "찾지 못함"))

    records = source_docs.find_reference_docs(todo, loaded, judge, embed=embed, limit=limit, parallel=args.parallel,
                                              known=known, progress=progress)
    judged = [item for record in records for item in record["judged"]]
    failed = [item for item in judged if item.get("problem") == source_docs.CALL_FAILED]
    if failed and len(failed) == len(judged):
        _note(f"판정 모델을 한 번도 부르지 못해 멈췄습니다 (모델 {getattr(judge, 'model', '') or '(기본)'}). "
              f"모델 이름과 주소를 확인하세요. 이유: {failed[0]['reason']}")
        return 2
    kept = source_docs.read_records(home, args.dataset)
    kept.update({record["id"]: record for record in records})
    source_docs.write_records(home, args.dataset, kept)
    sheet = source_docs.write_review_sheet(home, args.dataset, list(kept.values()))

    by_id = {row["id"]: row for row in rows}
    details, changed, held = [], [], []
    for record in records:
        row = by_id[record["id"]]
        if record["docs"] and record["docs"] != row["reference_docs"]:
            change = [{"id": row["id"], "field": "reference_docs", "before": row["reference_docs"], "after": record["docs"]}]
            if not args.dry_run:
                row["reference_docs"] = record["docs"]
                row["updated"] = store.today()
                if store.hold_for_review(row, change):
                    held.append(row["id"])
            details += change
            changed.append(row["id"])
    none = [record["id"] for record in records if not record["docs"]]
    doubtful = [record["id"] for record in records
                if any(item.get("problem") and item["problem"] != source_docs.PART_LEFT_OUT for item in record["judged"])]
    _free_temperature_note(judge)
    _say(f"\n정답 문서를 찾은 문항 {len(records) - len(none)}건 / {len(records)}건")
    for record in records:
        if record["docs"]:
            _say(f"  [{record['id']}] {str(record.get('question', ''))[:50]} → {', '.join(record['docs'])}")
    if none:
        _say(f"정답 문서를 찾지 못한 문항 {len(none)}건: {', '.join(none[:20])}"
             + (" (모든 문서를 읽었지만 답이 적힌 문서가 없었습니다)" if limit <= 0
                else " (답이 폴더에 없거나 후보에 들지 못했습니다. --candidates 0 으로 모든 문서를 읽힐 수 있습니다)"))
    if doubtful:
        _say(f"확인이 필요한 문항 {len(doubtful)}건 (판정을 받지 못했거나, 근거로 든 문장이 문서에 없어 넣지 않은 문서가 있음): "
             + ", ".join(doubtful[:20]))
    if skipped_filled:
        _say(f"이미 정답 문서가 적혀 있어 건너뛴 문항 {skipped_filled}건 (다시 찾으려면 --redo)")
    if args.dry_run:
        _say(f"질문지는 고치지 않았습니다 (--dry-run). 넣었다면 바뀌었을 문항 {len(changed)}건.")
    elif changed:
        version = store.write_dataset(home, args.dataset, rows, "reference-docs", changed,
                                      f"원천문서 {len(documents)}개에서 정답 문서를 찾음", details)
        _say(f"질문지에 적었습니다: {len(changed)}건 · 판 {version}")
        if held:
            _say(f"  어시스턴트가 정답 문서를 넣은 {len(held)}건은 '검토 전'으로 두었습니다. "
                 "사람이 확인한 뒤 dataset approve 로 승인해야 평가에 쓰입니다.")
    else:
        _say("질문지에서 바뀐 것이 없습니다.")
    _say(f"문항마다 읽은 문서·판정·근거 문장: {sheet}")
    _say("정답 문서가 빠져 있으면 정밀도가, 잘못 들어가 있으면 재현율이 실제보다 낮게 나옵니다. 점수가 이상하면 이 표의 판정을 보세요.")
    return 0


def _stability(args, judge_factory) -> int:
    from anvil_code.qa_eval.runner import JUDGED_METRICS, judge_stability

    results = read_results(args.results)
    embed = None if args.no_embedding else _checked_embedder()
    scored_names = {name for row in results for name, value in (row.get("scores") or {}).items() if value is not None}
    judge = judge_factory(args.judge_model) if scored_names & set(JUDGED_METRICS) else None
    with tempfile.TemporaryDirectory() as scratch:  # an empty folder, so ragas scores everything anew
        ragas_scorer = None
        if any(name.startswith(RAGAS_PREFIX) for name in scored_names):
            config = store.load_config(store.home_dir(args.home))
            ragas_scorer = _ragas_setup(config, judge_factory, Path(scratch), judge_model=args.judge_model,
                                        python=args.ragas_python, parallel=args.parallel,
                                        no_embedding=args.no_embedding)["scorer"]
        outcome = judge_stability(results, judge, embed, args.n, args.parallel, ragas=ragas_scorer)
        _free_temperature_note(judge)
    if not outcome["metrics"]:
        _note("다시 판정할 답변이 없습니다.")
        return 2
    folder = Path(args.results) if Path(args.results).is_dir() else Path(args.results).parent
    (folder / "stability.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _say(f"같은 답변 {outcome['rows']}건을 한 번 더 판정해 처음 점수와 비교했습니다.")
    _say("| 지표 | 점수가 달라진 질문 | 질문당 평균 차이 | 가장 큰 차이 | 평균 (처음 → 다시) |")
    _say("|---|---|---|---|---|")
    for name, item in outcome["metrics"].items():
        _say(f"| {METRIC_LABELS[name]} | {item['moved']}/{item['n']} | {item['row_gap']:.2f} | "
             f"{item['row_gap_max']:.2f} | {item['mean_first']:.2f} → {item['mean_second']:.2f} |")
    _say("평균의 차이가 이 정도라면, 평가 사이에 그보다 작은 변화는 서비스가 아니라 판정이 흔들린 것일 수 있습니다.")
    return 0


def _judge_check(args, judge_factory) -> int:
    from anvil_code.qa_eval.runner import CONTROL_METRICS, PADDED, RIGHT, WRONG, control_rows, judge_check

    home = store.home_dir(args.home)
    config = store.load_config(home)
    if not Path(args.dataset).is_file() and args.dataset in store.list_datasets(home):
        rows = store.evaluation_rows(store.read_dataset(home, args.dataset))
    else:
        rows = load_dataset(args.dataset)
    controls = control_rows(rows, args.n)
    if len({row["source_id"] for row in controls}) < 2:
        _note("기준 답변이 있는 질문이 2건 이상 있어야 판정 점검을 할 수 있습니다.")
        return 2
    engine = (args.engine or str(config.get("engine") or "ragas")).strip().lower()
    metrics = [name for name in CONTROL_METRICS
               if (name.startswith(RAGAS_PREFIX) and engine in ("ragas", "both"))
               or (not name.startswith(RAGAS_PREFIX) and engine in ("builtin", "both"))]
    if not metrics:
        _note(f"engine 은 builtin, ragas, both 중 하나여야 합니다 (지금: {engine}).")
        return 2
    out_dir = Path(args.out) if args.out else (
        (home / "runs" if (home / "config.json").is_file() else Path(DEFAULT_OUT)) / f"judge-check-{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    embed = None if args.no_embedding else _checked_embedder()
    judge = judge_factory(args.judge_model) if needs_judge(metrics) else None
    ragas_scorer = None
    if any(name.startswith(RAGAS_PREFIX) for name in metrics):
        ragas_scorer = _ragas_setup(config, judge_factory, out_dir, judge_model=args.judge_model, python=args.ragas_python,
                                    parallel=args.parallel, no_embedding=args.no_embedding)["scorer"]
    _note(f"질문 {len({row['source_id'] for row in controls})}건으로 점수를 미리 아는 답변 {len(controls)}개를 만들어 채점합니다.")
    outcome = judge_check(controls, judge, metrics, embed, args.parallel, ragas=ragas_scorer)
    (out_dir / "judge-check.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _free_temperature_note(judge)
    if not outcome["metrics"]:
        _note("채점된 점수가 없습니다. 판정 모델 연결을 확인해 주세요.")
        for item in outcome["error_reasons"]:
            _note(f"  이유 ({item['count']}개): {item['reason']}")
        return 2
    _say(f"판정 점검: 사람 없이 점수를 미리 아는 답변으로 판정이 맞는지 봤습니다 (질문 {outcome['questions']}건).")
    _say(f"  '{RIGHT}'를 답변으로 넣으면 높게(0.5 이상), '{WRONG}'을 넣으면 낮게(0.5 미만) 나와야 합니다.")
    _say(f"  '{PADDED}'(맞는 답이지만 기준 답변보다 긴 답)도 높게 나와야, 길게 답하는 서비스에 쓸 수 있는 지표입니다.")
    _say(f"| 지표 | 제대로 가른 비율 | {RIGHT} (평균 · 맞게 본 수) | {WRONG} (평균 · 맞게 본 수) | "
         f"{PADDED} (평균 · 높게 본 수) | 채점 실패 |")
    _say("|---|---|---|---|---|---|")
    for name, item in outcome["metrics"].items():
        padded = "-" if not item["padded_n"] else (
            f"{number(item['padded_mean'])} · {item['padded_ok']}/{item['padded_n']}"
            + (" (긴 답을 감점하는 지표)" if item["length_sensitive"] else ""))
        _say(f"| {METRIC_LABELS[name]} | {percent(item['accuracy'])} | {number(item['right_mean'])} · "
             f"{item['right_ok']}/{item['right_n']} | {number(item['wrong_mean'])} · {item['wrong_ok']}/{item['wrong_n']} | "
             f"{padded} | {item['failed']} |")
    sensitive = [METRIC_LABELS[name] for name, item in outcome["metrics"].items() if item["length_sensitive"]]
    if sensitive:
        _say(f"  {', '.join(sensitive)}: 기준 답변에 없는 내용도 감점하는 지표라 '{PADDED}'은 제대로 가른 비율에 넣지 않았습니다. "
             "길게 답하는 서비스의 목표로는 쓰지 마세요.")
    unscored = [METRIC_LABELS[name] for name in metrics if name not in outcome["metrics"]]
    if unscored:
        _say(f"  [주의] 점수가 하나도 나오지 않은 지표: {', '.join(unscored)}")
    for item in outcome["error_reasons"]:
        _say(f"  채점 실패 이유 ({item['count']}개): {item['reason']}")
    for name, item in outcome["metrics"].items():
        for miss in item["missed"][:5]:
            _say(f"  [잘못 가름] {METRIC_LABELS[name]} · {miss['id']} · {miss['control']} → {miss['score']:.2f}")
    _say("이 점검은 쉬운 경우(정답 그대로, 전혀 다른 답)만 봅니다. 여기서 틀리는 지표는 믿기 어렵고, "
         "다 맞더라도 일부만 맞는 답을 얼마나 잘 가르는지는 따로 알 수 없습니다.")
    _say(f"자세한 결과: {out_dir / 'judge-check.json'}")
    return 0


def _sheet(args) -> int:
    results = read_results(args.results)
    folder = Path(args.results) if Path(args.results).is_dir() else Path(args.results).parent
    path = Path(args.out) if args.out else folder / "review.csv"
    count = write_sheet(results, path, args.n)
    _say(f"{count}건을 뽑아 {path} 에 적었습니다.")
    _say(f"'{HUMAN_COLUMN}' 열에 답변이 맞으면 O, 틀리면 X를 적은 뒤 agreement 를 실행하세요. "
         "마지막 열(판정 모델 점수)은 가리고 판정하는 편이 좋습니다.")
    return 0


def _agreement(args) -> int:
    outcome = agreement(Path(args.sheet), args.threshold)
    if not outcome["n"]:
        _note(f"'{HUMAN_COLUMN}' 열에 O/X가 적힌 줄이 없습니다.")
        return 2
    _say(f"사람과 판정 모델의 일치율: {outcome['agreement'] * 100:.0f}% ({outcome['n']}건, 기준 점수 {outcome['threshold']})")
    _say(f"  둘 다 맞다고 봄 {outcome['both_yes']}건 / 둘 다 틀리다고 봄 {outcome['both_no']}건")
    _say(f"  판정 모델만 맞다고 봄 {outcome['judge_only']}건 (판정이 후함)")
    _say(f"  사람만 맞다고 봄 {outcome['human_only']}건 (판정이 박함)")
    if outcome["disagreements"]:
        _say("  엇갈린 질문: " + ", ".join(outcome["disagreements"][:20]))
    if outcome["agreement"] < 0.8:
        _say("일치율이 80%에 못 미칩니다. 이 판정 모델의 점수만으로 결정하기는 어렵습니다.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anvil qa-eval", description="QnA / RAG 서비스 평가")
    parser.add_argument("--home", default="", help="평가 폴더 (기본: ./qa-eval 또는 QA_EVAL_HOME)")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("guide", help="사용법")
    init = commands.add_parser("init", help="질문지와 대상 설정 예시 만들기")
    init.add_argument("folder", nargs="?", default="")
    run = commands.add_parser("run", help="평가 실행")
    run.add_argument("dataset")
    run.add_argument("--target", default="")
    run.add_argument("--label", default="")
    run.add_argument("--out", default="")
    run.add_argument("--metrics", default="core")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--parallel", type=int, default=4)
    run.add_argument("--judge-model", default="")
    run.add_argument("--collect-only", action="store_true")
    run.add_argument("--fresh", action="store_true")
    run.add_argument("--no-embedding", action="store_true")
    run.add_argument("--service", default="")
    run.add_argument("--answers", default="")
    run.add_argument("--service-parallel", type=int, default=0)   # 0: the service's or the folder's setting, else SERVICE_PARALLEL
    run.add_argument("--retry-failed", action="store_true")
    run.add_argument("--no-history", action="store_true")
    run.add_argument("--gate", action="store_true")
    run.add_argument("--engine", default="", choices=["", "builtin", "ragas", "both"])
    run.add_argument("--ragas-python", default="")
    run.add_argument("--docs", default="")
    commands.add_parser("ragas-check", help="ragas가 설치된 파이썬 확인")
    data = commands.add_parser("dataset", help="질문지 관리")
    actions = data.add_subparsers(dest="action")
    actions.add_parser("list")
    item = actions.add_parser("import")
    item.add_argument("file")
    item.add_argument("--name", required=True)
    item.add_argument("--draft", action="store_true")
    item.add_argument("--note", default="")
    for name in ("check", "show", "add", "update", "approve", "retire", "restore", "export", "log"):
        item = actions.add_parser(name)
        item.add_argument("name", nargs="?", default="")
        item.add_argument("--name", "--dataset", dest="name_option", default="")
        if name == "show":
            item.add_argument("--id", default="")
            item.add_argument("--status", default="", choices=["", *store.STATUSES])
            item.add_argument("--category", default="")
            item.add_argument("--find", default="")
            item.add_argument("--full", action="store_true")
        if name == "add":
            item.add_argument("--id", default="")
            item.add_argument("--question", default="")
            item.add_argument("--ground-truth", "--answer", "--reference", dest="ground_truth", default="")
            item.add_argument("--category", default="")
            item.add_argument("--must-include", default="")
            item.add_argument("--reference-docs", default="")
            item.add_argument("--unanswerable", action="store_true")
            item.add_argument("--source", default="")
            item.add_argument("--note", default="")
            item.add_argument("--draft", action="store_true")
        if name == "update":
            item.add_argument("--id", required=True)
            item.add_argument("--ground-truth", "--answer", "--reference", dest="ground_truth", default=None)
            for option in ("--question", "--category", "--must-include", "--reference-docs", "--answerable", "--source", "--note"):
                item.add_argument(option, default=None)
        if name in ("approve", "retire", "restore"):
            item.add_argument("ids", nargs="*")
            item.add_argument("--id", default="")
            item.add_argument("--note", default="")
            if name == "approve":
                item.add_argument("--all", action="store_true")
        if name == "export":
            item.add_argument("file", nargs="?", default="")
            item.add_argument("--blank-answers", action="store_true")
        if name == "log":
            item.add_argument("--last", type=int, default=30)
            item.add_argument("--id", default="")
            item.add_argument("--full", action="store_true")
    found = commands.add_parser("reference-docs", help="원천문서 폴더에서 질문마다 정답 문서 찾기")
    found.add_argument("dataset")
    found.add_argument("--docs", default="")
    found.add_argument("--id", default="")
    found.add_argument("--limit", type=int, default=0)
    found.add_argument("--candidates", type=int, default=-1)
    found.add_argument("--redo", action="store_true")
    found.add_argument("--fresh", action="store_true")
    found.add_argument("--dry-run", action="store_true")
    found.add_argument("--parallel", type=int, default=4)
    found.add_argument("--judge-model", default="")
    found.add_argument("--no-embedding", action="store_true")
    stable = commands.add_parser("stability", help="판정이 얼마나 흔들리는지")
    stable.add_argument("results")
    stable.add_argument("--n", type=int, default=10)
    stable.add_argument("--parallel", type=int, default=4)
    stable.add_argument("--judge-model", default="")
    stable.add_argument("--no-embedding", action="store_true")
    stable.add_argument("--ragas-python", default="")
    check = commands.add_parser("judge-check", help="사람 없이 판정이 맞는지 점검")
    check.add_argument("dataset")
    check.add_argument("--n", type=int, default=20)
    check.add_argument("--engine", default="", choices=["", "builtin", "ragas", "both"])
    check.add_argument("--parallel", type=int, default=4)
    check.add_argument("--judge-model", default="")
    check.add_argument("--no-embedding", action="store_true")
    check.add_argument("--ragas-python", default="")
    check.add_argument("--out", default="")
    commands.add_parser("goals", help="목표와 쓸 수 있는 항목 이름")
    commands.add_parser("manual", help="평가를 어떤 순서로 하고 무엇을 보고하는지 (평가 매뉴얼)")
    link = commands.add_parser("connect", help="서비스가 알려 주는 평가 설정을 config.json 에 넣기")
    link.add_argument("address")
    link.add_argument("--header", action="append", default=[], metavar="'이름: 값'",
                      help="서비스 앞의 중간 서버가 요구하는 값 (예: 'Cookie: ${AKA_COOKIE}' — ${환경변수}는 호출할 때 채웁니다)")
    link.add_argument("--insecure", action="store_true", help="https 인증서를 확인하지 않음 (사내 인증서)")
    link.add_argument("--ca-file", default="", help="사내 인증서 파일")
    link.add_argument("--no-proxy", action="store_true", help="환경의 프록시 설정(http_proxy)을 거치지 않음")
    link.add_argument("--proxy", action="store_true", help="사내 주소라도 환경의 프록시를 거침")
    retrieval = commands.add_parser("retrieval", help="검색 품질(정답 문서 기준)만 따로 보기")
    retrieval.add_argument("results")
    retrieval.add_argument("--docs", default="")
    retrieval.add_argument("--service", default="")
    history = commands.add_parser("history", help="평가 이력과 추이")
    history.add_argument("--service", default="")
    history.add_argument("--dataset", default="")
    history.add_argument("--last", type=int, default=20)
    compare = commands.add_parser("compare", help="두 평가 결과 비교")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.add_argument("--pairwise", action="store_true")
    compare.add_argument("--margin", type=float, default=0.05)
    compare.add_argument("--parallel", type=int, default=4)
    compare.add_argument("--judge-model", default="")
    compare.add_argument("--out", default="")
    sheet = commands.add_parser("sheet", help="사람이 확인할 표 만들기")
    sheet.add_argument("results")
    sheet.add_argument("--n", type=int, default=30)
    sheet.add_argument("--out", default="")
    agree = commands.add_parser("agreement", help="사람 판정과 판정 모델의 일치율")
    agree.add_argument("sheet")
    agree.add_argument("--threshold", type=float, default=0.5)
    return parser


def main(argv: list[str], judge_factory, command: str = "anvil qa-eval") -> int:
    """``judge_factory(model_name)`` returns ``judge(prompt) -> reply text``."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:
        if stop.code:
            _note(usage_hint(argv, command))
        return int(stop.code or 0)
    try:
        if args.command in (None, "guide"):
            _say(guide_text(command))
            return 0
        if args.command == "init":
            folder = args.folder or str(store.home_dir(args.home))
            written = store.init_home(Path(folder)) + write_templates(folder)
            written += list(filter(None, [write_manual(Path(folder), command)]))
            for path in written:
                _say(f"만들었습니다: {path}")
            if not written:
                _say(f"{folder} 에 이미 파일이 있어 그대로 두었습니다.")
            return 0
        if args.command == "run":
            return _run(args, judge_factory)
        if args.command == "dataset":
            return _dataset(args)
        if args.command == "ragas-check":
            return _ragas_check(args)
        if args.command == "reference-docs":
            return _reference_docs(args, judge_factory)
        if args.command == "stability":
            return _stability(args, judge_factory)
        if args.command == "judge-check":
            return _judge_check(args, judge_factory)
        if args.command == "goals":
            return _goals(args)
        if args.command == "connect":
            given = {}
            for line in args.header:
                name, _, value = line.partition(":")
                if not name.strip() or not value.strip():
                    raise DatasetError(f"--header 는 '이름: 값' 으로 적습니다: {line}")
                given[name.strip()] = value.strip()
            made = connect(args.address, store.home_dir(args.home), headers=given, insecure=args.insecure, ca_file=args.ca_file,
                           proxy=False if args.no_proxy else True if args.proxy else None)
            write_manual(store.home_dir(args.home), command)
            _say(f"서비스 설정을 넣었습니다: {made['config']}")
            _say("평가할 수 있는 서비스: " + ", ".join(made["services"]))
            _say(f"질문을 보내는 주소: {made['url']}")
            if made["moved"]:
                _say(f"  (서비스가 알려 준 주소 {made['moved']} 대신, 연결에 쓴 주소를 기준으로 넣었습니다)")
            if made["probe"]["ok"]:
                _say("질문 주소 확인: 서비스가 응답합니다.")
                _say(f"다음: {command} run <질문지 이름> --service {made['services'][0]} --limit 5 --no-history --out qa-eval/runs/시험")
                return 0
            _say("질문 주소 확인: 서비스의 응답을 받지 못했습니다. 이대로 평가하면 모든 질문이 실패합니다.")
            _say("  " + made["probe"]["said"])
            return 1
        if args.command == "retrieval":
            return _retrieval(args)
        if args.command == "manual":
            _say(manual_text(command))
            return 0
        if args.command == "history":
            return _history(args)
        if args.command == "compare":
            return _compare(args, judge_factory)
        if args.command == "sheet":
            return _sheet(args)
        return _agreement(args)
    except (DatasetError, TargetError, EmbeddingError, ragas_engine.RagasError, FileNotFoundError) as error:
        _note(str(error))
        return 2
    except KeyboardInterrupt:
        _note("중단했습니다. 같은 --out 으로 다시 실행하면 이어서 합니다.")
        return 130
