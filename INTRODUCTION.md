# Anvil Code 소개
### 명령 `anvil` — 사내 OpenAI-compatible 모델 서버로 동작하는 터미널 자율 에이전트

---

## 1. 이 도구는 무엇인가

**Anvil Code**는 사내 OpenAI-compatible 모델 서버를 사용하는 자율 에이전트입니다.  
사용자가 자연어로 지시하면, AI가 스스로 필요한 작업을 판단하고 실행한 뒤 결과를 돌려줍니다.

- OpenAI API 또는 OpenAI-compatible 내부 엔드포인트에서 동작
- 실제 API key는 추적 파일에 저장하지 않고 셸 환경변수 또는 비공개 `.env.local`로 주입
- Python 표준 라이브러리와 고정 버전의 `openai`, `textual` 패키지로 구동
- Claude Code와 비슷한 REPL형 CLI, slash command, 세션 상태 표시 제공

---

## 화면 사용법 (터미널 UI)

대화는 위에서 스크롤되고 입력줄은 항상 아래에 고정됩니다. Claude Code와 같은 방식으로 씁니다.

| 입력 | 동작 |
|------|------|
| `Enter` | 보내기. 작업 중에 보내면 대기열에 들어가 다음 단계에서 전달됩니다(작업은 멈추지 않음). |
| `\` + `Enter`, `Ctrl+J`, `Shift+Enter` | 줄바꿈 |
| `Esc` | 진행 중인 작업 중단. 입력이 있을 때 두 번 누르면 입력 지우기. |
| `Ctrl+C` | 입력 지우기 → 작업 중단 → 두 번 누르면 종료 |
| `↑` / `↓` | 이전 입력 불러오기 (`~/.anvil-code/prompt_history.jsonl`에 보관) |
| `/` | 명령 목록. `↑`/`↓`로 고르고 `Tab`으로 완성, `Enter`로 실행 |
| `@` | 파일 경로 찾기. `Tab` 또는 `Enter`로 넣기 |
| `!명령` | 셸 명령을 직접 실행. 결과는 다음 요청 때 모델에도 전달됩니다. |
| `Shift+Tab` | 권한 모드 전환: 기본 → 수정 자동 승인 → 계획(읽기 전용) |
| `Ctrl+O` | 도구 결과 펼치기/접기 |
| `PgUp` / `PgDn`, 마우스 휠 | 대화 스크롤 |
| `Ctrl+Y` | 마지막 답변 복사 |
| `?` (빈 입력줄) | 단축키 보기 |
| `Ctrl+R` | 이전 입력 검색 (입력해서 좁히고 `Enter`로 가져오기) |
| `Esc` 두 번 (빈 입력줄) | 이전 메시지 시점으로 되돌리기: 대화, 파일, 또는 둘 다 |
| `/resume`, `/model` | 저장된 세션, 모델을 목록에서 고르기(`/model 이름`으로 바로 바꾸기). 목록은 환경 변수에 적어 둔 모델(`OPENAI_MODEL_1`, `OPENAI_MODEL_2` …, 모델마다 `_BASE_URL`·`_API_KEY`를 따로 줄 수 있음. 같은 서버면 `OPENAI_MODELS`에 쉼표로) 또는 설정의 `availableModels`, 없으면 서버가 알려 주는 목록. 고른 모델은 설정 파일에 저장됩니다. 시작 모델 순서는 Claude Code와 같이 `--model` > 환경 변수 `OPENAI_MODEL` > 설정 파일의 `model` |
| `/context` | 컨텍스트 창을 무엇이 얼마나 쓰고 있는지 보기 |
| 긴 텍스트 붙여넣기 | `[Pasted text #1 +40 lines]`로 접혀 표시되고, 보낼 때 원문이 전달됨 |

승인 창은 입력줄 자리에 뜹니다. `1` 한 번 허용, `2` 같은 동작은 다시 묻지 않음, `3` 또는 `Esc` 거절입니다.

- **승인 한 번으로 묶기**: 셸 명령 승인 창의 2번은 `pytest *`처럼 도구 단위로 허용합니다. `rm`, `git push`, `curl` 같은 명령과 `;`·`&&`로 이은 명령은 매번 묻습니다(작업 폴더로의 `cd <폴더> &&`는 예외).
- **실행 중 출력**: 빌드·테스트가 도는 동안 마지막 출력 몇 줄이 도구 줄 아래에 보입니다.
- **알림**: 15초 넘게 걸린 작업이 끝나거나 승인을 기다리면 터미널 벨이 울립니다(`ANVIL_CODE_TUI_BELL=0`으로 끔).
- **백그라운드 작업 이어받기**: 백그라운드로 돌린 명령이나 하위 작업이 답변이 끝난 뒤에 끝나면, 말을 걸지 않아도 스스로 결과를 확인해 이어서 보고합니다(`ANVIL_CODE_BACKGROUND_FOLLOW_UP=0`으로 끔).
- **무응답 처리**: 모델 서버가 응답하지 않으면 시간 제한 뒤 자동으로 다시 시도하고, 마지막에는 스트리밍 없이 한 번 더 시도합니다.
- **승인이 필요한 것**: 파일 쓰기·수정, 그리고 상태를 바꾸는 셸 명령입니다. `ls`, `git status`, `git diff` 같은 조회 명령은 묻지 않고 실행합니다.
- **수정 안전장치**: 파일은 먼저 읽어야 고칠 수 있고, 읽은 뒤 바뀐 파일은 다시 읽어야 합니다.
- **할 일 목록**: 여러 단계 작업에서는 진행 상황이 입력줄 위에 표시됩니다.
- **질문**: 요청이 모호하면 선택지를 보여 주고 묻습니다. 번호로 고르거나 직접 입력할 수 있습니다.
- **계획 모드**: 조사 후 계획을 보여 주고 승인을 받습니다. 승인하면 바로 구현으로 넘어갑니다.
- **기억**: 프로젝트별 메모 파일(`~/.anvil-code/memory/<프로젝트>/MEMORY.md`)이 다음 세션에도 이어집니다. `/memory`로 볼 수 있습니다.

### 터미널 화면 없이 실행

```bash
anvil -p "질문 또는 지시"                       # 한 번 실행하고 결과만 출력 (읽기 전용)
anvil -p "..." --permission-mode acceptEdits   # 작업 폴더 안의 파일 수정 허용
anvil -p "..." --auto-approve                  # 승인이 필요한 동작을 모두 허용 (무인 실행용)
anvil -p "..." --json                          # {"result", "subtype", "session_id", "is_error", "stats"}
anvil -p "..." --output-format stream-json     # 단계마다 JSON 한 줄 (도구 시작·완료, 답변, 결과)
anvil -p "..." --max-turns 20                  # 모델 단계 수 제한
cat 지시.txt | anvil -p -                       # 표준 입력으로 지시
anvil -c                                       # 이 폴더의 마지막 세션 이어하기
anvil --resume <session-id>                    # 지정한 세션 이어하기
```

승인 묻지 않기: 화면에서 파일 수정·명령 실행 때마다 뜨는 승인 확인을 끄려면 아래 중 하나를 씁니다.

- 화면에서 `shift+tab`을 눌러 `approvals off`가 보일 때까지 바꿉니다(기본 → 수정 자동 허용 → 계획 → 승인 끔).
- 시작할 때 `anvil --permission-mode autoApprove`.
- 늘 끄려면 설정 파일 `~/.anvil-code/config.jsonc`에 `{"permissions": {"defaultMode": "autoApprove"}}`를 적습니다.

승인을 꺼도 설정에서 `deny`로 막아 둔 동작은 실행되지 않고, 평가 문항 승인(`qa-eval dataset approve`)처럼 사람이 직접 확인해야 하는 동작은 계속 묻습니다.


### 실행 파일 (리눅스 · 윈도우)

파이썬 설치 없이 파일 하나로 쓰는 실행 파일이 있습니다: `release/linux-x86_64/anvil`(RHEL 8 계열 이상, 인텔/AMD 64비트)와 `release/windows-x86_64/anvil.exe`(Windows 10/11). 윈도우에서는 Git Bash가 있으면 그것으로, 없으면 PowerShell로 명령을 실행합니다. 설치·설정·다시 빌드하는 방법은 `docs/anvil-code-binary-deployment.md`에 있습니다.

### QnA 서비스 평가 (qa-eval)

LLM + RAG 방식의 질의응답 서비스를 질문지로 평가하는 기능이 들어 있습니다. RAGAS와 같은 방식의 지표를 추가 패키지 없이 계산하며, 판정은 연결된 모델이 합니다. 대화 중에 "이 질문지로 QnA 서비스를 평가해 줘"라고 시켜도 되고, 직접 실행해도 됩니다. 화면에서는 `/qa-eval`로 사용법을 봅니다.

```bash
anvil qa-eval init 폴더                                   # 질문지·대상 설정 예시 만들기
anvil qa-eval run questions.csv --target target.json --label 새서비스
anvil qa-eval run answers.jsonl --label 기존서비스          # 답변이 이미 들어 있는 파일
anvil qa-eval compare 기존결과폴더 새결과폴더 --pairwise     # 두 서비스 비교
anvil qa-eval sheet 결과폴더 --n 30                        # 사람이 O/X를 적을 표
anvil qa-eval agreement review.csv                         # 사람과 판정 모델의 일치율
```

기본으로 재는 것은 네 가지뿐입니다(2026-12-11 결정, 외부에서 통용되는 지표). 채점은 ragas 패키지가 하고(`ragas_context_recall`, `ragas_context_precision`, `ragas_faithfulness`, `ragas_factual_recall`), ragas를 쓸 수 없는 곳에서는 `--engine builtin`으로 같은 네 가지를 내장 채점으로 잽니다. 목표: Context Recall 0.80, Context Precision 0.80, Faithfulness 0.90, Factual Correctness(recall) 0.80 이상. 아래 표의 나머지는 `--metrics all`이나 `--metrics 이름`으로 따로 잴 때만 나옵니다.

| 지표 | 뜻 | 필요한 열 |
|---|---|---|
| 근거 충실도 (faithfulness) | 답변의 주장이 검색된 근거로 확인되는 비율 | 답변, 근거 |
| 질문 적합도 (answer_relevancy) | 답변이 질문에 맞게 답한 정도 | 답변 |
| 검색 정밀도 (context_precision) | 쓸모 있는 근거가 앞 순위에 온 정도 | 근거 |
| 검색 재현율 (context_recall) | 기준 답변의 내용이 근거에 들어 있는 비율 | 근거, 정답 |
| 정답 일치도 (answer_correctness) | 답변과 기준 답변의 사실이 맞는 정도 (빠진 내용·어긋난 내용만 감점, 기준 답변에 없는 내용을 덧붙여도 감점하지 않음) | 답변, 정답 |
| 정답 포함률 (answer_coverage) | 기준 답변의 내용이 답변에 들어 있는 비율 (답변이 길어도 감점하지 않음, 기본 목표) | 답변, 정답 |
| 핵심 사실 포함률 (key_facts) | 필수 표현이 답변에 들어 있는 비율 (모델 판정 없음) | 답변, 핵심사실 |

함께 나오는 서비스 품질 항목: 정답과 어긋난 답변 비율, 답을 피한 비율, 자료에 답이 없는 질문을 가려낸 비율, 호출 실패율, 응답 시간. 결과 폴더에는 `results.jsonl`(질문별 판정 내역), `summary.json`, `report.md`, `report.html`이 생기고, 끊긴 실행은 같은 `--out`으로 이어집니다.

**질문지·목표·이력 관리.** `anvil qa-eval init`으로 평가 폴더(`qa-eval/`)를 만들면 그 안에서 계속 관리합니다.

```bash
anvil qa-eval dataset import 질문.xlsx --name 상품문의     # 질문지 등록·합치기 (id가 같으면 수정)
anvil qa-eval reference-docs 상품문의 --docs 원천문서폴더   # 질문마다 정답 문서를 원천문서에서 찾아 적기 (검색 재현율·정밀도용)
anvil qa-eval dataset check 상품문의                       # 중복, 빠진 기준 답변 등 점검
anvil qa-eval dataset add 상품문의 --question "..." --ground-truth "..." --draft --source 출처
anvil qa-eval dataset approve 상품문의 --all               # 검토 전 문항 승인
anvil qa-eval dataset retire 상품문의 --id q012 --note 이유 # 평가에서 제외 (지우지 않음)
anvil qa-eval dataset export 상품문의 수정용.csv            # 엑셀로 고친 뒤 다시 import
anvil qa-eval dataset log 상품문의                         # 변경 기록
anvil qa-eval run 상품문의 --service new                   # 평가 + 목표 확인 + 이력 기록
anvil qa-eval goals                                        # 목표와 쓸 수 있는 항목 이름
anvil qa-eval history --service new                        # 추이 표와 그림(history.html)
```

- 질문지는 `qa-eval/datasets/<이름>.jsonl`에 한 줄에 한 문항으로 저장되고, 바뀔 때마다 변경 기록과 판 번호가 남습니다. 사용 중(active)인 문항만 평가에 쓰이며, 검토 전(draft) 문항은 사람이 승인해야 쓰입니다.
- 목표는 `qa-eval/config.json`의 `goals`에 `{"context_recall": {"min": 0.8}, "answer_coverage": {"min": 0.8}}`처럼 적습니다. 평가할 때마다 달성 여부와 직전 평가 대비 변화가 나오고, `--gate`를 주면 미달일 때 종료 코드 1로 끝납니다.
- 서비스가 응답에 실어 주는 숫자(토큰 수, 검색 시간 등)는 서비스 설정의 `measures`에 경로를 적으면 평균과 95번째 값이 함께 집계되고 목표로도 쓸 수 있습니다.
- 목표 종류: `min`(이상), `max`(이하), `max_drop`(직전 평가보다 이만큼 넘게 떨어지면 미달), `max_rise`(이만큼 넘게 오르면 미달). 항목 뒤에 `@분류`를 붙이면 분류별 평균에 목표를 겁니다(예: `answer_correctness@상품문의`).
- 글자를 흘려보내는 서비스는 서비스 설정에 `"stream": true`(필요하면 조각 글 경로 `delta`)를 적으면 답변을 이어 붙이고, 첫 글자까지 걸린 시간(`first_token_p50`, `first_token_p95`)을 함께 잽니다.
- 평가는 답변 수집과 판정으로 나뉩니다. 서비스에는 기본으로 한 번에 16건씩 묻고(`--service-parallel N`, 또는 `config.json`의 `serviceParallel`), 판정도 동시에 합니다(`--parallel`). 응답 시간은 그만큼 동시에 물었을 때의 값이므로, 한 건씩 물을 때의 응답 시간을 재려면 1로 둡니다. 실패한 호출과 빠진 판정은 `--retry-failed`로 그것만 다시 합니다.
- 직접 부를 수 없는 서비스는 `dataset export 이름 답변표.csv --blank-answers`로 빈 답변표를 만들어 채운 뒤 `run 이름 --answers 답변표.csv --label 기존서비스`로 같은 질문지·이력에 묶어 평가합니다.
- 어시스턴트가 넣거나 질문·정답을 고친 문항은 자동으로 "검토 전"이 되고, 승인(`approve`)과 되살리기(`restore`)는 항상 사람에게 묻습니다(무인 실행에서는 거부). 변경 기록(`dataset log 이름 --full`)에는 누가(사람/어시스턴트) 무엇을 어떻게 바꿨는지 남습니다.
- `stability 결과폴더 --n 10`은 같은 답변을 한 번 더 판정해 점수가 얼마나 흔들리는지 보여 줍니다. 평가 사이의 변화가 그보다 작으면 판정 잡음일 수 있습니다.
- 평가 폴더는 글 파일뿐이므로 git에 올려 변경 이력을 함께 관리할 수 있습니다.

주의: 점수는 판정 모델이 매깁니다. `sheet`와 `agreement`로 사람 판정과 맞는지 먼저 확인하세요. 내장 지표는 계산 방식이 RAGAS를 따르지만 판정 문구가 달라 ragas 패키지의 수치와 똑같지는 않습니다.

길게 답하는 서비스: 정답 포함률과 ragas의 사실 재현율(`ragas_factual_recall`)·정답 정확도(`ragas_answer_accuracy`)를 보세요. ragas의 정답 일치도와 사실 정확도(F1)는 기준 답변에 없는 내용을 감점합니다(내장 정답 일치도는 감점하지 않음). `judge-check`는 "정답에 다른 내용을 덧붙인 답"도 넣어, 지표가 긴 답을 감점하는지 사람 없이 보여 줍니다.

ragas 패키지로 채점하기: `run ... --engine ragas`는 ragas 패키지가 직접 채점한 지표(`ragas_faithfulness` 등)를 내고, `--engine both`는 내장 지표와 나란히 냅니다. ragas는 패키지 약 90개를 끌고 오므로 이 프로그램에 넣지 않았습니다. ragas를 설치한 파이썬을 따로 두고(`python -m venv ragas-env && ragas-env/bin/pip install ragas`) 그 경로를 환경 변수 `QA_EVAL_RAGAS_PYTHON`이나 `config.json`의 `"ragas": {"python": "..."}`에 적습니다. `anvil qa-eval ragas-check`로 확인합니다. 판정 모델은 내장 방식과 같은 모델을 씁니다. 판정 문구는 한글입니다: ragas가 모델에 보내는 지시문과 예시 18개를 모두 한글 번역본(`anvil_code/qa_eval/ragas_prompts_ko.json`)으로 바꿔 보내고, 채점 계산만 ragas가 합니다. 번역본은 ragas 0.4.4 기준이며, 설치된 ragas의 문구가 그와 다르면 그 지표는 영어로 채점하지 않고 실패로 알려 줍니다(`ragas-check`가 미리 보여 줍니다). 영어 원문 그대로 채점하려면 `"ragas": {"language": "english"}`를 적습니다. ragas 점수에는 판정 모델이 실제로 답한 내용에서 뽑은 이유(근거에서 확인되지 않은 주장, 빠진 내용 등)가 보고서에 함께 실립니다. 판정을 믿을 수 있는지는 사람 없이 두 가지로 봅니다: `judge-check 질문지`는 기준 답변을 그대로 넣으면 높게, 다른 질문의 기준 답변을 넣으면 낮게 나오는지 지표별로 보고, `stability 결과폴더`는 같은 답변을 한 번 더 채점해 점수가 얼마나 움직이는지 봅니다(ragas 점수 포함). ragas 0.4.4 설치 파일 묶음(`anvil-ragas-wheels`)은 따로 전달하며 `pip install --no-index --find-links <폴더> ragas==0.4.4`로 인터넷 없이 설치합니다. 인터넷이 없는 곳에서는 바깥에서 같은 운영체제·파이썬 판으로 `pip download ragas -d wheels-ragas`를 실행해 받은 폴더를 들여와 `pip install --no-index --find-links wheels-ragas ragas`로 설치합니다.

정답 문서 기준 검색 지표: 질문지에 `정답문서`(reference_docs) 열로 "이 질문에 답하려면 찾아와야 하는 문서"를 적고, 서비스 설정의 `contextIds`에 응답에서 문서 이름이나 id를 꺼낼 경로를 적으면(답변 파일이면 `검색문서` 열) 정답 문서 재현율(`doc_recall`), 정밀도(`doc_precision`), 첫 정답 문서 순위(`doc_mrr`), 순위 점수(`doc_ndcg`)를 계산합니다. 모델 판정 없이 문서 이름을 비교하므로 실행할 때마다 같은 값이 나옵니다. 같은 문서의 조각이 여러 개 검색되면 한 번으로 셉니다.

임베딩 모델: 환경 변수(또는 `.env`)에 `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`를 설정하면 질문 적합도는 질문 간 유사도 평균으로, 정답 일치도는 사실 일치 75% + 뜻 유사도 25%로 계산합니다(RAGAS 방식). 설정이 없으면 판정 모델만으로 계산하고 보고서에 그렇게 적습니다. 유사도 값의 높낮이는 임베딩 모델마다 다르므로 질문 적합도는 절대값보다 서비스 간 차이로 봅니다.

환경 변수: `ANVIL_CODE_TUI_MOUSE=0`으로 두면 마우스를 잡지 않아 터미널 자체의 선택·복사를 쓸 수 있습니다(이때 스크롤은 `PgUp`/`PgDn`).

---

## 2. 적용된 하네스 엔지니어링 요소

> 하네스(Harness): LLM 단독 호출을 넘어, 모델이 실제 업무를 수행하도록 감싸는 인프라 구조

### 2-1. Agent Loop — ReAct 패턴
```
사용자 지시 → [생각] → [도구 실행] → [결과 확인] → [생각] → ... → 최종 답변
```
모델이 한 번 답변하고 끝나는 것이 아니라, Claude Code와 같이 도구 루프에 횟수 제한이 없어서, 모델이 도구 없이 답할 때까지 계속 진행합니다. 멈추는 것은 사용자(`Esc`)이고, 긴 작업은 자동 압축으로 컨텍스트를 유지합니다. 횟수는 일부러 정할 때만 적용됩니다(`--max-turns`, 에이전트 정의, 설정 `agent.maxToolRounds`). `-p` 실행에서 그 횟수에 닿으면 `subtype: error_max_turns` 오류 결과와 종료 코드 1로 끝납니다.  
복잡한 다단계 업무(파일 검색 → 내용 분석 → 보고서 작성)를 한 번의 지시로 처리합니다.

### 2-2. Function Calling (도구 사용)
모델이 외부 세계와 상호작용하는 핵심 메커니즘입니다.  
JSON Schema로 정의된 9개 기본 도구를 모델이 필요에 따라 스스로 선택·호출합니다.
현재 등록된 도구는 REPL의 `/tools` 또는 `python assistant.py --tools --json`으로 확인할 수 있습니다.

| 도구 | 역할 |
|------|------|
| `Bash` | 시스템 명령 실행 (파일 목록, 프로세스 확인 등) |
| `Read` | 파일 내용 읽기 (대용량도 범위 지정 가능) |
| `Write` | 새 파일 생성 |
| `Edit` | 기존 파일 특정 구간 수정 |
| `ApplyPatch` | unified diff 기반의 다중 파일 패치 적용 |
| `Glob` | 패턴으로 파일 탐색 (`**/*.csv` 등) |
| `Grep` | 파일 내 키워드·정규식 검색 |
| `LS` | 디렉토리 구조 확인 |
| `Task` | 등록된 하위 에이전트를 child session으로 실행 |

### 2-3. 스트리밍 (Streaming)
모델의 응답이 생성되는 즉시 실시간으로 화면에 출력됩니다.  
긴 보고서 작성 중에도 사용자는 생성 과정을 바로 확인할 수 있습니다.

### 2-4. Auto-Compaction — 컨텍스트 자동 압축
장시간 대화가 이어져 토큰 한도에 가까워지면, 모델이 지금까지의 대화를 스스로 요약해 핵심 맥락만 유지합니다.  
세션을 끊지 않고 긴 업무를 연속으로 처리할 수 있습니다.

```
토큰 사용량 임박 감지 → 대화 전체를 요약 → 요약본으로 대화 재개
```

### 2-5. 병렬 도구 실행
읽기 전용 작업(여러 파일 동시 읽기, 다중 검색)은 `ThreadPoolExecutor`로 병렬 처리합니다.  
파일 변경이 수반되는 작업은 순서를 보장해 직렬 처리합니다.

### 2-6. 세션 관리 (Session Persistence)
대화 이력을 JSON으로 로컬 저장하고, 언제든 불러올 수 있습니다.  
어제 하던 업무를 오늘 이어서 진행하는 것이 가능합니다.

```
/sessions  → 저장된 세션 목록 확인
/resume    → 이전 대화 이어 하기 (대화는 자동 저장됩니다)
```

### 2-7. 동적 컨텍스트 주입 (Context Injection)
실행 시점의 환경 정보(현재 디렉토리, OS, 날짜, 사용 가능한 도구 목록)를 시스템 프롬프트에 자동 삽입합니다.  
AI가 자신이 어떤 환경에서 무엇을 할 수 있는지 항상 인지한 상태로 동작합니다.

### 2-8. 보안 레이어
Bash 도구 사용 시 위험 명령(디스크 직접 쓰기, `rm -rf /`, Fork Bomb 등)을 정규식 패턴으로 사전 차단합니다.  
모델이 잘못된 명령을 생성하더라도 실행 전 필터링됩니다.

---

## 3. 일상 업무 적용 사례

코딩 업무 외에도 **파일을 다루는 모든 업무**에 바로 적용할 수 있습니다.

---

### 문서 검색 및 정보 추출

> "규정집 폴더에서 '한도 초과' 관련 조항을 모두 찾아서 요약해줘"

Grep으로 키워드 검색 → 해당 파일 Read → 조항 요약 출력  
수십 개의 내부 문서를 사람이 일일이 열어볼 필요 없이, 한 줄 지시로 완료됩니다.

---

### 보고서 자동 생성

> "이번 달 거래 로그 파일들을 읽고, 이상 건수와 금액을 집계해서 보고서 파일로 저장해줘"

Glob으로 해당 월 파일 탐색 → Read로 내용 읽기 → 집계 및 분석 → Write로 보고서 저장  
반복적인 월간/주간 보고서 초안을 자동화할 수 있습니다.

---

### 데이터 비교 및 검증

> "구버전 설정 파일과 신버전 설정 파일을 비교해서 변경된 항목만 알려줘"

두 파일 동시 Read(병렬 실행) → 차이점 분석 → 변경 사항 리스트 출력  
릴리즈 전 설정 검토, 계약서 개정 내용 확인 등에 활용됩니다.

---

### 내부 감사 및 로그 분석

> "지난주 접속 로그에서 심야(00시~06시) 접속 기록만 뽑아서 정리해줘"

Grep으로 시간대 패턴 검색 → Read로 상세 내용 확인 → 결과를 표 형식으로 정리  
수 GB의 로그를 직접 열지 않고 조건부 추출이 가능합니다.

---

### 문서 일괄 변환 및 정리

> "contracts 폴더의 모든 txt 파일에서 고객명과 계약번호를 뽑아서 하나의 목록 파일로 만들어줘"

Glob으로 대상 파일 전체 탐색 → 파일별 Read 및 패턴 추출 → Write로 통합 목록 생성  
수작업으로 수십 분 걸리는 단순 반복 업무를 수분 내 처리합니다.

---

### 업무 지침서 초안 작성

> "현재 폴더에 있는 프로세스 설명 파일들을 참고해서 신입 직원용 업무 매뉴얼 초안을 만들어줘"

기존 문서들을 맥락으로 읽은 뒤 → 새 문서 구조를 설계하고 → Write로 초안 생성  
기존 자료를 그대로 활용해 일관된 문체와 내용으로 작성됩니다.

---

## 4. 실행 요건

| 항목 | 내용 |
|------|------|
| Python 버전 | 3.10 이상 |
| 필요 패키지 | `openai`, `textual` |
| 네트워크 | OpenAI API 또는 내부 OpenAI-compatible 서버 접근 가능 환경 |
| 설정 | 셸 환경변수 또는 비공개 `.env.local`에 API 키·주소·모델명 기재 |

```bash
# .env.local 예시
OPENAI_API_KEY=sk-your-real-key
OPENAI_BASE_URL=https://내부-openai-compatible-주소/v1
OPENAI_MODEL=qwen-3.6-35b
```

예시 placeholder 키(`sk-your-api-key-here`, `internal-key-or-any-string`)는
실제 키로 로드되지 않습니다. 라이브 호출 전에는 셸 환경변수나 ignore된
`.env.local`에 실제 키를 넣어주세요.

```bash
# 이름 있는 CLI로 실행
bin/anvil

# Python 경로로 실행
python bin/anvil
python assistant.py
```

실행 후 `/doctor`로 로컬 준비 상태를 확인하고, 실제 모델 연결은
`/model-smoke`로 확인할 수 있습니다. `/model-smoke`는 현재 모델에 매우 짧은
요청만 보내며 도구 실행은 하지 않습니다.

비대화형 점검이 필요하면 다음처럼 실행할 수 있습니다.

```bash
python assistant.py --version
python assistant.py --model-info --json
bin/anvil --version
python bin/anvil --version
python assistant.py --doctor
python assistant.py --doctor --json
python assistant.py --self-check --json
python assistant.py --model-smoke --model qwen-3.6-35b --timeout 15
```

로컬 검증을 한 번에 돌리려면 다음 명령을 사용합니다.

```bash
python scripts/verify_anvil_code.py
```

실제 모델 호출까지 확인하려면 `--live`를 추가합니다.

```bash
python scripts/verify_anvil_code.py --live
```

OpenAI-compatible endpoint를 임시로 바꾸려면 다음처럼 실행합니다.

```bash
python assistant.py --model-smoke --base-url https://internal.example/v1 --timeout 15
```

키를 파일이나 셸 히스토리에 남기고 싶지 않다면 비표시 프롬프트로 한 번만 주입할 수 있습니다.

```bash
python assistant.py --model-smoke --api-key-prompt
```

자동화 환경에서는 stdin 주입도 사용할 수 있습니다.

```bash
python assistant.py --model-smoke --api-key-stdin
```

비대화형 점검 명령의 exit code는 자동화 스크립트에서 그대로 사용할 수 있습니다.

| 코드 | 의미 |
|------|------|
| `0` | 성공 |
| `1` | 준비 상태 또는 모델 연결 확인 실패 |
| `2` | 잘못된 CLI 옵션 |

자동화에서 결과를 파싱해야 하면 `--json`을 붙여 구조화 출력으로 받을 수 있습니다.
JSON에는 `command`, `ok`, `exit_code`, `model` 같은 필드가 포함됩니다.
잘못된 CLI 옵션도 `--json`이 있으면 `command: "args"` 형태의 JSON 오류로 출력됩니다.

---

## 5. 확장 가능성

현재 구현된 7개 도구 외에, 필요에 따라 다음과 같은 도구를 추가할 수 있습니다.

- **DB 조회 도구** — SQL 실행 결과를 AI가 분석
- **HTTP 요청 도구** — 내부 API 호출 및 결과 처리
- **엑셀/CSV 도구** — 스프레드시트 직접 읽기·쓰기
- **이메일 초안 도구** — 분석 결과를 바로 메일 본문으로 작성
- **알림 도구** — 조건 충족 시 슬랙·메신저 발송

도구 하나를 Python 함수 하나로 정의하면 즉시 에이전트가 활용할 수 있는 구조입니다.

---

> **핵심 가치**: 사람이 "무엇을 원하는지"만 말하면, AI가 "어떻게 할지"를 판단하고 실행합니다.  
> 코딩 지식 없이도, 파일과 데이터를 다루는 어떤 업무든 자동화할 수 있습니다.
