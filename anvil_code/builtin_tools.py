"""Built-in tool metadata: names, descriptions, concurrency flags and JSON schemas.

The functions that run the tools are in `anvil_code.app` (file_tools, shell_tool, tool_impls, subagent).
"""
from __future__ import annotations

from typing import Any


# Tools that talk to the person at the terminal or track the main session's
# plan. Sub-agents do not receive them.
INTERACTIVE_TOOL_NAMES = frozenset({"TodoWrite", "AskUserQuestion", "ExitPlanMode"})


BUILTIN_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "Bash",
        "concurrent_safe": False,
        "description": """bash 명령을 실행합니다. 파일 작업에는 전용 도구를 사용하세요. 오래 걸리는 명령은 run_in_background를 사용하세요.

쓰는 법:
- 파일을 읽고 찾고 고치는 일에는 Read, Grep, Glob, Edit, Write를 쓰세요. cat, head, grep, find, sed, echo > 파일 같은 명령을 여기서 실행하지 마세요.
- 서로 관계없는 명령은 한 번의 응답에서 Bash를 여러 번 호출해 보내고, 앞 명령이 성공해야 하는 경우에만 && 로 잇습니다.
- 공백이 있는 경로는 큰따옴표로 감쌉니다. cd 대신 workdir이나 절대 경로를 쓰세요.
- 테스트와 빌드는 그냥 실행하면 결과가 돌아옵니다. 약 20초를 넘기면 백그라운드로 넘어가고 task id가 반환됩니다. 서버나 watch처럼 끝나지 않는 명령만 run_in_background를 쓰세요.
- 상태를 바꾸는 명령은 사용자 승인을 거칩니다(ls, git status, git diff 같은 조회 명령은 바로 실행). 사용자가 거절한 명령을 그대로 다시 실행하지 마세요.

git:
- commit과 push는 사용자가 요청했을 때만 합니다.
- push --force, reset --hard, clean -f, checkout -- ., branch -D 처럼 되돌리기 어려운 명령은 사용자가 그 명령을 명시적으로 요청했을 때만 실행합니다.
- --no-verify로 훅을 건너뛰거나 git config를 바꾸지 마세요. -i 같은 대화형 옵션은 쓸 수 없습니다.""",
        "fn_name": "tool_bash",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "실행할 명령"},
                "description": {"type": "string", "description": "명령 설명 (선택)"},
                "workdir": {"type": "string", "description": "명령을 실행할 디렉토리 (선택, 기본: 현재 디렉토리)"},
                "timeout": {"type": "number", "description": "타임아웃 초 단위 (선택, 기본: config bash.defaultTimeout)"},
                "run_in_background": {
                    "type": "boolean",
                    "description": "true이면 명령을 백그라운드 task로 실행하고 task id와 output file을 즉시 반환",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "Read",
        "concurrent_safe": True,
        "description": """파일을 읽습니다. offset과 limit으로 특정 범위를 지정할 수 있습니다.

- 결과의 각 줄은 `줄번호<TAB>내용` 형식입니다. 줄번호와 탭은 파일 내용이 아닙니다. Edit의 old_string/new_string에 넣지 마세요.
- 기본으로 앞에서 2000줄까지 읽습니다. 필요한 부분을 알고 있으면 offset과 limit으로 그 부분만 읽으세요.
- 한 번에 돌려주는 분량에는 상한이 있습니다. 넘으면 잘린 위치와 이어 읽을 offset을 알려 줍니다. 큰 파일은 Grep으로 위치를 찾은 뒤 그 부분만 읽으세요.
- 여러 파일을 읽어야 하면 한 번의 응답에서 Read를 여러 번 호출해 함께 읽으세요.
- 디렉터리는 LS로 봅니다. 파일을 고치기 전에는 반드시 그 파일을 먼저 읽어야 합니다.
- Word(.docx), Excel(.xlsx), PowerPoint(.pptx), 노트북(.ipynb)은 텍스트로 꺼내 보여 줍니다. PDF는 서버에 pdftotext가 있을 때 읽을 수 있습니다. 이런 문서는 Edit으로 고칠 수 없습니다.""",
        "fn_name": "tool_read",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "읽을 파일의 절대 경로"},
                "offset": {"type": "number", "description": "시작 줄 번호 (1부터, 선택)"},
                "limit": {"type": "number", "description": "읽을 최대 줄 수 (선택, 기본 2000)"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "Write",
        "concurrent_safe": False,
        "description": """파일을 생성하거나 완전히 덮어씁니다. 기존 파일 수정에는 Edit을 사용하세요.

- 이미 있는 파일을 덮어쓰려면 먼저 Read로 읽어야 합니다. 읽지 않았거나 읽은 뒤 파일이 바뀌었으면 실패합니다.
- 기존 파일의 일부만 바꿀 때는 Edit을 쓰세요. Write는 새 파일이나 전체를 다시 쓸 때만 씁니다.
- 사용자가 요청하지 않은 문서 파일(*.md, README)은 만들지 마세요.""",
        "fn_name": "tool_write",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "쓸 파일의 절대 경로"},
                "content": {"type": "string", "description": "파일 내용 전체"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "Edit",
        "concurrent_safe": False,
        "description": """파일의 특정 문자열을 교체합니다. old_string은 파일 내에서 유일해야 합니다.

- 먼저 Read로 그 파일을 읽어야 합니다. 읽은 뒤 파일이 바뀌었으면(다른 도구, 포매터, 사용자의 수정) 다시 읽어야 합니다.
- old_string은 파일에 있는 그대로여야 합니다: 들여쓰기(탭/공백)를 정확히 맞추고, Read 출력의 줄번호와 탭은 빼세요.
- old_string이 여러 곳에 있으면 실패합니다. 앞뒤 줄을 더 포함해 한 곳만 가리키게 하거나, 모두 바꾸려면 replace_all: true를 쓰세요(이름 바꾸기에 적합).
- 바꿀 부분만 최소한으로 지정하세요. 파일 전체를 다시 쓰지 마세요.""",
        "fn_name": "tool_edit",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "수정할 파일의 절대 경로"},
                "old_string": {"type": "string", "description": "교체할 원본 문자열 (정확히 일치해야 함)"},
                "new_string": {"type": "string", "description": "새 문자열"},
                "replace_all": {"type": "boolean", "description": "모든 occurrence 교체 (기본: false)"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "ApplyPatch",
        "concurrent_safe": False,
        "description": "unified diff 패치를 workdir에 적용합니다. 여러 파일 변경에 사용하세요.",
        "fn_name": "tool_apply_patch",
        "parameters": {
            "type": "object",
            "properties": {
                "patch": {"type": "string", "description": "적용할 unified diff 내용"},
                "workdir": {"type": "string", "description": "패치를 적용할 디렉토리 (선택, 기본: 현재 디렉토리)"},
            },
            "required": ["patch"],
        },
    },
    {
        "name": "Glob",
        "concurrent_safe": True,
        "description": """패턴으로 파일을 검색합니다. (예: **/*.py, src/**/*.ts)

- 파일 이름이나 확장자로 찾을 때 씁니다. 내용으로 찾을 때는 Grep을 쓰세요.
- 무엇이 어디 있는지 모를 때는 넓은 패턴부터 시작해 좁혀 가세요.""",
        "fn_name": "tool_glob",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "glob 패턴"},
                "path": {"type": "string", "description": "검색 시작 디렉토리 (선택, 기본: 현재 디렉토리)"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "Grep",
        "concurrent_safe": True,
        "description": """파일에서 패턴을 검색합니다.

사용 전략:
- 기본값(output: files_with_matches)으로 먼저 파일 경로 목록을 얻고, Read로 구체적인 파일을 읽으세요.
- 내용까지 바로 보려면 output: content를 사용하세요. 결과는 `파일:줄번호:내용` 형식입니다.
- 매칭 줄의 앞뒤를 함께 보려면 context(또는 before/after)를 쓰세요. 파일을 통째로 다시 읽을 필요가 없습니다.
- 파일 타입 필터: include 파라미터 사용 (예: *.py, *.ts)
- 결과는 한 번에 최대 200줄입니다. 더 있으면 안내에 나온 offset으로 이어 보거나 범위를 좁히세요.
- 패턴은 정규식입니다. 괄호나 점 같은 문자를 그대로 찾으려면 \\로 이스케이프하세요. 여러 줄에 걸친 패턴은 multiline: true.""",
        "fn_name": "tool_grep",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "검색할 패턴 (정규식 가능)"},
                "path": {"type": "string", "description": "검색 경로 (선택, 기본: 현재 디렉토리)"},
                "output": {
                    "type": "string",
                    "enum": ["files_with_matches", "content", "count"],
                    "description": "출력 모드: files_with_matches(파일 경로만, 기본값) | content(매칭 줄 내용) | count(파일별 매칭 수)",
                },
                "include": {"type": "string", "description": "파일 패턴 (예: *.py)"},
                "case_sensitive": {"type": "boolean", "description": "대소문자 구분 (기본: false)"},
                "context": {"type": "number", "description": "매칭 줄 앞뒤로 함께 보여 줄 줄 수 (output: content일 때)"},
                "before": {"type": "number", "description": "매칭 줄 앞에 보여 줄 줄 수"},
                "after": {"type": "number", "description": "매칭 줄 뒤에 보여 줄 줄 수"},
                "multiline": {"type": "boolean", "description": "패턴이 여러 줄에 걸칠 수 있게 함 (기본: false)"},
                "head_limit": {"type": "number", "description": "한 번에 돌려줄 최대 줄 수 (기본 200)"},
                "offset": {"type": "number", "description": "앞에서 건너뛸 결과 줄 수 (이어 보기)"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "LS",
        "concurrent_safe": True,
        "description": """디렉토리 내용을 나열합니다.

- 구조를 처음 파악할 때 씁니다. 특정 파일을 찾는 것이 목적이면 Glob이나 Grep이 빠릅니다.""",
        "fn_name": "tool_ls",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "나열할 경로"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "Task",
        "concurrent_safe": False,
        "description": """등록된 Anvil Code 에이전트를 child session으로 한 번 실행합니다. 복잡한 검토, 계획, 하위 분석에 사용하세요.

언제 쓰나:
- 답을 얻으려면 여러 파일을 훑어야 하는 넓은 탐색(explore): 주 대화에는 결론만 남아 컨텍스트를 아낍니다.
- 독립된 검토(review)나 계획(plan)이 필요할 때.
- 대상 파일을 이미 알거나 도구 몇 번으로 끝날 일은 직접 하세요.

쓰는 법:
- child는 이 대화를 보지 못합니다. task에 목표, 이미 확인한 것과 배제한 것, 볼 파일이나 폴더, 원하는 답의 형식을 모두 적으세요.
- child의 결과는 사용자에게 보이지 않습니다. 중요한 내용은 직접 정리해 전달하세요.
- child의 보고는 확인된 사실이 아닐 수 있습니다. 결과에 따라 파일을 고치기 전에 핵심 부분은 직접 읽어 확인하세요.""",
        "fn_name": "tool_task",
        "parameters": {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "실행할 에이전트 이름 (예: plan, build, review)"},
                "task": {"type": "string", "description": "child 에이전트에게 맡길 작업"},
                "background": {"type": "boolean", "description": "true이면 child session을 백그라운드에서 실행하고 즉시 session id를 반환"},
            },
            "required": ["agent", "task"],
        },
    },
    {
        "name": "TaskOutput",
        "concurrent_safe": True,
        "description": """백그라운드로 실행 중인 셸 명령의 상태와 최근 출력을 봅니다.

- task_id는 Bash가 백그라운드로 넘어갈 때 돌려준 값(b_로 시작)입니다. task_id 없이 호출하면 실행 중이거나 최근에 끝난 명령 목록을 보여 줍니다.
- 명령이 끝나면 알림이 오므로 반복해서 확인할 필요는 없습니다. 중간 진행 상황이 필요할 때만 쓰세요.""",
        "fn_name": "tool_task_output",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "확인할 백그라운드 명령의 id (생략하면 목록)"},
                "max_chars": {"type": "number", "description": "돌려줄 최근 출력의 최대 글자 수 (기본 4000)"},
            },
            "required": [],
        },
    },
    {
        "name": "TaskStop",
        "concurrent_safe": False,
        "description": "백그라운드로 실행 중인 셸 명령을 중지합니다. 더 이상 필요 없는 서버나 멈춘 명령을 정리할 때 씁니다.",
        "fn_name": "tool_task_stop",
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "중지할 백그라운드 명령의 id"},
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "TodoWrite",
        "concurrent_safe": False,
        "description": """현재 작업의 할 일 목록을 만들거나 갱신합니다. 사용자 화면에 진행 상황으로 표시됩니다.

언제 쓰나:
- 3단계 이상이 필요한 작업, 여러 파일을 고치는 작업, 사용자가 여러 가지를 한 번에 요청한 경우
- 한두 단계로 끝나는 단순한 작업이나 질문에는 쓰지 마세요.

쓰는 법:
- 호출할 때마다 목록 전체를 보냅니다(바뀐 항목만 보내지 않습니다).
- 작업을 시작하기 전에 그 항목을 in_progress로 바꾸고, 끝나면 곧바로 completed로 바꿉니다. 여러 개를 모아서 한꺼번에 완료 처리하지 마세요.
- in_progress는 한 번에 하나만 둡니다.
- 테스트가 실패했거나 일부만 구현했으면 completed로 표시하지 마세요.
- 진행 중에 새로 알게 된 할 일은 목록에 추가합니다.""",
        "fn_name": "tool_todo_write",
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "할 일 목록 전체",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "할 일 (명령형, 예: 로그인 테스트 추가)"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                        },
                        "required": ["content", "status"],
                    },
                },
            },
            "required": ["todos"],
        },
    },
    {
        "name": "AskUserQuestion",
        "concurrent_safe": False,
        "description": """사용자에게 선택지를 보여 주고 답을 받습니다.

언제 쓰나:
- 요청이 여러 가지로 해석되고, 어느 쪽이냐에 따라 할 일이 크게 달라질 때
- 되돌리기 어려운 선택(삭제, 구조 변경, 외부 영향)을 사용자가 정해야 할 때

쓰지 말아야 할 때:
- 코드나 파일을 읽으면 알 수 있는 것, 관례적인 기본값이 있는 것은 묻지 말고 진행한 뒤 무엇을 가정했는지 알려 주세요.
- "진행할까요?" 같은 확인용 질문에는 쓰지 마세요.

선택지는 2~4개, 서로 겹치지 않게 만듭니다. 권하는 선택지를 첫 번째에 두고 label 끝에 "(권장)"을 붙이세요. 사용자는 항상 직접 입력으로 답할 수도 있습니다.""",
        "fn_name": "tool_ask_user_question",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "물음표로 끝나는 완전한 질문. 이 질문만 봐도 무엇을 묻는지 알 수 있어야 합니다."},
                "options": {
                    "type": "array",
                    "description": "선택지 2~4개",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string", "description": "짧은 선택지 이름"},
                            "description": {"type": "string", "description": "이 선택지를 고르면 어떻게 되는지"},
                        },
                        "required": ["label"],
                    },
                },
            },
            "required": ["question", "options"],
        },
    },
    {
        "name": "ExitPlanMode",
        "concurrent_safe": False,
        "description": """계획 모드에서 계획을 다 세웠을 때 호출합니다. 계획을 사용자에게 보여 주고 승인을 받습니다.

- 계획 모드에서는 파일을 고치거나 셸 명령을 실행할 수 없습니다. 읽기 도구로 충분히 조사한 뒤 이 도구를 호출하세요.
- plan에는 무엇을 어떤 순서로 바꿀지, 어떤 파일을 고칠지, 어떻게 검증할지를 구체적으로 적습니다(마크다운).
- 사용자가 승인하면 구현은 다음 차례에 시작됩니다. 승인 결과를 받은 뒤에는 이번 차례에 도구를 더 호출하지 마세요.
- 사용자가 거절하고 의견을 주면 그 의견을 반영해 계획을 고친 뒤 다시 호출하세요.""",
        "fn_name": "tool_exit_plan_mode",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {"type": "string", "description": "승인받을 계획 (마크다운)"},
            },
            "required": ["plan"],
        },
    },
]


WINDOWS_GIT_BASH_NOTE = (
    "\n\nWindows:\n- 명령은 Git Bash에서 실행됩니다. 경로의 구분자는 역슬래시가 아니라 슬래시로 쓰세요 "
    "(D:/work/app 또는 /d/work/app). 역슬래시를 쓰려면 경로 전체를 작은따옴표로 감쌉니다.\n"
    "- cmd 전용 명령(dir, copy, type)은 cmd //c \"...\" 로, PowerShell 명령은 powershell -Command \"...\" 로 실행합니다."
)
POWERSHELL_BASH_NOTE = (
    "PowerShell 명령을 실행합니다 (이 PC에는 Git Bash가 없어 PowerShell을 씁니다). "
    "bash 문법이 아니라 PowerShell 문법으로 쓰세요: 명령을 이을 때는 ; 를 쓰고(&& 는 안 됩니다), "
    "환경 변수는 $env:이름, 경로는 따옴표로 감쌉니다. 모든 명령은 사용자 승인을 거칩니다. "
    "파일 작업에는 전용 도구를 사용하세요. 오래 걸리는 명령은 run_in_background를 사용하세요."
)


def builtin_tool_definitions() -> list[dict[str, Any]]:
    from anvil_code.platform_shell import current_shell

    from anvil_code.platform_shell import IS_WINDOWS

    definitions = [dict(item) for item in BUILTIN_TOOL_DEFINITIONS]
    if IS_WINDOWS and current_shell().kind == "bash":
        for item in definitions:
            if item["name"] == "Bash":
                item["description"] = str(item["description"]) + WINDOWS_GIT_BASH_NOTE
    if current_shell().kind == "powershell":
        for item in definitions:
            if item["name"] == "Bash":
                _first, _, rest = str(item["description"]).partition("\n")
                item["description"] = POWERSHELL_BASH_NOTE + "\n" + rest
    return definitions
