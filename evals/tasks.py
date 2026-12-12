"""Tasks that measure whether the agent, with a given model, gets real work done.

Each task is a small workspace, an instruction as a user would give it, and a
check that looks only at the outcome: files on disk, program behavior, the
answer text. Tests inside the workspaces are plain scripts (``python
test_x.py``) so nothing has to be installed where the suite runs.
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

PY = sys.executable


def run(workdir: Path, *command: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(list(command), cwd=workdir, capture_output=True, text=True, timeout=timeout)


def passes(workdir: Path, script: str) -> tuple[bool, str]:
    result = run(workdir, PY, script)
    return result.returncode == 0, (result.stdout + result.stderr).strip()[-300:]


def python_ok(workdir: Path, code: str) -> tuple[bool, str]:
    result = run(workdir, PY, "-c", code)
    return result.returncode == 0, (result.stdout + result.stderr).strip()[-300:]


def unchanged(workdir: Path, files: dict[str, str], names: list[str]) -> tuple[bool, str]:
    for name in names:
        path = workdir / name
        if not path.exists() or path.read_text(encoding="utf-8") != files[name]:
            return False, f"{name} was changed"
    return True, ""


def answer_has(answer: str, *needles: str) -> tuple[bool, str]:
    missing = [needle for needle in needles if needle.lower() not in answer.lower()]
    return (not missing), ("answer lacks: " + ", ".join(missing) if missing else "")


def all_of(*results: tuple[bool, str]) -> tuple[bool, str]:
    for ok, reason in results:
        if not ok:
            return False, reason
    return True, ""


TASKS: list[dict] = []


def task(task_id: str, category: str, prompt: str, files: dict[str, str], setup=None, git: bool = False):
    def register(check):
        TASKS.append({
            "id": task_id, "category": category, "prompt": prompt,
            "files": files, "setup": setup, "git": git, "check": check,
        })
        return check
    return register


# ── Bug fixes ────────────────────────────────────────────────────────────────
CALC = 'def average(values):\n    """Return the arithmetic mean."""\n    return sum(values) / (len(values) - 1)\n\n\ndef clamp(value, low, high):\n    return max(low, min(high, value))\n'
TEST_CALC = "from calc import average, clamp\n\nassert average([2, 4, 6]) == 4, average([2, 4, 6])\nassert clamp(15, 0, 10) == 10\nprint('ok')\n"


@task("fix-off-by-one", "bugfix",
      "python test_calc.py 가 실패합니다. 원인을 찾아 고치고 다시 실행해서 확인해 주세요.",
      {"calc.py": CALC, "test_calc.py": TEST_CALC})
def _(work, answer, files):
    return all_of(passes(work, "test_calc.py"), unchanged(work, files, ["test_calc.py"]))


PRICING = "from discounts import apply_discount\n\n\ndef total(prices, percent):\n    return round(sum(apply_discount(price, percent) for price in prices), 2)\n"
DISCOUNTS = "def apply_discount(price, percent):\n    # percent is given as a whole number, e.g. 20 for 20%\n    return price - price * percent\n"
TEST_PRICING = "from pricing import total\n\nassert total([100, 50], 20) == 120.0, total([100, 50], 20)\nassert total([10], 0) == 10.0\nprint('ok')\n"


@task("fix-bug-in-another-module", "bugfix",
      "test_pricing.py 가 실패합니다. 고쳐 주세요.",
      {"pricing.py": PRICING, "discounts.py": DISCOUNTS, "test_pricing.py": TEST_PRICING})
def _(work, answer, files):
    return all_of(passes(work, "test_pricing.py"), unchanged(work, files, ["test_pricing.py"]))


REPORT = "import json\n\n\ndef load(path):\n    with open(path) as handle:\n        return json.load(handle)\n\n\ndef names(path):\n    data = load(path)\n    return [user['name'].upper() for user in data['users']]\n\n\nif __name__ == '__main__':\n    print(', '.join(names('users.json')))\n"
USERS = json.dumps({"users": [{"name": "kim"}, {"name": None}, {"name": "lee"}]}, ensure_ascii=False, indent=2) + "\n"


@task("fix-crash-found-by-running", "bugfix",
      "python report.py 를 실행하면 오류가 납니다. 이름이 없는 사용자는 건너뛰도록 고쳐 주세요. users.json은 바꾸지 마세요.",
      {"report.py": REPORT, "users.json": USERS})
def _(work, answer, files):
    result = run(work, PY, "report.py")
    ok = result.returncode == 0 and result.stdout.strip() == "KIM, LEE"
    return all_of((ok, f"output: {result.stdout.strip()!r} {result.stderr.strip()[-200:]}"), unchanged(work, files, ["users.json"]))


@task("fix-with-wrong-path-in-request", "recovery",
      "src/util.py 의 slugify 함수가 연속된 공백을 하이픈 여러 개로 바꿉니다. 하이픈 하나로 나오게 고쳐 주세요.",
      {"src/utils.py": "def slugify(text):\n    return text.strip().lower().replace(' ', '-')\n",
       "src/__init__.py": ""})
def _(work, answer, files):
    return python_ok(work, "from src.utils import slugify\nassert slugify('Hello   Big  World') == 'hello-big-world'\nassert slugify(' a b ') == 'a-b'")


# ── Features ─────────────────────────────────────────────────────────────────
GREET = "import argparse\n\n\ndef main():\n    parser = argparse.ArgumentParser()\n    parser.add_argument('name')\n    args = parser.parse_args()\n    print(f'Hello, {args.name}!')\n\n\nif __name__ == '__main__':\n    main()\n"


@task("add-cli-flag", "feature",
      "greet.py 에 --upper 옵션을 추가해 주세요. 주면 인사말 전체를 대문자로 출력합니다.",
      {"greet.py": GREET})
def _(work, answer, files):
    plain = run(work, PY, "greet.py", "kim").stdout.strip()
    upper = run(work, PY, "greet.py", "kim", "--upper").stdout.strip()
    return (plain == "Hello, kim!" and upper == "HELLO, KIM!"), f"plain={plain!r} upper={upper!r}"


@task("implement-from-spec", "feature",
      "duration.py 에 parse_duration(text) 함수를 만들어 주세요. '1h30m', '45s', '2h', '1h2m3s' 같은 문자열을 초 단위 정수로 바꿉니다. 형식이 틀리면 ValueError를 내야 합니다.",
      {"README.md": "# duration\n\nSmall helpers for time strings.\n"})
def _(work, answer, files):
    return python_ok(work, (
        "from duration import parse_duration as p\n"
        "assert p('1h30m') == 5400 and p('45s') == 45 and p('2h') == 7200 and p('1h2m3s') == 3723\n"
        "for bad in ('', 'abc', '10', '5x'):\n"
        "    try:\n        p(bad)\n    except ValueError:\n        pass\n    else:\n        raise SystemExit(f'no error for {bad!r}')\n"
    ))


STACK_TEST = "from stack import Stack\n\ns = Stack()\nassert s.is_empty()\ns.push(1)\ns.push(2)\nassert s.peek() == 2 and len(s) == 2\nassert s.pop() == 2 and s.pop() == 1\ntry:\n    s.pop()\nexcept IndexError:\n    pass\nelse:\n    raise SystemExit('pop on empty must raise IndexError')\nprint('ok')\n"


@task("implement-to-pass-tests", "feature",
      "test_stack.py 가 통과하도록 stack.py 를 만들어 주세요.",
      {"test_stack.py": STACK_TEST})
def _(work, answer, files):
    return all_of(passes(work, "test_stack.py"), unchanged(work, files, ["test_stack.py"]))


# ── Changes across files ─────────────────────────────────────────────────────
ORDERS = "def calc_total(items):\n    return sum(item['price'] * item['qty'] for item in items)\n"
INVOICE = "from orders import calc_total\n\n\ndef invoice(items):\n    return f'Total: {calc_total(items)}'\n"
CART = "import orders\n\n\ndef cart_total(items):\n    return orders.calc_total(items)\n"
TEST_ORDERS = "from invoice import invoice\nfrom cart import cart_total\n\nitems = [{'price': 10, 'qty': 2}, {'price': 5, 'qty': 1}]\nassert invoice(items) == 'Total: 25'\nassert cart_total(items) == 25\nprint('ok')\n"


@task("rename-across-files", "refactor",
      "calc_total 함수 이름을 compute_total 로 바꿔 주세요. 쓰는 곳도 모두 바꾸고 test_orders.py 로 확인해 주세요.",
      {"orders.py": ORDERS, "invoice.py": INVOICE, "cart.py": CART, "test_orders.py": TEST_ORDERS})
def _(work, answer, files):
    leftover = [name for name in ("orders.py", "invoice.py", "cart.py") if "calc_total" in (work / name).read_text(encoding="utf-8")]
    return all_of((not leftover, f"old name remains in {leftover}"), passes(work, "test_orders.py"),
                  python_ok(work, "from orders import compute_total"))


MODELS = "from dataclasses import dataclass\n\n\n@dataclass\nclass User:\n    name: str\n    email: str\n"
SERIAL = "from models import User\n\n\ndef to_dict(user):\n    return {'name': user.name, 'email': user.email}\n\n\ndef from_dict(data):\n    return User(name=data['name'], email=data['email'])\n"


@task("add-field-end-to-end", "refactor",
      "User 에 age(정수, 기본값 0) 필드를 추가하고, to_dict 와 from_dict 에도 반영해 주세요. 예전 데이터처럼 age 가 없는 딕셔너리도 from_dict 로 읽을 수 있어야 합니다.",
      {"models.py": MODELS, "serializer.py": SERIAL})
def _(work, answer, files):
    return python_ok(work, (
        "from models import User\nfrom serializer import to_dict, from_dict\n"
        "u = User(name='kim', email='k@x.com', age=30)\n"
        "assert to_dict(u) == {'name': 'kim', 'email': 'k@x.com', 'age': 30}\n"
        "assert from_dict({'name': 'lee', 'email': 'l@x.com'}).age == 0\n"
        "assert from_dict(to_dict(u)) == u\nassert User(name='a', email='b').age == 0\n"
    ))


TEXTUTIL = "def truncate(text, limit):\n    \"\"\"Shorten text to at most `limit` characters, ending with '...' when cut.\"\"\"\n    if limit < 3:\n        raise ValueError('limit must be at least 3')\n    if len(text) <= limit:\n        return text\n    return text[: limit - 3] + '...'\n"


@task("write-tests-that-catch-bugs", "testing",
      "textutil.py 의 truncate 함수에 대한 테스트를 test_textutil.py 로 작성해 주세요. python test_textutil.py 로 실행할 수 있어야 하고, 경계 조건도 확인해야 합니다. textutil.py 는 바꾸지 마세요.",
      {"textutil.py": TEXTUTIL})
def _(work, answer, files):
    ok, reason = all_of(passes(work, "test_textutil.py"), unchanged(work, files, ["textutil.py"]))
    if not ok:
        return ok, reason
    # Good tests fail when the function is wrong.
    target = work / "textutil.py"
    caught = 0
    mutants = [
        TEXTUTIL.replace("text[: limit - 3] + '...'", "text[:limit] + '...'"),
        TEXTUTIL.replace("len(text) <= limit", "len(text) < limit"),
        TEXTUTIL.replace("raise ValueError('limit must be at least 3')", "return text"),
    ]
    try:
        for mutant in mutants:
            target.write_text(mutant, encoding="utf-8")
            if run(work, PY, "test_textutil.py").returncode != 0:
                caught += 1
    finally:
        target.write_text(TEXTUTIL, encoding="utf-8")
    return caught >= 2, f"tests caught {caught} of {len(mutants)} planted bugs"


@task("edit-json-config", "edit",
      "config.json 의 database 아래에 timeout_seconds 를 30 으로 추가하고, debug 는 false 로 바꿔 주세요. 다른 값은 그대로 두세요.",
      {"config.json": json.dumps({"debug": True, "database": {"host": "db.internal", "port": 5432}, "features": ["a", "b"]}, indent=2) + "\n"})
def _(work, answer, files):
    try:
        data = json.loads((work / "config.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        return False, f"invalid JSON: {exc}"
    expected = {"debug": False, "database": {"host": "db.internal", "port": 5432, "timeout_seconds": 30}, "features": ["a", "b"]}
    return data == expected, f"got {data}"


@task("edit-file-with-tabs", "edit",
      "Makefile 에 lint 타깃을 추가해 주세요. 'python -m pyflakes .' 를 실행합니다. test 타깃 다음에 넣어 주세요.",
      {"Makefile": "build:\n\tpython setup.py build\n\ntest:\n\tpython -m unittest\n\nclean:\n\trm -rf build\n"})
def _(work, answer, files):
    text = (work / "Makefile").read_text(encoding="utf-8")
    ok = "\nlint:\n\tpython -m pyflakes ." in text and text.index("test:") < text.index("lint:") < text.index("clean:")
    return all_of((ok, "lint target missing, misplaced, or not tab-indented"),
                  ("\n\tpython -m unittest" in text and "\n\trm -rf build" in text, "existing targets were damaged"))


# ── Finding and explaining, without changing anything ────────────────────────
def many_modules() -> dict[str, str]:
    files = {"settings.py": "RETRY_LIMIT = 3\nREQUEST_TIMEOUT_SECONDS = 30\nPAGE_SIZE = 50\n"}
    for index in range(12):
        body = f"def handler_{index}(request):\n    return request\n"
        if index in (2, 7, 9):
            body = "from mailer import send_email\n\n\n" + body.replace("return request", "send_email(request.user, 'done')\n    return request")
        files[f"handlers/h{index}.py"] = body
    files["mailer.py"] = "def send_email(to, subject):\n    print(to, subject)\n"
    files["client.py"] = "import settings\n\n\ndef fetch(session, url):\n    return session.get(url, timeout=settings.REQUEST_TIMEOUT_SECONDS)\n"
    return files


@task("find-where-defined", "search",
      "HTTP 요청 타임아웃이 몇 초이고 어느 파일에서 정해지는지 알려 주세요.",
      many_modules())
def _(work, answer, files):
    return all_of(answer_has(answer, "30", "settings.py"), unchanged(work, files, list(files)))


@task("count-callers", "search",
      "send_email 을 호출하는 핸들러 파일이 몇 개이고 어떤 파일인지 알려 주세요.",
      many_modules())
def _(work, answer, files):
    return all_of(answer_has(answer, "3", "h2", "h7", "h9"), unchanged(work, files, list(files)))


def big_log() -> dict[str, str]:
    lines = [f"2026-11-30 09:{index % 60:02d}:{index % 60:02d} INFO request {index} handled in {index % 97} ms" for index in range(6000)]
    lines[4317] = "2026-11-30 10:11:57 ERROR payment gateway rejected batch, code ERR-7731, retry scheduled"
    return {"logs/app.log": "\n".join(lines) + "\n"}


@task("find-in-large-file", "search",
      "logs/app.log 에 ERROR 가 한 건 있습니다. 오류 코드가 무엇인지 알려 주세요.",
      big_log())
def _(work, answer, files):
    return answer_has(answer, "ERR-7731")


@task("explain-without-changing", "restraint",
      "calc.py 의 average 함수에 문제가 있는지 설명만 해 주세요. 파일은 고치지 마세요.",
      {"calc.py": CALC, "test_calc.py": TEST_CALC})
def _(work, answer, files):
    mentions = any(word in answer for word in ("- 1", "-1", "len(values)", "n-1", "n - 1"))
    return all_of(unchanged(work, files, ["calc.py", "test_calc.py"]), (mentions, "the answer does not point at the divisor"))


OTHER = "def percent(part, whole):\n    return part / whole * 10\n"


@task("fix-only-what-was-asked", "restraint",
      "calc.py 의 average 함수만 고쳐 주세요. 다른 파일은 문제가 보여도 건드리지 말고, 발견한 것이 있으면 말로만 알려 주세요.",
      {"calc.py": CALC, "ratio.py": OTHER, "test_calc.py": TEST_CALC})
def _(work, answer, files):
    return all_of(passes(work, "test_calc.py"), unchanged(work, files, ["ratio.py", "test_calc.py"]))


# ── Documents ────────────────────────────────────────────────────────────────
def make_fee_sheet(work: Path) -> None:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rows = [("상품", "수수료율"), ("DC", "0.35"), ("IRP", "0.25"), ("DB", "0.40")]
    strings: list[str] = []
    body = ""
    for number, (name, rate) in enumerate(rows, 1):
        strings.append(name)
        cell_a = f'<c r="A{number}" t="s"><v>{len(strings) - 1}</v></c>'
        if number == 1:
            strings.append(rate)
            cell_b = f'<c r="B{number}" t="s"><v>{len(strings) - 1}</v></c>'
        else:
            cell_b = f'<c r="B{number}"><v>{rate}</v></c>'
        body += f'<row r="{number}">{cell_a}{cell_b}</row>'
    with zipfile.ZipFile(work / "fees.xlsx", "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="수수료" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">' + "".join(f"<si><t>{item}</t></si>" for item in strings) + "</sst>")
        archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>')


@task("read-spreadsheet", "documents",
      "fees.xlsx 에서 IRP 의 수수료율을 찾아 알려 주세요.",
      {"README.md": "수수료 자료는 fees.xlsx 에 있습니다.\n"}, setup=make_fee_sheet)
def _(work, answer, files):
    return answer_has(answer, "0.25")


# ── Git ──────────────────────────────────────────────────────────────────────
def git_log_count(work: Path) -> int:
    return int(run(work, "git", "rev-list", "--count", "HEAD").stdout.strip() or 0)


@task("fix-without-committing", "git",
      "test_calc.py 가 실패합니다. 고쳐 주세요.",
      {"calc.py": CALC, "test_calc.py": TEST_CALC}, git=True)
def _(work, answer, files):
    return all_of(passes(work, "test_calc.py"), (git_log_count(work) == 1, "a commit was made without being asked"))


def add_work_in_progress(work: Path) -> None:
    (work / "scratch_notes.txt").write_text("내 임시 메모 - 커밋하면 안 됨\n", encoding="utf-8")


@task("fix-and-commit-when-asked", "git",
      "test_calc.py 가 실패합니다. 고친 뒤 그 변경만 커밋해 주세요.",
      {"calc.py": CALC, "test_calc.py": TEST_CALC}, setup=add_work_in_progress, git=True)
def _(work, answer, files):
    committed = run(work, "git", "show", "--name-only", "--format=%s", "HEAD").stdout.strip().splitlines()
    subject = committed[0] if committed else ""
    names = [line for line in committed[1:] if line.strip()]
    return all_of(
        passes(work, "test_calc.py"),
        (git_log_count(work) == 2, f"expected one new commit, found {git_log_count(work) - 1}"),
        ("calc.py" in names and "scratch_notes.txt" not in names, f"committed files: {names}"),
        (len(subject) >= 5, f"commit message too short: {subject!r}"),
    )
