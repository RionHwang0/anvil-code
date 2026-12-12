#!/usr/bin/env python3
"""Run the task suite against the configured model and report what got done.

    python evals/run.py                       # every task once
    python evals/run.py --runs 3 --parallel 4 # three attempts each, four at a time
    python evals/run.py --only fix- --label qwen-before
    python evals/run.py compare results/a.json results/b.json

The model is whatever Anvil Code is configured to use (OPENAI_BASE_URL,
OPENAI_MODEL, ...). Each task runs in its own throwaway folder with its own
home directory, through the same non-interactive entry point a script would
use: ``anvil -p ... --output-format stream-json``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import TASKS  # noqa: E402


def prepare(task: dict, base: Path) -> Path:
    work = base / "work"
    work.mkdir(parents=True)
    for name, content in task["files"].items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    if task.get("git"):
        for command in (
            ["git", "init", "-q", "-b", "main"],
            ["git", "config", "user.email", "eval@example.com"],
            ["git", "config", "user.name", "Eval"],
            ["git", "add", "-A"],
            ["git", "commit", "-q", "-m", "initial"],
        ):
            subprocess.run(command, cwd=work, check=True, capture_output=True)
    if task.get("setup"):
        task["setup"](work)
    return work


def run_task(task: dict, attempt: int, args: argparse.Namespace) -> dict:
    base = Path(tempfile.mkdtemp(prefix=f"anvil-code-eval-{task['id']}-"))
    record = {"id": task["id"], "category": task["category"], "attempt": attempt}
    try:
        work = prepare(task, base)
        env = dict(os.environ)
        env["HOME"] = str(base / "home")
        (base / "home").mkdir()
        if env.get("OPENAI_API_KEY"):
            env["ANVIL_CODE_SKIP_PROJECT_ENV"] = "1"
        env.pop("ANVIL_CODE_INITIAL_PERMISSION_MODE", None)
        command = [
            sys.executable, str(ROOT / "bin" / "anvil"),
            "-p", task["prompt"],
            "--output-format", "stream-json",
            "--permission-mode", "acceptEdits", "--auto-approve",
            "--max-turns", str(args.max_turns),
        ]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command, cwd=work, env=env, capture_output=True, text=True, timeout=args.timeout,
            )
            output, timed_out = completed.stdout, False
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            timed_out = True
        record["seconds"] = round(time.monotonic() - started, 1)
        events = []
        for line in output.splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        result = next((event for event in reversed(events) if event.get("type") == "result"), {})
        answer = str(result.get("result") or "")
        stats = result.get("stats") or {}
        record.update({
            "tool_calls": stats.get("tool_calls", sum(1 for e in events if e.get("type") == "tool_started")),
            "tool_errors": stats.get("tool_errors", sum(1 for e in events if e.get("type") == "tool_failed")),
            "model_requests": stats.get("model_requests", 0),
            "total_tokens": stats.get("total_tokens", 0),
            "tools": [str(e.get("tool")) for e in events if e.get("type") == "tool_started"],
            "agent_error": str(result.get("error") or ("timed out" if timed_out else "")),
            "answer": answer[:600],
        })
        if timed_out or not result:
            record.update({"passed": False, "reason": record["agent_error"] or "no result from the agent"})
        else:
            try:
                passed, reason = task["check"](work, answer, task["files"])
            except Exception as exc:  # a check that cannot run is a failed task, with the cause
                passed, reason = False, f"check raised {type(exc).__name__}: {exc}"
            record.update({"passed": bool(passed), "reason": reason})
    except Exception as exc:
        record.update({"passed": False, "reason": f"harness error: {type(exc).__name__}: {exc}"})
    finally:
        if args.keep:
            record["workspace"] = str(base)
        else:
            shutil.rmtree(base, ignore_errors=True)
    mark = "PASS" if record.get("passed") else "FAIL"
    print(f"  {mark}  {task['id']:<32} {record.get('seconds', 0):>6}s  "
          f"tools {record.get('tool_calls', 0):>2}  errors {record.get('tool_errors', 0)}  {record.get('reason', '')[:70]}",
          flush=True)
    return record


def summarize(records: list[dict]) -> dict:
    def rate(items: list[dict]) -> float:
        return round(100 * sum(1 for item in items if item.get("passed")) / len(items), 1) if items else 0.0

    def mean(items: list[dict], key: str) -> float:
        values = [item.get(key) or 0 for item in items]
        return round(sum(values) / len(values), 1) if values else 0.0

    by_category: dict[str, list[dict]] = {}
    by_task: dict[str, list[dict]] = {}
    for record in records:
        by_category.setdefault(record["category"], []).append(record)
        by_task.setdefault(record["id"], []).append(record)
    return {
        "attempts": len(records),
        "pass_rate": rate(records),
        "mean_tool_calls": mean(records, "tool_calls"),
        "mean_tool_errors": mean(records, "tool_errors"),
        "mean_model_requests": mean(records, "model_requests"),
        "mean_total_tokens": mean(records, "total_tokens"),
        "mean_seconds": mean(records, "seconds"),
        "by_category": {name: {"pass_rate": rate(items), "attempts": len(items)} for name, items in sorted(by_category.items())},
        "by_task": {name: {"pass_rate": rate(items), "attempts": len(items), "mean_tool_calls": mean(items, "tool_calls")}
                    for name, items in by_task.items()},
    }


def report(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        f"# Anvil Code evaluation — {payload['label']}",
        "",
        f"- model: `{payload['model']}`  ·  date: {payload['date']}  ·  attempts per task: {payload['runs']}",
        f"- **pass rate: {summary['pass_rate']}%** ({summary['attempts']} attempts)",
        f"- per attempt: {summary['mean_tool_calls']} tool calls, {summary['mean_tool_errors']} tool errors, "
        f"{summary['mean_model_requests']} model requests, {summary['mean_total_tokens']:,} tokens, {summary['mean_seconds']}s",
        "",
        "| category | pass rate | attempts |",
        "|---|---|---|",
    ]
    for name, item in summary["by_category"].items():
        lines.append(f"| {name} | {item['pass_rate']}% | {item['attempts']} |")
    lines += ["", "| task | pass rate | tool calls | failures |", "|---|---|---|---|"]
    for name, item in summary["by_task"].items():
        reasons = sorted({r.get("reason", "")[:80] for r in payload["records"] if r["id"] == name and not r.get("passed")})
        lines.append(f"| {name} | {item['pass_rate']}% | {item['mean_tool_calls']} | {'; '.join(reasons)} |")
    return "\n".join(lines) + "\n"


def compare(first: Path, second: Path) -> str:
    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    sa, sb = a["summary"], b["summary"]
    lines = [f"# {a['label']} → {b['label']}", "", "| measure | before | after | change |", "|---|---|---|---|"]
    for key, name in (("pass_rate", "pass rate %"), ("mean_tool_calls", "tool calls"), ("mean_tool_errors", "tool errors"),
                      ("mean_model_requests", "model requests"), ("mean_total_tokens", "tokens"), ("mean_seconds", "seconds")):
        lines.append(f"| {name} | {sa[key]} | {sb[key]} | {round(sb[key] - sa[key], 1):+} |")
    lines += ["", "| task | before | after |", "|---|---|---|"]
    for name in sorted(set(sa["by_task"]) | set(sb["by_task"])):
        before = sa["by_task"].get(name, {}).get("pass_rate")
        after = sb["by_task"].get(name, {}).get("pass_rate")
        if before != after:
            lines.append(f"| {name} | {before}% | {after}% |")
    smallest = min(sa["attempts"], sb["attempts"])
    lines += ["", f"Attempts compared: {sa['attempts']} and {sb['attempts']}. With {smallest} attempts, a difference of a few "
              "points in pass rate can be chance; repeat with --runs 3 or more before drawing conclusions."]
    return "\n".join(lines) + "\n"


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        if len(sys.argv) != 4:
            print("usage: run.py compare <before.json> <after.json>", file=sys.stderr)
            return 2
        print(compare(Path(sys.argv[2]), Path(sys.argv[3])))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="run tasks whose id or category contains this text (comma-separated for several)")
    parser.add_argument("--runs", type=int, default=1, help="attempts per task")
    parser.add_argument("--parallel", type=int, default=2, help="tasks running at the same time")
    parser.add_argument("--timeout", type=int, default=900, help="seconds allowed per attempt")
    parser.add_argument("--max-turns", type=int, default=30, help="model steps allowed per attempt")
    parser.add_argument("--label", default="", help="name for this run, used in the result file name")
    parser.add_argument("--out", default=str(ROOT / "evals" / "results"), help="folder for results")
    parser.add_argument("--keep", action="store_true", help="keep each task's workspace for inspection")
    parser.add_argument("--list", action="store_true", help="list the tasks and exit")
    args = parser.parse_args()

    wanted = [part.strip() for part in args.only.split(",") if part.strip()] or [""]
    chosen = [task for task in TASKS if any(part in task["id"] or part in task["category"] for part in wanted)]
    if args.list:
        for task in chosen:
            print(f"{task['id']:<32} {task['category']:<10} {task['prompt'][:70]}")
        return 0
    if not chosen:
        print("no task matches", file=sys.stderr)
        return 2
    model = os.environ.get("ANVIL_CODE_MODEL_OVERRIDE") or os.environ.get("OPENAI_MODEL") or "(configured default)"
    label = args.label or model.replace("/", "-")
    print(f"{len(chosen)} tasks x {args.runs} attempt(s), model {model}", flush=True)
    jobs = [(task, attempt) for attempt in range(1, args.runs + 1) for task in chosen]
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        records = list(pool.map(lambda job: run_task(job[0], job[1], args), jobs))
    payload = {
        "label": label, "model": model, "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "runs": args.runs, "summary": summarize(records), "records": records,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    result_path = out / f"{label}-{stamp}.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = result_path.with_suffix(".md")
    report_path.write_text(report(payload), encoding="utf-8")
    summary = payload["summary"]
    print(f"\npass rate {summary['pass_rate']}%  ·  {summary['mean_tool_calls']} tool calls  ·  "
          f"{summary['mean_tool_errors']} tool errors  ·  {summary['mean_total_tokens']:,} tokens  ·  {summary['mean_seconds']}s per attempt")
    print(f"results: {result_path}\nreport:  {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
