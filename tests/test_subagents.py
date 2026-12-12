"""Child agents started by the Task tool."""
from __future__ import annotations

import json
import threading
import time
from unittest.mock import patch
from anvil_code import app
from anvil_code.tool_execution import tool_call_execution_groups


def test_read_only_sub_agents_run_side_by_side():
    tool_map = {"Task": {"concurrent_safe": False}, "Read": {"concurrent_safe": True}, "Edit": {"concurrent_safe": False}}
    calls = [
        {"name": "Task", "args": json.dumps({"agent": "explore", "task": "a"})},
        {"name": "Task", "args": json.dumps({"agent": "explore", "task": "b"})},
        {"name": "Read", "args": "{}"},
        {"name": "Task", "args": json.dumps({"agent": "build", "task": "c"})},
        {"name": "Edit", "args": "{}"},
    ]
    groups = tool_call_execution_groups(calls, tool_map, app.tool_runner.task_call_is_read_only)
    assert [(group["mode"], len(group["calls"])) for group in groups] == [("parallel", 3), ("serial", 1), ("serial", 1)]
    # Without the per-call rule every Task stays serial, as before.
    plain = tool_call_execution_groups(calls, tool_map)
    assert [group["mode"] for group in plain][:2] == ["serial", "serial"]


def test_two_explore_tasks_actually_overlap(runtime):
    active = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow_task(inp):
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        time.sleep(0.3)
        with lock:
            active["now"] -= 1
        return "done"

    calls = [
        {"id": "t1", "name": "Task", "args": json.dumps({"agent": "explore", "task": "a"})},
        {"id": "t2", "name": "Task", "args": json.dumps({"agent": "explore", "task": "b"})},
    ]
    with patch.dict(app.tool_table.TOOL_MAP["Task"], {"fn": slow_task}):
        results = app.tool_runner.run_tools_with_parallelism(calls)
    assert active["peak"] == 2
    assert len(results) == 2
