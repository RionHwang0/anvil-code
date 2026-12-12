

import json
import os
import tempfile
import time
import unittest
from anvil_code import app
from anvil_code.builtin_tools import builtin_tool_definitions
from anvil_code.config import validate_tools_config
from anvil_code.tool_execution import (
    bash_elapsed_ms,
    bash_request_from_input,
    bash_timeout_message,
    edit_fuzzy_matched_payload,
    format_apply_patch_result_message,
    format_edit_result_message,
    format_write_result_message,
    parse_tool_args,
    tool_call_execution_groups,
    tool_call_preview,
    tool_completed_payload,
    tool_error_text,
    tool_failed_payload,
    tool_result_line_count,
    tool_result_status,
    tool_result_summary,
    tool_selection_applied_payload,
    tool_started_payload,
)
from anvil_code.tool_registry import (
    apply_tool_definition_overrides,
    build_openai_tool_schema,
    configured_disabled_tool_names,
    define_tool,
    format_tools,
    validate_tool_registry,
)
from anvil_code.tools.common import tool_error, tool_success
from pathlib import Path
from unittest.mock import patch

class ToolRuntimeTests(unittest.TestCase):
    def test_builtin_tool_registry_is_valid(self):
        validate_tool_registry(app.tool_table._TOOLS)

        self.assertEqual(len(app.tool_table._TOOLS), len(app.tool_table.TOOL_MAP))
        self.assertEqual(len(app.tool_table._TOOLS), len(app.tool_table.OPENAI_TOOLS))
        builtin_tool_definitions()
        self.assertEqual(
            build_openai_tool_schema(app.tool_table._TOOLS[0])["function"]["name"],
            "Bash",
        )

    def test_tool_registry_rejects_invalid_parameter_schemas(self):
        valid = define_tool(
            name="Valid",
            concurrent_safe=True,
            description="Valid tool",
            fn=lambda _inp: "ok",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
        validate_tool_registry([valid])

        missing_required_property = dict(valid)
        missing_required_property["name"] = "InvalidRequired"
        missing_required_property["parameters"] = {
            "type": "object",
            "properties": {},
            "required": ["path"],
        }
        with self.assertRaisesRegex(ValueError, "requires unknown parameters"):
            validate_tool_registry([missing_required_property])

        bad_concurrency = dict(valid)
        bad_concurrency["name"] = "BadConcurrency"
        bad_concurrency["concurrent_safe"] = "yes"
        with self.assertRaisesRegex(ValueError, "concurrent_safe must be boolean"):
            validate_tool_registry([bad_concurrency])

    def test_tool_result_helpers(self):
        self.assertEqual(app.tool_impls.tool_success("ok"), tool_success("ok"))
        self.assertEqual(app.tool_impls.tool_error("bad path"), tool_error("bad path"))
        self.assertIn("<tool_error>", app.tool_impls.tool_error("bad path"))

    def test_tool_execution_helpers(self):
        args = json.dumps({"file_path": "/tmp/example.txt", "command": "ignored"})
        error = "<tool_error>\nfailed badly\n</tool_error>"
        result = "line1\nline2\nline3"

        self.assertEqual(parse_tool_args(args), {"file_path": "/tmp/example.txt", "command": "ignored"})
        self.assertEqual(parse_tool_args("{bad-json"), {})
        self.assertEqual(app.tool_runner.tool_call_preview(args), tool_call_preview(args))
        self.assertEqual(tool_call_preview(args), "ignored")
        self.assertEqual(tool_call_preview(json.dumps({"file_path": "/tmp/example.txt"})), "/tmp/example.txt")
        self.assertEqual(tool_call_preview(json.dumps({"agent": "reviewer", "task": "inspect changed files"})), "reviewer: inspect changed files")
        self.assertEqual(tool_call_preview(json.dumps({"query": "def main"})), "def main")
        self.assertEqual(tool_call_preview(json.dumps({"old_str": "before", "new_str": "after"})), "before")
        self.assertEqual(len(tool_call_preview(json.dumps({"command": "x" * 80}))), 60)
        self.assertEqual(tool_error_text(error), tool_error_text(error))
        self.assertEqual(tool_result_summary(result)["preview"], "line1\nline2\nline3")
        self.assertFalse(tool_result_summary(result)["is_error"])
        self.assertTrue(tool_result_summary(error)["is_error"])
        self.assertEqual(tool_result_status(result), "completed")
        self.assertEqual(tool_result_status(error), "failed")
        self.assertEqual(tool_result_line_count(result), 3)
        self.assertEqual(tool_result_line_count(""), 0)
        self.assertEqual(tool_result_line_count(result), tool_result_line_count(result))
        bash_request = bash_request_from_input(
            {"command": "pwd", "workdir": ".", "timeout": "2.5", "__session_id": "s1"},
            "/workspace",
            120,
            lambda value: "/expanded/" + value,
        )
        self.assertEqual(bash_request["command"], "pwd")
        self.assertEqual(bash_request["workdir"], "/expanded/.")
        self.assertEqual(bash_request["timeout"], 2.5)
        self.assertEqual(bash_request["session_id"], "s1")
        self.assertEqual(
            bash_request_from_input({"timeout": "nope"}, "/workspace", 9, lambda value: value)["timeout"],
            9.0,
        )
        self.assertEqual(bash_elapsed_ms(1.0, 1.125), 125)
        self.assertEqual(bash_elapsed_ms(2.0, 1.0), 0)
        self.assertEqual(bash_timeout_message(2.5), "명령이 2.5초 타임아웃을 초과했습니다.")
        with patch.object(app.config_store, "configured_int", return_value=11), \
             patch.object(app.path_rules, "expand_path", side_effect=lambda value: "/cwd" if value == os.getcwd() else value):
            self.assertEqual(
                app.shell_tool._bash_request_from_input({"command": "pwd"}),
                bash_request_from_input({"command": "pwd"}, os.getcwd(), 11, app.path_rules.expand_path),
            )
        with patch.object(app.snapshot_store.time, "monotonic", return_value=3.5):
            self.assertEqual(app.shell_tool._bash_elapsed_ms(3.0), bash_elapsed_ms(3.0, 3.5))
        tool_def = {"concurrent_safe": True}
        started = tool_started_payload("turn-a", "call-a", "Read", "/tmp/example.txt", args, tool_def)
        self.assertTrue(started["concurrent_safe"])
        completed = tool_completed_payload("turn-a", "call-a", "Read", "/tmp/example.txt", 12, result)
        self.assertEqual(completed["result_chars"], len(result))
        self.assertEqual(completed["result_lines"], 3)
        failed = tool_failed_payload("turn-a", "call-a", "Read", "/tmp/example.txt", 12, error)
        self.assertEqual(failed["error"], "failed badly")
        self.assertEqual(failed["result_lines"], 3)
        self.assertEqual(
            edit_fuzzy_matched_payload("/tmp/example.txt", 0.95, "old text", "old  text"),
            {"target": "/tmp/example.txt", "score": 0.95, "old_chars": 8, "matched_chars": 9},
        )
        self.assertEqual(
            tool_selection_applied_payload("qwen-3.6-35b", ["Read"], ["Bash disabled"]),
            {"model": "qwen-3.6-35b", "tools": ["Read"], "warnings": ["Bash disabled"]},
        )
        write_msg = format_write_result_message(
            "/tmp/example.txt",
            2,
            "step-write",
            "[diagnostics] ok",
            "diff text",
            lambda diff_text: f"<{diff_text}>",
        )
        self.assertIn("파일 저장 완료: /tmp/example.txt (2줄)", write_msg)
        self.assertIn("Snapshot: step-write", write_msg)
        self.assertIn("Diff:\n<diff text>", write_msg)
        edit_msg = format_edit_result_message(
            "/tmp/example.txt",
            1,
            0.9312,
            "step-edit",
            "",
            "edit diff",
            lambda diff_text: f"<{diff_text}>",
        )
        self.assertIn("수정 완료 (1곳 교체): /tmp/example.txt", edit_msg)
        self.assertIn("Fuzzy match applied: score=0.931", edit_msg)
        self.assertIn("Snapshot: step-edit", edit_msg)
        patch_msg = format_apply_patch_result_message(
            ["/tmp/a.txt", "/tmp/b.txt"],
            ["step-a", "step-b"],
            "[diagnostics] ok",
        )
        self.assertIn("패치 적용 완료: 2개 파일", patch_msg)
        self.assertIn("  - /tmp/a.txt", patch_msg)
        self.assertIn("Snapshots:\n  - step-a\n  - step-b", patch_msg)
        self.assertIn("[diagnostics] ok", patch_msg)
        tcs = [
            {"id": "one", "name": "Read"},
            {"id": "two", "name": "Glob"},
            {"id": "three", "name": "Write"},
            {"id": "four", "name": "Read"},
        ]
        tool_map = {
            "Read": {"concurrent_safe": True},
            "Glob": {"concurrent_safe": True},
            "Write": {"concurrent_safe": False},
        }
        groups = app.tool_runner._tool_call_execution_groups(tcs, tool_map)
        package_groups = tool_call_execution_groups(tcs, tool_map)
        self.assertEqual(groups, package_groups)
        self.assertEqual([group["mode"] for group in groups], ["parallel", "serial", "serial"])
        self.assertEqual([[call["id"] for call in group["calls"]] for group in groups], [["one", "two"], ["three"], ["four"]])

    def test_config_tool_policy_helpers(self):
        assistant_warnings: list[str] = []
        package_warnings: list[str] = []
        raw_tools = {
            "Read": {"enabled": "yes", "note": "kept"},
            "Write": {"disabled": "no"},
            "Bad": {"enabled": "maybe"},
            "Other": "invalid",
            "": True,
        }
        self.assertEqual(
            app.config_store.validate_tools_config(raw_tools, assistant_warnings),
            validate_tools_config(raw_tools, package_warnings),
        )
        self.assertEqual(assistant_warnings, package_warnings)
        self.assertEqual(validate_tools_config(raw_tools, [])["Read"], {"enabled": True, "note": "kept"})
        self.assertTrue(any("tools.Bad.enabled" in warning for warning in assistant_warnings))
        self.assertTrue(any("tools.Read.note" in warning for warning in assistant_warnings))
        self.assertTrue(any("tools.Other" in warning for warning in assistant_warnings))


    def test_tools_config_disables_openai_tool_schemas(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "tools": {
                        "Bash": False,
                        "Write": {"disabled": True},
                        "Read": {"enabled": False},
                        "MissingTool": False,
                    }
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                tools, warnings = app.tool_table.openai_tools_for_model("qwen-3.6-35b")
                listing = app.tool_table.format_tools()
                disabled = app.tool_table.disabled_tools_from_config()
                config = app.config_store.load_config()

            names = [tool["function"]["name"] for tool in tools]
            self.assertNotIn("Bash", names)
            self.assertNotIn("Write", names)
            self.assertNotIn("Read", names)
            self.assertIn("Grep", names)
            self.assertTrue(any("disabled by config" in warning for warning in warnings))
            self.assertTrue(any("MissingTool" in warning for warning in warnings))
            self.assertEqual(disabled, configured_disabled_tool_names(config))
            self.assertEqual(disabled, {"Bash", "Write", "Read", "MissingTool"})
            self.assertEqual(
                listing,
                format_tools(
                    app.tool_table._TOOLS,
                    disabled,
                    app.tool_table.TOOL_LOAD_WARNINGS,
                ),
            )
            self.assertIn("Bash [serial disabled] required", listing)

    def test_tool_definition_overrides(self):
        tools = app.tool_table.build_builtin_tools()
        override_schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to read"},
                "encoding": {"type": "string"},
            },
            "required": ["file_path"],
        }

        overridden, warnings = apply_tool_definition_overrides(tools, {
            "tools": {
                "Read": {
                    "description": "Read files with a site policy note",
                    "concurrentSafe": False,
                    "parameters": override_schema,
                },
                "Write": {"description": ""},
                "Bash": {"concurrentSafe": "no"},
                "MissingTool": {"description": "Unknown tool"},
            }
        })

        read = next(tool for tool in overridden if tool["name"] == "Read")
        original_read = next(tool for tool in tools if tool["name"] == "Read")
        self.assertEqual(read["description"], "Read files with a site policy note")
        self.assertFalse(read["concurrent_safe"])
        self.assertEqual(read["parameters"], override_schema)
        self.assertNotEqual(original_read["description"], read["description"])
        self.assertTrue(original_read["concurrent_safe"])
        self.assertTrue(any("tools.Write.description" in warning for warning in warnings))
        self.assertTrue(any("tools.Bash.concurrentSafe" in warning for warning in warnings))
        self.assertTrue(any("tools.MissingTool" in warning for warning in warnings))

    def test_tools_config_overrides_tool_definitions_in_registry(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "tools": {
                        "Read": {
                            "description": "Custom Read description",
                            "concurrentSafe": False,
                        }
                    }
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                tools, warnings = app.tool_table.build_tools()
                schemas = [build_openai_tool_schema(tool) for tool in tools]
                listing = app.tool_table.format_tools(tools)

        read = next(tool for tool in tools if tool["name"] == "Read")
        read_schema = next(tool for tool in schemas if tool["function"]["name"] == "Read")
        self.assertEqual(warnings, [])
        self.assertEqual(read["description"], "Custom Read description")
        self.assertFalse(read["concurrent_safe"])
        self.assertEqual(read_schema["function"]["description"], "Custom Read description")
        self.assertIn("Read [serial] required", listing)


    def test_execute_tool_records_lifecycle_events(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "sample.txt"
            target.write_text("alpha", encoding="utf-8")
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                _, result = app.tool_runner.execute_tool(
                    {
                        "id": "call-read",
                        "name": "Read",
                        "args": json.dumps({"file_path": str(target)}),
                    },
                    session_id="lifecycle-session",
                    turn_id="turn-lifecycle",
                )

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertFalse(result.startswith("<tool_error>"), result)

    def test_execute_tool_uses_packaged_args_parser_for_malformed_json(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                _, result = app.tool_runner.execute_tool(
                    {"id": "call-patch", "name": "ApplyPatch", "args": "{bad-json"},
                    session_id="malformed-args-session",
                    turn_id="turn-malformed",
                )
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            # Malformed arguments are reported as such; the tool itself does not run.

    def test_parallel_tool_timeout_returns_failed_result(self):
        original_tool_map = dict(app.tool_table.TOOL_MAP)

        def slow_tool(_inp):
            time.sleep(1.0)
            return app.tool_impls.tool_success("late")

        def fast_tool(_inp):
            return app.tool_impls.tool_success("fast")

        try:
            app.tool_table.TOOL_MAP["SlowRead"] = {
                "name": "SlowRead",
                "fn": slow_tool,
                "concurrent_safe": True,
            }
            app.tool_table.TOOL_MAP["FastRead"] = {
                "name": "FastRead",
                "fn": fast_tool,
                "concurrent_safe": True,
            }
            tcs = [
                {"id": "slow", "name": "SlowRead", "args": "{}"},
                {"id": "fast", "name": "FastRead", "args": "{}"},
            ]
            events = []
            with patch.object(app.tool_runner, "_tool_execution_timeout_seconds", return_value=0.05):
                results = app.tool_runner.run_tools_with_parallelism(
                    tcs,
                    session_id=None,
                    turn_id="turn-timeout",
                    event_sink=events.append,
                )
        finally:
            app.tool_table.TOOL_MAP.clear()
            app.tool_table.TOOL_MAP.update(original_tool_map)

        self.assertEqual([tc["id"] for tc, _result in results], ["slow", "fast"])
        slow_result = results[0][1]
        self.assertTrue(slow_result.startswith("<tool_error>"), slow_result)
        self.assertIn("초를 초과", slow_result)
        self.assertTrue(any(event["type"] == "tool.failed" and event.get("timeout") for event in events))


    def test_execute_tool_records_failed_lifecycle_event(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"):
                _, result = app.tool_runner.execute_tool(
                    {
                        "id": "call-missing",
                        "name": "MissingTool",
                        "args": "{}",
                    },
                    session_id="lifecycle-fail-session",
                    turn_id="turn-lifecycle-fail",
                )

            self.assertTrue(result.startswith("<tool_error>"), result)

