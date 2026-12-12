

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from anvil_code import app
from anvil_code.path_utils import (
    expand_path,
    path_permission_scope,
    suggest_path_under_cwd,
    workspace_roots,
)
from anvil_code.tool_registry import format_tools
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class CoreTests(unittest.TestCase):
    def test_format_tools_lists_registry_metadata(self):
        output = app.tool_table.format_tools()
        packaged = format_tools(
            app.tool_table._TOOLS,
            app.tool_table.disabled_tools_from_config(),
            app.tool_table.TOOL_LOAD_WARNINGS,
        )

        self.assertEqual(output, packaged)
        self.assertIn("등록된 도구: 14개", output)
        self.assertIn("ApplyPatch [serial] required: patch", output)
        self.assertIn("Read [parallel] required: file_path", output)











    def test_verify_script_json_gate_checks_expected_fields(self):
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_anvil_code.py"
        spec = importlib.util.spec_from_file_location("verify_anvil_code_test_json_gate", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        completed = subprocess.CompletedProcess(
            args=["fake"],
            returncode=0,
            stdout=json.dumps({"command": "provider-recover", "supported": False}),
            stderr="",
        )
        with patch.object(module, "run_command", return_value=completed):
            with self.assertRaisesRegex(SystemExit, "expected supported=True"):
                module.require_json_ok(["fake"], {"supported": True})

        preview_completed = subprocess.CompletedProcess(
            args=["fake-preview"],
            returncode=0,
            stdout=json.dumps({"command": "status", "welcome": "Anvil Code"}),
            stderr="",
        )
        with patch.object(module, "run_command", return_value=preview_completed):
            payload = module.require_json_ok(
                ["fake-preview"],
                {"command": "status"},
                contains={"welcome": ["Anvil Code"]},
            )
        self.assertEqual(payload["command"], "status")

        with patch.object(module, "run_command", return_value=preview_completed):
            with self.assertRaisesRegex(SystemExit, "expected welcome to contain"):
                module.require_json_ok(
                    ["fake-preview"],
                    {"command": "status"},
                    contains={"welcome": [".anvil-code"]},
                )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "clean.py").write_text("value = 1\n", encoding="utf-8")
            (root / ".env.local").write_text("OPENAI_API_KEY=sk-" + "a" * 30 + "\n", encoding="utf-8")
            with patch.object(module, "ROOT", root):
                module.require_no_secrets()
                (root / "leak.py").write_text("key = 'sk-" + "b" * 30 + "'\n", encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "leak.py:1"):
                    module.require_no_secrets()

    def test_verify_script_live_path_uses_interactive_subprocess(self):
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_anvil_code.py"
        spec = importlib.util.spec_from_file_location("verify_anvil_code_test", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        with patch.object(module, "run_command") as run_command, \
             patch.object(module, "require_json_ok", return_value={"ok": True}), \
             patch.object(module, "require_no_secrets"), \
             patch.object(module.getpass, "getpass", return_value="live-test-key"):
            exit_code = module.main(["--skip-tests", "--live", "--model", "qwen-3.6-35b"])

        self.assertEqual(exit_code, 0)
        live_call = run_command.call_args_list[-1]
        self.assertIn("--model-smoke", live_call.args[0])
        self.assertIn("assistant.py", live_call.args[0])
        self.assertIn("--api-key-stdin", live_call.args[0])
        self.assertEqual(live_call.kwargs, {"capture_output": False, "input_text": "live-test-key\n"})

    def test_verify_script_live_path_rejects_empty_api_key(self):
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_anvil_code.py"
        spec = importlib.util.spec_from_file_location("verify_anvil_code_test_empty_key", script_path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)

        with patch.object(module, "run_command") as run_command, \
             patch.object(module, "require_json_ok", return_value={"ok": True}), \
             patch.object(module, "require_no_secrets"), \
             patch.object(module.getpass, "getpass", return_value="  "):
            with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY is required"):
                module.main(["--skip-tests", "--live"])

        live_calls = [
            call for call in run_command.call_args_list
            if "--model-smoke" in call.args[0]
        ]
        self.assertEqual(live_calls, [])

    def test_path_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            work = Path(work_dir)
            target = work / "sibling" / "note.txt"
            target.parent.mkdir()
            target.write_text("note", encoding="utf-8")
            additional = runtime / "additional"
            additional.mkdir()

            with pushd(work), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                actual_cwd = Path(os.getcwd())
                actual_target = actual_cwd / "sibling" / "note.txt"
                actual_target.parent.mkdir(exist_ok=True)
                actual_target.write_text("note", encoding="utf-8")
                requested_sibling_path = actual_cwd.parent / "sibling" / "note.txt"
                self.assertEqual(app.path_rules.expand_path("src/../README.md", str(actual_cwd)), expand_path("src/../README.md", str(actual_cwd)))
                roots = app.path_rules._workspace_roots()
                package_roots = workspace_roots(str(actual_cwd), [])
                self.assertEqual(roots, package_roots)
                inside_scope = app.path_rules._path_permission_scope(str(target))
                package_inside_scope = path_permission_scope(str(target), roots)
                outside_scope = path_permission_scope(str(additional / "outside.txt"), roots)
                suggestion = app.path_rules.suggest_path_under_cwd(str(requested_sibling_path))
                package_suggestion = suggest_path_under_cwd(str(requested_sibling_path), str(actual_cwd))

            self.assertEqual(inside_scope, package_inside_scope)
            self.assertEqual(inside_scope["scope"], "workspace")
            self.assertEqual(outside_scope["scope"], "external")
            self.assertEqual(suggestion, package_suggestion)
            self.assertEqual(suggestion, str(actual_target))
