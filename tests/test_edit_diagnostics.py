

import tempfile
import unittest
from anvil_code import app
from anvil_code.diagnostics import format_diagnostics
from anvil_code.file_utils import format_directory_listing, format_text_line_window
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class EditDiagnosticsTests(unittest.TestCase):


    def test_read_directory_listing_uses_packaged_formatter(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            (root / "folder").mkdir()
            (root / "omega.txt").write_text("o", encoding="utf-8")
            (root / "alpha.txt").write_text("a", encoding="utf-8")

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(root),
                    "offset": 1,
                    "limit": 2,
                    "__session_id": "directory-read-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            expected = format_directory_listing(list(root.iterdir()), 0, 2)
            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn(expected, result)
            self.assertIn("folder/", result)
            self.assertIn("... (1개 항목 더 있음)", result)

    def test_read_text_file_uses_packaged_line_window_formatter(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "sample.txt"
            content = "alpha\nbeta\ngamma\n"
            target.write_text(content, encoding="utf-8")

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "offset": 2,
                    "limit": 2,
                    "__session_id": "text-read-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            expected = format_text_line_window(content, 1, 2)
            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn(expected, result)
            self.assertNotIn("1\talpha", result)


    def test_config_diagnostics_are_grouped_by_source_file(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            root = Path(runtime_dir)
            global_config = root / "global.jsonc"
            workspace_config = root / "workspace.jsonc"
            broken_config = root / "broken.jsonc"
            global_config.write_text('{"model": 123}', encoding="utf-8")
            workspace_config.write_text(
                '{"permissions": {"read": {"*.env": "never"}}}',
                encoding="utf-8",
            )
            broken_config.write_text('{"model": ', encoding="utf-8")

            with patch.object(app.config_store, "config_candidates", return_value=[global_config, broken_config]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[workspace_config]):
                config = app.config_store.load_config()

            diagnostics = config["configDiagnostics"]
            self.assertTrue(any(
                item["path"] == str(global_config)
                and item["type"] == "schema"
                and item["config_path"] == "model"
                and "model" in item["message"]
                for item in diagnostics
            ))
            self.assertTrue(any(
                item["path"] == str(workspace_config)
                and item["type"] == "schema"
                and item["config_path"] == "permissions.read.*.env"
                and "permissions.read.*.env" in item["message"]
                for item in diagnostics
            ))
            self.assertTrue(any(
                item["path"] == str(broken_config)
                and item["type"] == "parse"
                and item["config_path"] == "config"
                for item in diagnostics
            ))

    def test_write_surfaces_python_diagnostics_without_reverting_change(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "broken.py"
            patches = [
                patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"),
                patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"),
                patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"),
                patch.object(app.runtime_env, "CONFIG_PATH", runtime / "config.jsonc"),
                patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"),
            ]
            for item in patches:
                item.start()
            self.addCleanup(lambda: [item.stop() for item in reversed(patches)])

            result = app.file_tools.tool_write({
                "file_path": str(target),
                "content": "def broken(:\n    pass\n",
                "__session_id": "diagnostics-write-session",
                "__turn_id": "turn-diagnostics-write",
            })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn("Diagnostics:", result)
            self.assertIn("py_compile", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "def broken(:\n    pass\n")

    def test_diagnostics_format_helper(self):
        diagnostics = [
            {"severity": "error", "tool": "py_compile", "message": "SyntaxError"},
            {"tool": "eslint", "message": "semi"},
        ]

        self.assertEqual(app.file_tools.format_diagnostics([]), format_diagnostics([]))
        self.assertEqual(app.file_tools.format_diagnostics(diagnostics), format_diagnostics(diagnostics))
        self.assertIn("[info] eslint: semi", app.file_tools.format_diagnostics(diagnostics))

    def test_after_edit_diagnostics_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            target = workspace / "broken.py"
            config_dir = workspace / ".anvil-code"
            config_dir.mkdir()
            (config_dir / "config.jsonc").write_text(
                '{"diagnostics": {"afterEdit": "off"}}',
                encoding="utf-8",
            )
            target.write_text("ok = 1\n", encoding="utf-8")

            with pushd(workspace), \
                 patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"):
                result = app.file_tools.tool_edit({
                    "file_path": str(target),
                    "old_string": "ok = 1",
                    "new_string": "def broken(:",
                    "__session_id": "diagnostics-off-session",
                    "__turn_id": "turn-diagnostics-off",
                })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertNotIn("Diagnostics:", result)


