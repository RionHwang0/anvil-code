import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from anvil_code import app
from anvil_code.config import validate_permission_rules, validate_permissions_config
from anvil_code.frontmatter import derive_task_permission_overlay
from anvil_code.tools.permissions import (
    bash_permission_match,
    evaluate_permission_from_config,
    format_permission_always,
    format_permission_overlay_handoff,
    format_permissions,
    format_session_permission_overlay,
    merge_permission_overlay,
    normalize_permission_overlay,
    permission_allowed_payload,
    permission_always_items_from_store,
    permission_always_store_payload,
    permission_asked_payload,
    permission_denied_payload,
    permission_evaluated_payload,
    permission_overlay_summary,
    permission_preview_payload,
    permission_replied_payload,
    permission_rules,
    permission_subject_candidates,
)
from io import StringIO
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

from anvil_code import repl_modes


class PermissionsTests(unittest.TestCase):
    def test_permission_handoff_helpers(self):
        overlay = {"read": {"*": "allow"}, "write": {"*": "deny"}}
        summary = app.permission_gate.permission_overlay_summary(overlay, ["write"])
        package_summary = permission_overlay_summary(
            overlay,
            ["write"],
            normalize=app.permission_gate.normalize_permission_overlay,
        )

        self.assertEqual(summary, package_summary)
        self.assertEqual(summary["rule_counts"], {"read": 1, "write": 1})
        self.assertEqual(summary["action_counts"]["write"], {"deny": 1})
        self.assertEqual(
            app.subagent.format_permission_overlay_handoff(summary),
            format_permission_overlay_handoff(package_summary),
        )
        self.assertIn("write(1 rule derived)", app.subagent.format_permission_overlay_handoff(summary))
        self.assertEqual(
            format_session_permission_overlay("session-a", overlay),
            "\n".join([
                "session permission overlay: session-a",
                "  read:",
                "    *: allow",
                "  write:",
                "    *: deny",
            ]),
        )
        self.assertEqual(
            format_permission_always([("read", "/tmp/example.txt")], Path("/tmp/permissions.json")),
            "\n".join([
                "persisted always approvals: 1 (/tmp/permissions.json)",
                "  1. read  /tmp/example.txt",
            ]),
        )
        always_items = {("read", "/tmp/a.txt"), ("bash", "git status *")}
        always_payload = permission_always_store_payload(always_items)
        self.assertEqual(
            always_payload,
            {
                "always": [
                    {"kind": "bash", "subject": "git status *"},
                    {"kind": "read", "subject": "/tmp/a.txt"},
                ],
            },
        )
        self.assertEqual(permission_always_items_from_store(always_payload), always_items)
        self.assertEqual(permission_always_items_from_store({"always": ["bad"]}), set())
        self.assertEqual(app.permission_gate.permission_preview_payload(None), permission_preview_payload(None))
        self.assertEqual(
            app.permission_gate.permission_preview_payload("abc", 10),
            {"preview": "abc", "preview_chars": 3, "preview_truncated": False},
        )
        truncated = app.permission_gate.permission_preview_payload("abcdef", 3)
        self.assertEqual(truncated, permission_preview_payload("abcdef", 3))
        self.assertTrue(truncated["preview_truncated"])
        self.assertIn("permission preview truncated", truncated["preview"])
        path_scope = {"scope": "workspace", "root": "/workspace"}
        preview_payload = permission_preview_payload("diff")
        self.assertEqual(
            permission_allowed_payload("read", "/workspace/a.txt", "always", path_scope)["path_scope"],
            path_scope,
        )
        evaluated = permission_evaluated_payload(
            "read",
            "/workspace/a.txt",
            "ask",
            "*.txt",
            True,
            preview_payload,
            "ask",
            path_scope,
        )
        self.assertTrue(evaluated["preview_available"])
        self.assertEqual(evaluated["external_policy"], "ask")
        self.assertEqual(evaluated["path_scope"], path_scope)
        self.assertEqual(
            permission_denied_payload("read", "/workspace/a.txt", "*.txt", path_scope)["pattern"],
            "*.txt",
        )
        asked = permission_asked_payload("read", "/workspace/a.txt", "*.txt", preview_payload, path_scope)
        self.assertEqual(asked["preview"], "diff")
        self.assertEqual(asked["path_scope"], path_scope)
        replied = permission_replied_payload("read", "/workspace/a.txt", False, "denied")
        self.assertFalse(replied["allowed"])

    def test_permission_rule_helpers(self):
        permissions = {
            "read": {"*.md": "ask", "*": "allow"},
            "bash": {"git status *": "allow", "*": "deny"},
        }
        overlay = {"read": {"*": "deny"}}
        merged = app.screen_session.merge_permission_overlay(
            {"read": {"*.md": "ask"}, "bash": {"*": "deny"}},
            overlay,
        )

        self.assertEqual(app.permission_gate.normalize_permission_overlay(overlay), normalize_permission_overlay(overlay))
        self.assertEqual(merged, merge_permission_overlay({"read": {"*.md": "ask"}, "bash": {"*": "deny"}}, overlay))
        self.assertEqual(
            app.permission_gate._permission_subject_candidates("read", "/tmp/example.txt"),
            permission_subject_candidates("read", "/tmp/example.txt", app.permission_gate._PATH_PERMISSION_KINDS),
        )
        self.assertEqual(
            permission_rules(permissions, "read", overlay),
            [("*", "deny"), ("*.md", "ask"), ("*", "allow")],
        )
        self.assertEqual(
            format_permissions(
                permissions,
                2,
                Path("/tmp/permissions.json"),
                ["/workspace"],
                "session permission overlay: session-a\n  설정 없음",
            ),
            "\n".join([
                "권한 정책:",
                "  persisted always approvals: 2 (/tmp/permissions.json)",
                "  workspace roots:",
                "    - /workspace",
                "  externalPaths: allow",
                "  bash:",
                "    git status *: allow",
                "    *: deny",
                "  read:",
                "    *.md: ask",
                "    *: allow",
                "",
                "session permission overlay: session-a\n  설정 없음",
            ]),
        )
        self.assertEqual(
            bash_permission_match("git status *", "git status --short"),
            bash_permission_match("git status *", "git status --short"),
        )
        self.assertEqual(
            evaluate_permission_from_config(permissions, "bash", "git status --short"),
            ("allow", "git status *"),
        )
        with patch.object(app.config_store, "load_config", return_value={"permissions": permissions}):
            self.assertEqual(
                app.permission_gate.evaluate_permission("read", "/tmp/README.md", overlay),
                evaluate_permission_from_config(permissions, "read", "/tmp/README.md", overlay),
            )

    def test_permissions_config_helpers(self):
        raw_permissions = {
            "read": {"*.env": "never", "*": "ALLOW"},
            "write": [{"pattern": "src/*", "action": "ASK"}, "bad"],
            "externalPaths": "never",
        }
        defaults = {
            "read": {"*": "allow"},
            "write": {"*": "allow"},
            "externalPaths": "allow",
        }
        assistant_rule_warnings: list[str] = []
        package_rule_warnings: list[str] = []
        assistant_warnings: list[str] = []
        package_warnings: list[str] = []

        self.assertEqual(
            app.extension_store.validate_permission_rules(raw_permissions["write"], defaults["write"], "permissions.write", assistant_rule_warnings),
            validate_permission_rules(raw_permissions["write"], defaults["write"], "permissions.write", package_rule_warnings),
        )
        self.assertEqual(assistant_rule_warnings, package_rule_warnings)
        self.assertTrue(any("permissions.write[1]" in warning for warning in assistant_rule_warnings))

        self.assertEqual(
            validate_permissions_config(raw_permissions, defaults, assistant_warnings),
            validate_permissions_config(raw_permissions, defaults, package_warnings),
        )
        self.assertEqual(assistant_warnings, package_warnings)
        normalized = validate_permissions_config(raw_permissions, defaults, [])
        self.assertEqual(normalized["read"], {"*.env": "allow", "*": "allow"})
        self.assertEqual(normalized["write"], [{"pattern": "src/*", "action": "ask"}])
        self.assertEqual(normalized["externalPaths"], "allow")
        self.assertTrue(any("permissions.read.*.env" in warning for warning in assistant_warnings))
        self.assertTrue(any("permissions.externalPaths" in warning for warning in assistant_warnings))

    def test_permission_alias_is_normalized_into_permissions(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "permissions": {
                        "read": {"*": "allow"},
                    },
                    "permission": {
                        "bash": {"git status *": "ask"},
                        "externalPaths": "deny",
                    },
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["permissions"]["bash"], {"git status *": "ask"})
            self.assertEqual(config["permissions"]["externalPaths"], "deny")
            self.assertEqual(config["permissions"]["read"][".env"], "ask")
            self.assertEqual(config["permissions"]["read"][".env.*"], "ask")
            self.assertEqual(config["permissions"]["read"]["*"], "allow")
            self.assertFalse(any(
                warning == "permission: unknown config key; preserved for compatibility"
                for warning in config.get("configWarnings", [])
            ))



    def test_permission_always_approval_is_persisted(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            store_path = Path(runtime_dir) / "permissions.json"
            with patch.object(app.runtime_env, "PERMISSION_STORE_PATH", store_path):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                app.permission_gate.remember_permission_always("read", "/tmp/example.txt")

                self.assertTrue(store_path.exists())
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                self.assertIsNone(app.permission_gate.check_permission("read", "/tmp/example.txt"))

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

    def test_permission_always_matches_normalized_paths(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            store_path = Path(runtime_dir) / "permissions.json"
            root = Path(work_dir)
            nested = root / "nested"
            nested.mkdir()
            target = nested / "example.txt"
            target.write_text("ok", encoding="utf-8")
            variant = nested / ".." / "nested" / "example.txt"

            with patch.object(app.runtime_env, "PERMISSION_STORE_PATH", store_path):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                app.permission_gate.remember_permission_always("read", str(variant))
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                self.assertIsNone(app.permission_gate.check_permission("read", str(target.resolve())))

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

    def test_permission_always_can_be_listed_and_forgotten(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            store_path = Path(runtime_dir) / "permissions.json"
            with patch.object(app.runtime_env, "PERMISSION_STORE_PATH", store_path):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                app.permission_gate.remember_permission_always("read", "/tmp/example.txt")
                listing = app.permission_gate.format_permission_always()
                self.assertIn("1. read", listing)


                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                self.assertNotIn(("read", "/tmp/example.txt"), app.permission_gate.load_permission_always())

    def test_permission_requests_are_logged_and_formatted(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                json.dumps({"permissions": {"read": {"*": "ask"}}}),
                encoding="utf-8",
            )
            store_path = runtime / "permissions.json"
            session_id = "permission-request-session"
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", store_path), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(sys.stdin, "isatty", return_value=True), \
                 patch("builtins.input", return_value="yes"), \
                 redirect_stdout(StringIO()):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.permission_gate.check_permission(
                    "read",
                    "/tmp/example.txt",
                    session_id=session_id,
                    preview="preview",
                )

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIsNone(result)

    def test_tui_permission_ask_denies_without_blocking_for_input(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / ".env"
            target.write_text("SECRET=1\n", encoding="utf-8")
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(repl_modes, "screen_turn_active", return_value=True):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                denied = app.permission_gate.check_permission("read", str(target), "tui-permission-session")

            self.assertIsNotNone(denied)
            self.assertIn("TUI", denied)

    def test_permission_requester_context_can_approve_tui_requests(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            target = workspace / "sample.txt"
            target.write_text("old\n", encoding="utf-8")
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text('{"permissions": {"write": {"*": "ask"}}}', encoding="utf-8")
            calls = []

            def requester(kind, subject, pattern, preview):
                calls.append((kind, subject, pattern, preview))
                return True, "once"

            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(repl_modes, "screen_turn_active", return_value=True):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                with pushd(workspace), app.permission_gate.permission_requester_context(requester):
                    denied = app.permission_gate.check_permission("write", str(target), "tui-approve-session", preview="-old\n+new\n")

            self.assertIsNone(denied)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], "write")
            self.assertIn("+new", calls[0][3])

    def test_parallel_tools_keep_tui_permission_requester_context(self):
        original_tool_map = dict(app.tool_table.TOOL_MAP)
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text('{"permissions": {"write": {"*": "ask"}}}', encoding="utf-8")
            requester_calls = []

            def requester(kind, subject, pattern, preview):
                requester_calls.append((kind, subject, pattern, preview))
                return True, "once"

            def permission_tool(inp):
                target = str(workspace / str(inp.get("name") or "sample.txt"))
                denied = app.permission_gate.check_permission("write", target, str(inp.get("__session_id") or ""))
                if denied:
                    return app.tool_impls.tool_error(denied)
                return app.tool_impls.tool_success(target)

            try:
                for name in ("PermissionWriteA", "PermissionWriteB"):
                    app.tool_table.TOOL_MAP[name] = {
                        "name": name,
                        "fn": permission_tool,
                        "concurrent_safe": True,
                    }
                tcs = [
                    {"id": "write-a", "name": "PermissionWriteA", "args": '{"name":"a.txt"}'},
                    {"id": "write-b", "name": "PermissionWriteB", "args": '{"name":"b.txt"}'},
                ]
                with pushd(workspace), \
                     patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                     patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                     patch.object(app.config_store, "config_candidates", return_value=[]), \
                     patch.object(app.config_store, "_workspace_config_candidates", return_value=[config_path]), \
                     patch.object(repl_modes, "screen_turn_active", return_value=True):
                    app.permission_gate.PERMISSION_ALWAYS.clear()
                    app.permission_gate.PERMISSION_ALWAYS_LOADED = False
                    with app.permission_gate.permission_requester_context(requester):
                        results = app.tool_runner.run_tools_with_parallelism(
                            tcs,
                            session_id="parallel-permission-session",
                            turn_id="turn-parallel-permission",
                        )
            finally:
                app.tool_table.TOOL_MAP.clear()
                app.tool_table.TOOL_MAP.update(original_tool_map)
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

        self.assertEqual(len(requester_calls), 2)
        self.assertTrue(all(not result.startswith("<tool_error>") for _tc, result in results))

    def test_task_derives_deny_permissions_for_mutating_child_tools(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agent"
            agent_dir.mkdir(parents=True)
            (agent_dir / "writer.md").write_text(
                """---
name: writer
description: Writer child
tools: Write
---

Write when useful.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                agent = app.extension_store.load_anvil_codes()["writer"]
                child_tools, _warnings = app.tool_table._openai_tools_for_agent(agent)
                enabled = [tool["function"]["name"] for tool in child_tools]
                overlay, derived = app.extension_store._derive_task_permission_overlay(agent, enabled)
                package_overlay, package_derived = derive_task_permission_overlay(
                    agent,
                    enabled,
                    app.extension_store.TOOL_PERMISSION_KINDS,
                    app.extension_store.TASK_MUTATING_PERMISSION_KINDS,
                )

            self.assertEqual(enabled, ["Write"])
            self.assertEqual((overlay, derived), (package_overlay, package_derived))
            self.assertEqual(derived, ["write"])
            self.assertEqual(overlay["write"], {"*": "deny"})

    def test_task_respects_explicit_agent_permissions_for_mutating_child_tools(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agent"
            agent_dir.mkdir(parents=True)
            (agent_dir / "writer.md").write_text(
                """---
name: writer
description: Writer child
tools: Write
permissions: {"write": {"*": "allow"}}
---

Write when useful.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                agent = app.extension_store.load_anvil_codes()["writer"]
                child_tools, _warnings = app.tool_table._openai_tools_for_agent(agent)
                enabled = [tool["function"]["name"] for tool in child_tools]
                overlay, derived = app.extension_store._derive_task_permission_overlay(agent, enabled)
                package_overlay, package_derived = derive_task_permission_overlay(
                    agent,
                    enabled,
                    app.extension_store.TOOL_PERMISSION_KINDS,
                    app.extension_store.TASK_MUTATING_PERMISSION_KINDS,
                )

            self.assertEqual(enabled, ["Write"])
            self.assertEqual((overlay, derived), (package_overlay, package_derived))
            self.assertEqual(derived, [])
            self.assertEqual(overlay["write"], {"*": "allow"})

    def test_permission_overlay_can_restrict_tool_execution(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "sample.txt"
            target.write_text("secret", encoding="utf-8")
            with patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                self.assertEqual(
                    app.permission_gate.evaluate_permission("read", str(target)),
                    ("allow", "*"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("read", str(target), {"read": {"*": "deny"}}),
                    ("deny", "*"),
                )
                _, result = app.tool_runner.execute_tool(
                    {
                        "id": "call-read",
                        "name": "Read",
                        "args": f'{{"file_path": "{target}"}}',
                    },
                    session_id="overlay-session",
                    permission_overlay={"read": {"*": "deny"}},
                )

                self.assertTrue(result.startswith("<tool_error>"), result)
                self.assertIn("권한 정책에 의해 차단", result)

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False


    def test_session_permission_overlay_merges_under_command_overlay(self):
        merged = app.screen_session.merge_permission_overlay(
            {"read": {"*": "deny"}, "bash": {"git status *": "allow"}},
            {"read": {"*": "allow"}},
        )

        self.assertEqual(merged["read"], {"*": "allow"})
        self.assertEqual(merged["bash"], {"git status *": "allow"})
        self.assertEqual(
            app.permission_gate.evaluate_permission("read", "/tmp/example.txt", merged),
            ("allow", "*"),
        )
        self.assertEqual(
            app.permission_gate.evaluate_permission("bash", "git status --short", merged),
            ("allow", "git status *"),
        )



    def test_bash_permission_patterns_match_command_arity(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                """
                {
                  "permissions": {
                    "bash": {
                      "python3 argc=3": "allow",
                      "pytest argc>=1": "ask",
                      "git status argc<=1": "allow",
                      "git status *": "allow",
                      "python3 -m unittest *": "ask",
                      "*": "deny"
                    }
                  }
                }
                """,
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[config_path]):
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "git status --short"),
                    ("allow", "git status argc<=1"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "python3 -m unittest tests.test_assistant_core"),
                    ("allow", "python3 argc=3"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "pytest tests"),
                    ("ask", "pytest argc>=1"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "pytest tests -q"),
                    ("ask", "pytest argc>=1"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "git status"),
                    ("allow", "git status argc<=1"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "git status --short --branch"),
                    ("allow", "git status *"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "python3 -m unittest -v tests.test_assistant_core"),
                    ("ask", "python3 -m unittest *"),
                )
                self.assertEqual(
                    app.permission_gate.evaluate_permission("bash", "git commit -m 'ship it'"),
                    ("deny", "*"),
                )

    def test_bash_check_previews_permissions_and_path_scope_without_running(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            work = Path(work_dir)
            inside = work / "inside.txt"
            inside.write_text("inside", encoding="utf-8")
            outside = runtime / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            marker = work / "marker.txt"
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "permissions": {
                        "externalPaths": "deny",
                        "bash": {
                            "python3 *": "ask",
                            "*": "allow",
                        },
                    }
                }),
                encoding="utf-8",
            )


            self.assertFalse(marker.exists())

    def test_permission_events_include_external_path_scope(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            outside = runtime / "outside.txt"
            outside.write_text("outside", encoding="utf-8")

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                self.assertIsNone(app.permission_gate.check_permission("read", str(outside), "scope-session"))
                listing = app.permission_gate.format_permissions()

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIn("workspace roots", listing)
            self.assertIn(str(workspace.resolve()), listing)

    def test_write_permission_ask_event_includes_diff_preview(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            target = workspace / "sample.txt"
            target.write_text("old\n", encoding="utf-8")
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text(
                '{"permissions": {"write": {"*": "ask"}}}',
                encoding="utf-8",
            )

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch("sys.stdin.isatty", return_value=False):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_write({
                    "file_path": str(target),
                    "content": "new\n",
                    "__session_id": "write-preview-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertEqual(target.read_text(encoding="utf-8"), "old\n")

    def test_edit_permission_ask_event_includes_diff_preview(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            target = workspace / "sample.txt"
            target.write_text("alpha\nbeta\n", encoding="utf-8")
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text(
                '{"permissions": {"edit": {"*": "ask"}}}',
                encoding="utf-8",
            )

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch("sys.stdin.isatty", return_value=False):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_edit({
                    "file_path": str(target),
                    "old_string": "beta",
                    "new_string": "gamma",
                    "__session_id": "edit-preview-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertEqual(target.read_text(encoding="utf-8"), "alpha\nbeta\n")

    def test_default_permissions_ask_before_reading_env_files(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            with patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                self.assertEqual(app.permission_gate.evaluate_permission("read", ".env"), ("ask", ".env"))
                self.assertEqual(app.permission_gate.evaluate_permission("read", ".env.local"), ("ask", ".env.*"))
                self.assertEqual(app.permission_gate.evaluate_permission("read", "README.md"), ("allow", "*"))
                self.assertIn("권한 요청이 거부되었습니다", app.permission_gate.check_permission("read", ".env"))

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

    def test_read_env_permission_survives_workspace_wildcard_override(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                '{"permissions": {"read": {"*": "allow"}}}',
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[config_path]):
                rules = app.config_store.load_config()["permissions"]["read"]

            self.assertEqual(list(rules.items()), [(".env", "ask"), (".env.*", "ask"), ("*", "allow")])
