

import json
import os
import tempfile
import unittest
from anvil_code import app
from anvil_code.config import (
    apply_bool_rules,
    apply_enum_rules,
    apply_int_rules,
    coerce_config_bool,
    coerce_config_int,
    config_bool_at_path,
    config_get,
    config_set,
    config_string_equals_at_path,
    load_config_from_sources,
    merge_config,
    merge_instruction_values,
    merge_permission_rules,
    read_jsonc_with_error,
    strip_jsonc,
    warning_config_path,
)
from anvil_code.prompt_sections import format_config_instruction_prompt_section
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class ConfigTests(unittest.TestCase):
    def test_config_jsonc_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            path = Path(runtime_dir) / "config.jsonc"
            path.write_text(
                """
                {
                  // comments are ignored
                  "model": "qwen-3.6-35b",
                  "url": "https://example.com//kept",
                  "items": [1, 2,],
                }
                """,
                encoding="utf-8",
            )

            self.assertEqual(app.snapshot_store.strip_jsonc(path.read_text(encoding="utf-8")), strip_jsonc(path.read_text(encoding="utf-8")))
            self.assertEqual(app.config_store.read_jsonc_with_error(path), read_jsonc_with_error(path))

            broken = Path(runtime_dir) / "broken.jsonc"
            broken.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(
                app.config_store.read_jsonc_with_error(broken),
                ({}, "top-level JSON value must be an object"),
            )

    def test_config_coercion_helpers(self):
        for value, expected in [
            (True, True),
            (False, False),
            ("true", True),
            ("YES", True),
            ("off", False),
            ("maybe", None),
            (1, None),
        ]:
            self.assertEqual(app.extension_store.coerce_config_bool(value), expected)
            self.assertEqual(app.extension_store.coerce_config_bool(value), coerce_config_bool(value))

        for value, minimum, expected in [
            ("3", 1, 3),
            (3, 1, 3),
            ("0", 1, None),
            (True, 1, None),
            ("not-int", 1, None),
        ]:
            self.assertEqual(coerce_config_int(value, minimum), expected)
            self.assertEqual(coerce_config_int(value, minimum), coerce_config_int(value, minimum))

        config = {
            "events": {"enabled": "off"},
            "snapshots": {"enabled": "YES"},
            "diagnostics": {"afterEdit": "AUTO", "afterRead": "off"},
            "formatters": {"autoDiscover": "false"},
            "nested": {"bad": "maybe"},
        }
        self.assertFalse(config_bool_at_path(config, ["events", "enabled"], True))
        self.assertTrue(config_bool_at_path(config, ["snapshots", "enabled"], False))
        self.assertTrue(config_bool_at_path(config, ["nested", "bad"], True))
        self.assertFalse(config_bool_at_path(config, ["missing", "enabled"], False))
        self.assertTrue(config_string_equals_at_path(config, ["diagnostics", "afterEdit"], "auto", "auto"))

        with patch.object(app.config_store, "load_config", return_value=config):
            self.assertEqual(
                app.config_store.configured_bool(["events", "enabled"], True),
                config_bool_at_path(config, ["events", "enabled"], True),
            )
            self.assertEqual(
                app.config_store.configured_bool(["missing", "enabled"], False),
                config_bool_at_path(config, ["missing", "enabled"], False),
            )
            self.assertTrue(app.snapshot_store.diagnostic_after_edit_enabled())

    def test_config_rule_helpers(self):
        config = {
            "provider": {"maxAttempts": "0"},
            "events": {"enabled": "maybe"},
            "diagnostics": {"afterEdit": "invalid"},
        }
        defaults = app.config_store._default_config()
        assistant_warnings: list[str] = []
        package_warnings: list[str] = []

        self.assertIsNone(config_get(config, ["missing", "value"]))
        self.assertIsNone(config_get(config, ["missing", "value"]))
        config_set(config, ["nested", "other"], "also-kept")
        self.assertEqual(config["nested"]["other"], "also-kept")

        apply_int_rules(config, defaults, app.config_store._CONFIG_INT_RULES, assistant_warnings)
        apply_bool_rules(config, defaults, app.config_store._CONFIG_BOOL_RULES, assistant_warnings)
        apply_enum_rules(config, defaults, app.config_store._CONFIG_ENUM_RULES, assistant_warnings, root_key="diagnostics")

        package_config = {
            "provider": {"maxAttempts": "0"},
            "events": {"enabled": "maybe"},
            "diagnostics": {"afterEdit": "invalid"},
        }
        apply_int_rules(package_config, defaults, app.config_store._CONFIG_INT_RULES, package_warnings)
        apply_bool_rules(package_config, defaults, app.config_store._CONFIG_BOOL_RULES, package_warnings)
        apply_enum_rules(package_config, defaults, app.config_store._CONFIG_ENUM_RULES, package_warnings, root_key="diagnostics")

        self.assertEqual(config["provider"]["maxAttempts"], defaults["provider"]["maxAttempts"])
        self.assertEqual(config["events"]["enabled"], defaults["events"]["enabled"])
        self.assertEqual(config["diagnostics"]["afterEdit"], defaults["diagnostics"]["afterEdit"])
        self.assertEqual(assistant_warnings, package_warnings)
        self.assertTrue(any("provider.maxAttempts" in warning for warning in assistant_warnings))
        self.assertTrue(any("events.enabled" in warning for warning in assistant_warnings))
        self.assertTrue(any("diagnostics.afterEdit: expected off or auto; using auto" in warning for warning in assistant_warnings))


    def test_config_source_loading_helpers(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            global_config = runtime / "global.jsonc"
            workspace_config = runtime / "workspace.jsonc"
            broken_config = runtime / "broken.jsonc"
            global_config.write_text(
                """
                {
                  "model": "${MODEL_NAME}",
                  "additionalWorkingDirectories": ["global-dir"],
                  "instructions": "global instruction",
                  "permissions": {"read": {"*": "allow"}},
                  "provider": {"contextWindows": {"internal": 200000}}
                }
                """,
                encoding="utf-8",
            )
            workspace_config.write_text(
                """
                {
                  "additionalWorkingDirectories": ["workspace-dir", "global-dir"],
                  "instructions": ["workspace instruction"],
                  "permissions": {"read": {"*": "deny"}},
                  "tools": {"Read": {"enabled": true}}
                }
                """,
                encoding="utf-8",
            )
            broken_config.write_text("[1, 2, 3]", encoding="utf-8")

            self.assertEqual(
                merge_permission_rules("read", {".env": "ask", ".env.*": "ask", "*": "allow"}, {"*": "deny"}),
                merge_permission_rules("read", {".env": "ask", ".env.*": "ask", "*": "allow"}, {"*": "deny"}),
            )
            self.assertEqual(
                merge_instruction_values("a", ["b"]),
                merge_instruction_values("a", ["b"]),
            )
            self.assertEqual(
                merge_config({"instructions": "a"}, {"instructions": ["b"]}),
                merge_config({"instructions": "a"}, {"instructions": ["b"]}),
            )
            self.assertEqual(warning_config_path("provider.contextWindows: bad"), warning_config_path("provider.contextWindows: bad"))

            default_config = app.config_store._default_config()
            with patch.dict(os.environ, {"MODEL_NAME": "qwen-3.6-35b"}, clear=True):

                loaded = load_config_from_sources(
                    default_config,
                    [global_config, broken_config],
                    [workspace_config],
                    app.config_store.validate_config,
                )

            self.assertEqual(loaded["model"], "qwen-3.6-35b")
            self.assertEqual(loaded["additionalWorkingDirectories"], ["global-dir", "workspace-dir"])
            self.assertEqual(loaded["instructions"], ["global instruction", "workspace instruction"])
            self.assertEqual(list(loaded["permissions"]["read"].items()), [(".env", "ask"), (".env.*", "ask"), ("*", "deny")])
            self.assertEqual(loaded["provider"]["contextWindows"], {"internal": 200000})
            self.assertTrue(any(source.get("scope") == "workspace" for source in loaded["configSources"]))
            self.assertTrue(any(diagnostic.get("type") == "parse" for diagnostic in loaded["configDiagnostics"]))

    def test_config_instructions_are_added_to_system_prompt(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "instructions": [
                        "Prefer repository-local helpers.",
                        {
                            "title": "Runbook",
                            "content": "Check tests before reporting completion.",
                        },
                        {
                            "path": "docs/runbook.md",
                            "description": "Detailed local runbook",
                        },
                    ]
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                prompt = app.prompt_build.build_system_prompt([], "qwen-3.6-35b")
                section = app.prompt_build.format_config_instruction_section()
                instruction_lines = app.prompt_build.format_config_instruction_lines(
                    app.config_store.load_config().get("instructions"),
                    prefix=" - ",
                )

            self.assertIn("# Config Instructions", prompt)
            self.assertIn("Prefer repository-local helpers.", prompt)
            self.assertIn("Runbook: Check tests before reporting completion.", prompt)
            self.assertIn("docs/runbook.md", prompt)
            self.assertIn("Detailed local runbook", prompt)
            self.assertEqual(
                section,
                format_config_instruction_prompt_section(instruction_lines),
            )



    def test_extension_config_can_disable_commands_and_agents(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            extension = root / ".anvil-code"
            agent_dir = extension / "agent"
            command_dir = extension / "command"
            agent_dir.mkdir(parents=True)
            command_dir.mkdir(parents=True)
            (extension / "config.jsonc").write_text(
                json.dumps({
                    "commands": {"review": {"disabled": True}, "demo": {"enabled": False}},
                    "agents": {"worker": {"enabled": False}},
                }),
                encoding="utf-8",
            )
            (command_dir / "demo.md").write_text("Demo command body.\n", encoding="utf-8")
            (agent_dir / "worker.md").write_text(
                """---
name: worker
description: Worker
---

Work.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                agents = app.extension_store.load_anvil_codes()

        self.assertNotIn("review", commands)
        self.assertNotIn("demo", commands)
        self.assertNotIn("worker", agents)

    def test_extension_config_can_override_command_and_agent_metadata(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            extension = root / ".anvil-code"
            agent_dir = extension / "agent"
            agent_dir.mkdir(parents=True)
            (extension / "config.jsonc").write_text(
                json.dumps({
                    "commands": {
                        "review": {
                            "description": "Configured review",
                            "agent": "plan",
                            "model": "qwen-3.6-35b",
                            "subtask": True,
                            "hints": ["target"],
                        }
                    },
                    "agents": {
                        "worker": {
                            "description": "Configured worker",
                            "model": "qwen-3.6-35b",
                            "steps": 2,
                            "tools": ["Read"],
                        }
                    },
                }),
                encoding="utf-8",
            )
            (agent_dir / "worker.md").write_text(
                """---
name: worker
description: Worker
---

Work.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                agents = app.extension_store.load_anvil_codes()
                agent_listing = app.extension_store.format_anvil_codes({"worker": agents["worker"]})

        self.assertEqual(commands["review"].config["description"], "Configured review")
        self.assertEqual(commands["review"].config["agent"], "plan")
        self.assertEqual(commands["review"].config["model"], "qwen-3.6-35b")
        self.assertTrue(commands["review"].config["subtask"])
        self.assertIn("target", commands["review"].config["hints"])
        self.assertEqual(agents["worker"].meta["description"], "Configured worker")
        self.assertEqual(agents["worker"].config["model"], "qwen-3.6-35b")
        self.assertEqual(agents["worker"].config["steps"], 2)
        self.assertEqual(agents["worker"].config["tools"], ["Read"])
        self.assertIn("Configured worker", agent_listing)

    def test_config_schema_lite_coerces_and_warns(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                """
                {
                  "model": 123,
                  "additionalWorkingDirectories": "not-a-list",
                  "compaction": {
                    "tailTurns": -1,
                    "tailMaxTokens": -5,
                    "autoContinue": "maybe",
                    "maxAutoContinues": -1,
                    "toolResultMaxChars": -1,
                    "summaryMaxTokens": -1
                  },
                  "diagnostics": {
                    "afterEdit": "later"
                  },
                  "events": {"enabled": "no"},
                  "permissions": {
                    "read": {"*.env": "never"},
                    "write": "not-rules"
                  }
                }
                """,
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["model"], app.runtime_env.MODEL)
            self.assertEqual(config["additionalWorkingDirectories"], [])
            self.assertEqual(config["compaction"]["tailTurns"], 2)
            self.assertEqual(config["compaction"]["tailMaxTokens"], 40000)
            self.assertTrue(config["compaction"]["autoContinue"])
            self.assertEqual(config["compaction"]["maxAutoContinues"], 1)
            self.assertEqual(config["compaction"]["toolResultMaxChars"], 4000)
            self.assertEqual(config["compaction"]["summaryMaxTokens"], 0)
            self.assertEqual(config["diagnostics"]["afterEdit"], "auto")
            self.assertFalse(config["events"]["enabled"])
            self.assertEqual(config["permissions"]["read"]["*.env"], "allow")
            self.assertEqual(config["permissions"]["write"], {"*": "allow"})
            self.assertTrue(any("model" in warning for warning in config["configWarnings"]))

    def test_config_sources_include_loaded_and_error_files(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            root = Path(runtime_dir)
            global_config = root / "global.jsonc"
            workspace_config = root / "workspace.jsonc"
            broken_config = root / "broken.jsonc"
            global_config.write_text('{"model": "global-model"}', encoding="utf-8")
            workspace_config.write_text('{"model": "workspace-model"}', encoding="utf-8")
            broken_config.write_text('{"model": ', encoding="utf-8")

            with patch.object(app.config_store, "config_candidates", return_value=[global_config, broken_config]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[workspace_config]):
                config = app.config_store.load_config()

            self.assertEqual(config["model"], "workspace-model")
            self.assertEqual(
                [(source["scope"], source["loaded"]) for source in config["configSources"]],
                [("default", True), ("global", True), ("global", False), ("workspace", True)],
            )
            self.assertTrue(any(str(broken_config) in warning for warning in config["configWarnings"]))

    def test_workspace_legacy_opencode_config_filename_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            extension = root / ".anvil-code"
            extension.mkdir()
            (extension / "opencode.jsonc").write_text(
                json.dumps({
                    "$schema": "https://opencode.ai/config.json",
                    "model": "from-opencode",
                    "tools": {"Bash": False},
                }),
                encoding="utf-8",
            )
            (extension / "config.jsonc").write_text(
                json.dumps({
                    "model": "from-native",
                }),
                encoding="utf-8",
            )

            with pushd(root), patch.object(app.config_store, "config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["model"], "from-native")
            loaded_paths = [
                Path(source["path"]).name
                for source in config["configSources"]
                if source["scope"] == "workspace"
            ]
            self.assertEqual(loaded_paths, ["config.jsonc"])
            self.assertEqual(config["tools"], {})

    def test_config_instructions_are_merged_across_sources(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            root = Path(runtime_dir)
            global_config = root / "global.jsonc"
            workspace_config = root / "workspace.jsonc"
            global_config.write_text(
                json.dumps({
                    "instructions": "Global instruction.",
                }),
                encoding="utf-8",
            )
            workspace_config.write_text(
                json.dumps({
                    "instructions": [
                        "Workspace instruction.",
                        {"path": "docs/workspace.md", "description": "Workspace runbook"},
                    ],
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[global_config]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[workspace_config]):
                config = app.config_store.load_config()
                prompt = app.prompt_build.build_system_prompt([], "qwen-3.6-35b")

            self.assertEqual(config["instructions"], [
                "Global instruction.",
                "Workspace instruction.",
                {"path": "docs/workspace.md", "description": "Workspace runbook"},
            ])
            self.assertIn("Global instruction.", prompt)
            self.assertIn("Workspace instruction.", prompt)
            self.assertIn("docs/workspace.md", prompt)






    def test_config_unknown_keys_are_warned_but_preserved(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "unknownTop": {"enabled": True},
                    "provider": {
                        "maxAttempts": 2,
                        "unknownProviderField": "kept",
                    },
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["unknownTop"], {"enabled": True})
            self.assertEqual(config["provider"]["unknownProviderField"], "kept")
            self.assertTrue(any(
                warning == "unknownTop: unknown config key; preserved for compatibility"
                for warning in config["configWarnings"]
            ))
            self.assertTrue(any(
                warning == "provider.unknownProviderField: unknown config key; preserved for compatibility"
                for warning in config["configWarnings"]
            ))
            self.assertTrue(any(
                item["path"] == str(config_path)
                and item["config_path"] == "unknownTop"
                and item["type"] == "schema"
                for item in config["configDiagnostics"]
            ))


    def test_config_schema_metadata_key_is_preserved_without_warning(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "$schema": "https://opencode.ai/config.json",
                    "unknownTop": True,
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["$schema"], "https://opencode.ai/config.json")
            self.assertTrue(any(
                warning == "unknownTop: unknown config key; preserved for compatibility"
                for warning in config["configWarnings"]
            ))
            self.assertFalse(any("$schema" in warning for warning in config.get("configWarnings", [])))
            self.assertFalse(any(
                item.get("config_path") == "$schema"
                for item in config.get("configDiagnostics", [])
            ))


    def test_tools_config_items_are_validated(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "tools": {
                        "Read": {"enabled": "yes"},
                        "Write": {"disabled": "no"},
                        "Bad": 123,
                        "Empty": {},
                        "Custom": {"unknown": True},
                    },
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["tools"], {
                "Read": {"enabled": True},
                "Write": {"disabled": False},
                "Custom": {"unknown": True},
            })
            warnings = config.get("configWarnings", [])
            self.assertTrue(any("tools.Bad" in warning for warning in warnings))
            self.assertTrue(any("tools.Empty" in warning for warning in warnings))
            self.assertTrue(any("tools.Custom.unknown" in warning for warning in warnings))



    def test_instruction_config_items_are_validated(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "instructions": [
                        "",
                        {"title": "No content"},
                        {"path": "docs/guide.md", "extra": {"kept": True}},
                        123,
                    ],
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["instructions"], [
                {"path": "docs/guide.md", "extra": {"kept": True}},
            ])
            warnings = config.get("configWarnings", [])
            self.assertTrue(any("instructions[0]" in warning for warning in warnings))
            self.assertTrue(any("instructions[1]" in warning for warning in warnings))
            self.assertTrue(any("instructions[2].extra" in warning for warning in warnings))
            self.assertTrue(any("instructions[3]" in warning for warning in warnings))


    def test_config_environment_substitution(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                """
                {
                  "model": "${AKA_TEST_MODEL}",
                  "bash": {"defaultTimeout": "${AKA_TEST_TIMEOUT:-45}"},
                  "additionalWorkingDirectories": [
                    "${AKA_TEST_DIR:-/tmp/default-workdir}",
                    "${AKA_TEST_MISSING}"
                  ]
                }
                """,
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"AKA_TEST_MODEL": "env-model"}, clear=False), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                config = app.config_store.load_config()

            self.assertEqual(config["model"], "env-model")
            self.assertEqual(config["bash"]["defaultTimeout"], 45)
            self.assertEqual(config["additionalWorkingDirectories"], ["/tmp/default-workdir"])
            self.assertTrue(
                any("AKA_TEST_MISSING" in warning for warning in config["configWarnings"])
            )
