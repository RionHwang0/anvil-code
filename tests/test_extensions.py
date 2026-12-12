

import tempfile
import unittest
from anvil_code import app
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class ExtensionsTests(unittest.TestCase):










    def test_agent_metadata_is_normalized_and_hidden_from_lists(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agent"
            agent_dir.mkdir(parents=True)
            (agent_dir / "worker.md").write_text(
                """---
name: worker
description: Focused worker
mode: subagent
model: qwen-3.6-35b
color: blue
steps: 3
temperature: 0.2
top_p: 0.8
permissions: {"read": {"*": "allow"}, "edit": {"*": "ask"}}
tools: Read, Grep
---

Work carefully.
""",
                encoding="utf-8",
            )
            (agent_dir / "internal.md").write_text(
                """---
name: internal
description: Hidden helper
hidden: true
mode: all
---

Stay quiet.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                agents = app.extension_store.load_anvil_codes()
                listing = app.extension_store.format_anvil_codes(agents)
                prompt_section = app.prompt_build._format_agent_prompt_section(agents)

            self.assertIn("worker", agents)
            self.assertIn("internal", agents)
            self.assertEqual(agents["worker"].config["mode"], "subagent")
            self.assertEqual(agents["worker"].config["color"], "blue")
            self.assertEqual(agents["worker"].config["steps"], 3)
            self.assertEqual(app.compaction_run.agent_request_options(agents["worker"]), {
                "temperature": 0.2,
                "top_p": 0.8,
            })
            self.assertEqual(app.subagent.agent_max_rounds(agents["worker"]), 3)
            self.assertEqual(agents["worker"].config["permissions"]["edit"], {"*": "ask"})
            self.assertEqual(agents["worker"].config["tools"], ["Read", "Grep"])
            self.assertIn("worker", listing)
            self.assertNotIn("internal", listing)
            self.assertIn("color: blue", listing)
            self.assertIn("steps: 3", listing)
            self.assertIn("tools: Read, Grep", listing)
            self.assertIn("permissions=overlay", prompt_section)
            self.assertIn("color=blue", prompt_section)
            self.assertIn("tools=Read,Grep", prompt_section)
            self.assertNotIn("internal", prompt_section)

    def test_workspace_agents_are_loaded_recursively_from_agent_dirs(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            agent_dir = root / ".anvil-code" / "agents" / "review"
            agent_dir.mkdir(parents=True)
            agent_path = agent_dir / "deep.md"
            agent_path.write_text(
                """---
description: Deep reviewer
mode: subagent
---

Review deeply.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                agents = app.extension_store.load_anvil_codes()
                listing = app.extension_store.format_anvil_codes({"deep": agents["deep"]})
                prompt_section = app.prompt_build._format_agent_prompt_section({"deep": agents["deep"]})

            self.assertIn("deep", agents)
            self.assertEqual(agents["deep"].path.resolve(), agent_path.resolve())
            self.assertIn("Deep reviewer", listing)
            self.assertIn(".anvil-code/agents/review/deep.md", prompt_section)
            self.assertIn("{agent,agents}/**/*.md", prompt_section)








    def test_builtin_review_command_is_available_without_workspace_file(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                agents = app.extension_store.load_anvil_codes()
                command = commands["review"]

        self.assertEqual(command.config["source"], "built-in")
        self.assertEqual(command.config["agent"], "review")
        self.assertIn("review", agents)
        self.assertFalse(command.warnings)

    def test_builtin_init_command_is_available_without_workspace_file(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                agents = app.extension_store.load_anvil_codes()
                command = commands["init"]

        self.assertEqual(command.config["source"], "built-in")
        self.assertEqual(command.config["agent"], "build")
        self.assertIn("build", agents)
        self.assertFalse(command.warnings)

    def test_builtin_agents_are_available_without_workspace_files(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                agents = app.extension_store.load_anvil_codes()
                listing = app.extension_store.format_anvil_codes(agents)

        self.assertIn("plan", agents)
        self.assertIn("build", agents)
        self.assertIn("review", agents)
        self.assertIn("general", agents)
        self.assertIn("explore", agents)
        self.assertIn("compaction", agents)
        self.assertEqual(agents["explore"].config["tools"], ["Read", "Grep", "Glob", "LS", "Bash"])
        self.assertTrue(agents["compaction"].config["hidden"])
        self.assertIn("general -", listing)
        self.assertIn("review -", listing)
        self.assertIn("explore -", listing)
        self.assertNotIn("compaction -", listing)


    def test_command_validation_warns_without_skipping_command(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            command_dir = root / ".anvil-code" / "command"
            command_dir.mkdir(parents=True)
            (command_dir / "bad name.md").write_text(
                """---
description: Broken command metadata
subtask: maybe
background: later
hints: "$2", "$BAD"
surprise: kept
---
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                command = app.extension_store.load_core_commands()["bad name"]

        self.assertIn("bad name", command.name)
        self.assertTrue(any("command name should match" in warning for warning in command.warnings))
        self.assertTrue(any("unknown command metadata key" in warning for warning in command.warnings))
        self.assertTrue(any("subtask: expected boolean" in warning for warning in command.warnings))
        self.assertTrue(any("background: expected boolean" in warning for warning in command.warnings))
        self.assertTrue(any("unsupported placeholder" in warning for warning in command.warnings))
        self.assertTrue(any("placeholder '$2' is not used" in warning for warning in command.warnings))
        self.assertTrue(any("command body is empty" in warning for warning in command.warnings))

    def test_command_validation_warns_on_unclosed_frontmatter(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            command_dir = root / ".anvil-code" / "command"
            command_dir.mkdir(parents=True)
            (command_dir / "broken.md").write_text(
                """---
description: Missing close

Body never starts.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                command = app.extension_store.load_core_commands()["broken"]

        self.assertTrue(any("frontmatter" in warning for warning in command.warnings))
        self.assertIn("description: Missing close", command.body)

    def test_workspace_review_command_overrides_builtin_review(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            command_dir = root / ".anvil-code" / "command"
            command_dir.mkdir(parents=True)
            review_path = command_dir / "review.md"
            review_path.write_text(
                """---
description: Workspace review
agent: review
---

Workspace review body.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                command = app.extension_store.load_core_commands()["review"]

        self.assertEqual(command.path.resolve(), review_path.resolve())
        self.assertEqual(Path(str(command.config["source"])).resolve(), review_path.resolve())

    def test_workspace_commands_are_loaded_recursively_from_command_dirs(self):
        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            extension = root / ".anvil-code"
            nested_command_dir = extension / "command" / "nested"
            plural_command_dir = extension / "commands" / "workflow"
            nested_command_dir.mkdir(parents=True)
            plural_command_dir.mkdir(parents=True)
            nested_path = nested_command_dir / "audit.md"
            deploy_path = plural_command_dir / "deploy.md"
            nested_path.write_text(
                """---
description: Nested audit
---

Nested audit body.
""",
                encoding="utf-8",
            )
            deploy_path.write_text(
                """---
description: Explicit deploy command
---

Deploy command body.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                commands = app.extension_store.load_core_commands()
                audit = commands["audit"]
                deploy = commands["deploy"]

        self.assertEqual(audit.path.resolve(), nested_path.resolve())
        self.assertEqual(deploy.path.resolve(), deploy_path.resolve())








    def test_external_path_policy_can_deny_outside_workspace_paths(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            inside = workspace / "inside.txt"
            outside = runtime / "outside.txt"
            inside.write_text("inside", encoding="utf-8")
            outside.write_text("outside", encoding="utf-8")
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text(
                '{"permissions": {"externalPaths": "deny", "read": {"*": "allow"}}}',
                encoding="utf-8",
            )

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                self.assertIsNone(app.permission_gate.check_permission("read", str(inside), "external-policy-session"))
                denied = app.permission_gate.check_permission("read", str(outside), "external-policy-session")
                listing = app.permission_gate.format_permissions()

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIn("권한 정책에 의해 차단", denied)
            self.assertIn("externalPaths: deny", listing)
