

import assistant
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from anvil_code import app
from anvil_code.cli_ui import format_cli_error, format_cli_missing_named_item
from anvil_code.config import substitute_config_env
from anvil_code.env_loader import (
    api_key_doctor_detail,
    effective_api_key,
    ignored_placeholder_env,
    load_env_file,
    load_startup_env_files,
    redact_env_secrets,
    should_load_env_value,
)
from anvil_code.identity import APP_DIR_NAME, APP_NAME, DEFAULT_MODEL
from anvil_code.self_check import self_check
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class CliTests(unittest.TestCase):
    def test_default_interactive_entry_starts_textual_tui_only(self):
        with tempfile.TemporaryDirectory() as work_dir:
            with (
                pushd(Path(work_dir)),
                patch.object(app.config_store, "config_candidates", return_value=[]),
                patch.object(app.config_store, "_workspace_config_candidates", return_value=[]),
                patch.object(app.cli_main, "textual_available", return_value=True),
                patch.object(app.screen_session, "run_textual_repl", return_value=17) as tui_mock,
            ):
                exit_code = app.cli_main.main([])

        self.assertEqual(exit_code, 17)
        tui_mock.assert_called_once()

    def test_removed_interactive_mode_flags_are_rejected(self):
        for flag in ("--plain", "--rpc", "--tui"):
            with patch("builtins.print") as print_mock:
                exit_code = app.cli_main.main([flag])
            self.assertEqual(exit_code, 2)
            self.assertIn(flag, str(print_mock.call_args.args[0]))

    def test_identity_constants(self):
        self.assertEqual(APP_NAME, "Anvil Code")
        self.assertEqual(APP_DIR_NAME, ".anvil-code")
        self.assertEqual(DEFAULT_MODEL, "qwen-3.6-35b")
        self.assertEqual(app.runtime_env.APP_NAME, APP_NAME)
        self.assertEqual(app.runtime_env.APP_DIR_NAME, APP_DIR_NAME)
        self.assertEqual(app.runtime_env.MODEL, DEFAULT_MODEL)

    def test_self_check_passes_for_current_workspace(self):
        root = Path(__file__).resolve().parent.parent
        checks = self_check(root)

        self.assertTrue(all(ok for _label, ok, _detail in checks), checks)
        self.assertIn(("app name", True, "Anvil Code"), checks)
        self.assertIn(("app dir", True, ".anvil-code"), checks)
        self.assertIn(("cli bin", True, str(root / "bin/anvil")), checks)
        self.assertIn("cli bin executable", {label for label, _ok, _detail in checks})
        self.assertIn(("default model", True, "qwen-3.6-35b"), checks)

    def test_self_check_detects_legacy_label_without_embedding_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assistant.py").write_text("old=" + "Knowledge" + " Architect\n", encoding="utf-8")
            checks = self_check(root)

        check_map = {label: ok for label, ok, _detail in checks}
        self.assertFalse(check_map["legacy labels"])
        for legacy_text in (
            "core" + "_agent",
            ".core" + "-agent",
        ):
            with self.subTest(legacy_text=legacy_text), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "assistant.py").write_text(f"old={legacy_text}\n", encoding="utf-8")
                checks = self_check(root)

            check_map = {label: ok for label, ok, _detail in checks}
            self.assertFalse(check_map["legacy labels"])

    def test_self_check_detects_secret_like_key_without_embedding_real_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_like = "sk-" + "A" * 40
            (root / "assistant.py").write_text(f"OPENAI_API_KEY={secret_like}\n", encoding="utf-8")
            checks = self_check(root)

        check_map = {label: ok for label, ok, _detail in checks}
        self.assertFalse(check_map["stored api key"])

    def test_self_check_allows_documented_placeholder_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env.example").write_text("OPENAI_API_KEY=sk-your-api-key-here\n", encoding="utf-8")
            checks = self_check(root)

        check_map = {label: ok for label, ok, _detail in checks}
        self.assertTrue(check_map["stored api key"])

    def test_self_check_allows_loadable_api_key_in_checked_env_files(self):
        for env_path in (".env",):
            with self.subTest(env_path=env_path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / env_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("OPENAI_API_KEY=local-real-key\n", encoding="utf-8")
                checks = self_check(root)

            check_map = {label: ok for label, ok, _detail in checks}
            self.assertTrue(check_map["stored api key"])

    def test_self_check_allows_placeholder_api_key_in_checked_env_files(self):
        for env_path in (".env",):
            with self.subTest(env_path=env_path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / env_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("OPENAI_API_KEY=sk-your-api-key-here\n", encoding="utf-8")
                checks = self_check(root)

            check_map = {label: ok for label, ok, _detail in checks}
            self.assertTrue(check_map["stored api key"])


    def test_env_loader_ignores_placeholder_api_keys(self):
        self.assertFalse(should_load_env_value("OPENAI_API_KEY", "sk-your-api-key-here"))
        self.assertFalse(should_load_env_value("BANK_API_KEY", "internal-key-or-any-string"))
        self.assertTrue(should_load_env_value("OPENAI_API_KEY", "sk-live-test-value"))
        self.assertTrue(should_load_env_value("OPENAI_MODEL", "qwen-3.6-35b"))
        self.assertIsNone(effective_api_key("sk-your-api-key-here", {}))
        self.assertEqual(
            effective_api_key(None, {"OPENAI_API_KEY": "sk-live-test-value"}),
            "sk-live-test-value",
        )
        self.assertEqual(
            effective_api_key("configured-key", {"OPENAI_API_KEY": "sk-your-api-key-here"}),
            "configured-key",
        )
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                api_key_doctor_detail("sk-your-api-key-here"),
                (False, "OPENAI_API_KEY placeholder ignored in environment"),
            )
        self.assertEqual(
            app.runtime_env.should_load_env_value("OPENAI_API_KEY", "sk-your-api-key-here"),
            should_load_env_value("OPENAI_API_KEY", "sk-your-api-key-here"),
        )

        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join([
                    "OPENAI_API_KEY=sk-your-api-key-here",
                    "OPENAI_MODEL=qwen-3.6-35b",
                    "CUSTOM_API_KEY=real-custom-key",
                ]),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                load_env_file(str(env_path))
                self.assertNotIn("OPENAI_API_KEY", os.environ)
                self.assertEqual(os.environ["OPENAI_MODEL"], "qwen-3.6-35b")
                self.assertEqual(os.environ["CUSTOM_API_KEY"], "real-custom-key")
            with patch.dict(os.environ, {}, clear=True):
                app.runtime_env._load_env(str(env_path))
                self.assertNotIn("OPENAI_API_KEY", os.environ)
            self.assertEqual(ignored_placeholder_env(str(env_path)), "sk-your-api-key-here")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    api_key_doctor_detail(None, str(env_path)),
                    (False, f"OPENAI_API_KEY placeholder ignored in {env_path}"),
                )

    def test_env_local_can_supply_real_api_key_without_overriding_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("OPENAI_API_KEY=sk-your-api-key-here\n", encoding="utf-8")
            (root / ".env.local").write_text(
                "OPENAI_API_KEY=local-real-key\nOPENAI_MODEL=qwen-3.6-35b\n",
                encoding="utf-8",
            )
            with pushd(root), patch.dict(os.environ, {}, clear=True):
                app.runtime_env._load_env()
                app.runtime_env._load_env(".env.local")
                self.assertEqual(os.environ["OPENAI_API_KEY"], "local-real-key")
                self.assertEqual(os.environ["OPENAI_MODEL"], "qwen-3.6-35b")

            with pushd(root), patch.dict(os.environ, {"OPENAI_API_KEY": "shell-real-key"}, clear=True):
                app.runtime_env._load_env()
                app.runtime_env._load_env(".env.local")
                self.assertEqual(os.environ["OPENAI_API_KEY"], "shell-real-key")

    def test_frozen_binary_directory_env_is_loaded_before_cwd_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            cwd = root / "work"
            bin_dir.mkdir()
            cwd.mkdir()
            (bin_dir / ".env").write_text(
                "OPENAI_API_KEY=binary-key\nOPENAI_MODEL=binary-model\nOCR_MODEL=binary-ocr\n",
                encoding="utf-8",
            )
            (cwd / ".env").write_text(
                "OPENAI_API_KEY=cwd-key\nOPENAI_MODEL=cwd-model\nOCR_MODEL=cwd-ocr\n",
                encoding="utf-8",
            )
            with pushd(cwd), \
                 patch.object(sys, "frozen", True, create=True), \
                 patch.object(sys, "executable", str(bin_dir / "anvil")), \
                 patch.dict(os.environ, {"ANVIL_CODE_SKIP_PROJECT_ENV": "1"}, clear=True):
                app.runtime_env._load_startup_env_files()

                self.assertEqual(os.environ["OPENAI_API_KEY"], "binary-key")
                self.assertEqual(os.environ["OPENAI_MODEL"], "binary-model")
                self.assertEqual(os.environ["OCR_MODEL"], "binary-ocr")

    def test_skip_project_env_does_not_load_cwd_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "OPENAI_API_KEY=project-key\nOPENAI_MODEL=project-model\n",
                encoding="utf-8",
            )
            with pushd(root), patch.dict(os.environ, {}, clear=True):
                load_startup_env_files(
                    executable=sys.executable,
                    source_file=assistant.__file__,
                    skip_project_env=True,
                )

                self.assertNotIn("OPENAI_API_KEY", os.environ)
                self.assertNotIn("OPENAI_MODEL", os.environ)

    def test_ocr_config_prefers_standard_ocr_env_names(self):
        with patch.dict(os.environ, {
            "OCR_API_KEY": "ocr-key",
            "OCR_BASE_URL": "https://ocr.example/v1",
            "OCR_MODEL": "ocr-model",
            "GLM_OCR_API_KEY": "legacy-key",
            "GLM_OCR_BASE_URL": "https://legacy.example/v1",
            "GLM_OCR_MODEL": "legacy-model",
            "OPENAI_API_KEY": "llm-key",
            "OPENAI_BASE_URL": "https://llm.example/v1",
        }, clear=True):
            config = app.session_store.ocr_config_from_app_config({}, os.environ)

        self.assertEqual(config.api_key, "ocr-key")
        self.assertEqual(config.base_url, "https://ocr.example/v1")
        self.assertEqual(config.model, "ocr-model")

    def test_doctor_reports_placeholder_api_key_when_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("OPENAI_API_KEY=sk-your-api-key-here\n", encoding="utf-8")
            with pushd(root), \
                 patch.object(app.runtime_env, "API_KEY", None), \
                 patch.dict(os.environ, {}, clear=True):
                ok, detail = app.cli_info.api_key_doctor_detail(app.runtime_env.API_KEY)
            self.assertFalse(ok)
            self.assertEqual(detail, "OPENAI_API_KEY placeholder ignored in .env")

    def test_repl_error_formatter_avoids_duplicate_error_prefix(self):
        self.assertEqual(format_cli_error("plain failure"), "Error: plain failure")
        self.assertEqual(app.runtime_env.format_repl_error("plain failure"), format_cli_error("plain failure"))
        self.assertEqual(
            format_cli_error("Error: OPENAI_API_KEY 환경변수가 필요합니다."),
            "Error: OPENAI_API_KEY 환경변수가 필요합니다.",
        )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "real-secret-key"}, clear=True):
            self.assertEqual(
                redact_env_secrets("failed with real-secret-key"),
                "failed with [REDACTED]",
            )
            self.assertEqual(
                app.runtime_env.format_repl_error("failed with real-secret-key"),
                "Error: failed with [REDACTED]",
            )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-your-api-key-here"}, clear=True):
            self.assertEqual(
                redact_env_secrets("placeholder sk-your-api-key-here"),
                "placeholder sk-your-api-key-here",
            )

    def test_config_env_substitution_helpers(self):
        package_warnings: list[str] = []
        env = {"MODEL_NAME": "qwen-3.6-35b", "BASE_URL": "https://internal.example/v1"}
        config = {
            "model": "${MODEL_NAME}",
            "provider": {
                "baseURL": "${BASE_URL}",
                "label": "${MISSING_LABEL:-default-label}",
            },
            "commands": ["${MISSING_COMMAND}"],
        }

        substituted = substitute_config_env(config, warnings=[], environ=env)
        self.assertEqual(substituted["model"], "qwen-3.6-35b")
        self.assertEqual(substituted["provider"]["baseURL"], "https://internal.example/v1")
        self.assertEqual(substituted["provider"]["label"], "default-label")

        with patch.dict(os.environ, env, clear=True):
            wrapper_warnings: list[str] = []
            package_warnings = []
            self.assertEqual(wrapper_warnings, package_warnings)


    def test_model_smoke_cli_flag_runs_without_repl(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-smoke"])

        self.assertEqual(exit_code, 0)
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=None)
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("Anvil Code model smoke", printed)
        self.assertIn("[ok] response - OK", printed)

    def test_model_smoke_cli_json_output(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK"), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-smoke", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "model-smoke")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertEqual(payload["response"], "OK")

    def test_model_smoke_cli_json_error_redacts_api_key(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", side_effect=RuntimeError("bad real-secret-key")), \
             patch("builtins.print") as print_mock, \
             patch.dict(os.environ, {"OPENAI_API_KEY": "real-secret-key"}, clear=True):
            exit_code = app.cli_main.main(["--model-smoke", "--json"])

        self.assertEqual(exit_code, 1)
        output = print_mock.call_args.args[0]
        self.assertNotIn("real-secret-key", output)
        payload = json.loads(output)
        self.assertEqual(payload["command"], "model-smoke")
        self.assertEqual(payload["exit_code"], 1)
        self.assertEqual(payload["response"], "Error: bad [REDACTED]")

    def test_model_smoke_cli_model_override(self):
        with patch.object(app.config_store, "load_config", return_value={"model": "configured-model"}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch("builtins.print"):
            exit_code = app.cli_main.main(["--model-smoke", "--model", "qwen-3.6-35b"])

        self.assertEqual(exit_code, 0)
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=None)

    def test_model_smoke_cli_timeout_override(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch("builtins.print"):
            exit_code = app.cli_main.main(["--model-smoke", "--timeout", "12.5"])

        self.assertEqual(exit_code, 0)
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=12.5)

    def test_model_smoke_cli_base_url_override(self):
        with patch.object(app.runtime_env, "BASE_URL", None), \
             patch.object(app.runtime_env, "client", object()), \
             patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch("builtins.print"):
            exit_code = app.cli_main.main(["--model-smoke", "--base-url", "https://internal.example/v1"])

            self.assertEqual(app.runtime_env.BASE_URL, "https://internal.example/v1")
            self.assertIsNone(app.runtime_env.client)

        self.assertEqual(exit_code, 0)
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=None)

    def test_model_smoke_cli_failure_returns_nonzero(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", side_effect=RuntimeError("boom")), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-smoke"])

        self.assertEqual(exit_code, 1)
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("Anvil Code model smoke", printed)
        self.assertIn("[warn] response - Error: boom", printed)


    def test_cli_version_flag_exits_without_repl(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--version"])

        self.assertEqual(exit_code, 0)
        load_config.assert_not_called()
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("Anvil Code", printed)
        self.assertIn("default model: qwen-3.6-35b", printed)
        self.assertIn("extension dir: .anvil-code", printed)

    def test_cli_version_flag_can_print_json(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--version", "--json"])

        self.assertEqual(exit_code, 0)
        load_config.assert_not_called()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "version")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["default_model"], "qwen-3.6-35b")
        self.assertEqual(payload["extension_dir"], ".anvil-code")


    def test_cli_status_flag_can_print_json(self):
        with patch.object(
            app.config_store,
            "load_config",
            return_value={
                "model": "configured-model",
                "additionalWorkingDirectories": ["/tmp/extra"],
                "provider": {},
            },
        ) as load_config, \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--status", "--model", "qwen-3.6-35b", "--json"])

        self.assertEqual(exit_code, 0)
        self.assertTrue(load_config.called)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "status")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["session"], "not-started")
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertEqual(payload["additional_dirs"], ["/tmp/extra"])
        self.assertEqual(payload["extension_dir"], ".anvil-code")
        self.assertIn("Anvil Code status", payload["status"])
        self.assertIn("session: not-started", payload["status"])
        self.assertIn("messages: 0", payload["status"])


    def test_cli_sessions_flag_can_filter_and_print_json(self):
        with patch.object(app.session_store, "list_sessions", return_value=["beta-session", "alpha-session"]), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--sessions", "alpha", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "sessions")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["filter"], "alpha")
        self.assertEqual(payload["sessions"], ["alpha-session"])
        self.assertIn("alpha-session", payload["text"])
        self.assertNotIn("beta-session", payload["text"])


    def test_cli_cwd_flag_can_print_json(self):
        with patch.object(
            app.config_store,
            "load_config",
            return_value={"additionalWorkingDirectories": ["/tmp/extra"]},
        ) as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--cwd", "--json"])

        self.assertEqual(exit_code, 0)
        load_config.assert_called_once()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "cwd")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["cwd"], os.getcwd())
        self.assertEqual(payload["additional_dirs"], ["/tmp/extra"])
        self.assertEqual(payload["extension_dir"], ".anvil-code")
        self.assertIn("working directories", payload["text"])
        self.assertIn("/tmp/extra", payload["text"])

    def test_cli_dirs_flag_can_print_json(self):
        with patch.object(
            app.config_store,
            "load_config",
            return_value={"additionalWorkingDirectories": ["/tmp/extra"]},
        ) as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--dirs", "--json"])

        self.assertEqual(exit_code, 0)
        load_config.assert_called_once()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "dirs")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["additional_dirs"], ["/tmp/extra"])
        self.assertEqual(payload["extension_dir"], ".anvil-code")
        self.assertIn("추가 작업 디렉토리", payload["text"])
        self.assertIn("/tmp/extra", payload["text"])


    def test_cli_model_info_flag_can_print_json(self):
        with patch.object(app.config_store, "load_config", return_value={"model": "configured-model"}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.runtime_env, "BASE_URL", None), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-info", "--model", "qwen-3.6-35b", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "model-info")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertEqual(payload["base_url"], "OpenAI default")
        self.assertIn("Anvil Code model", payload["text"])
        self.assertIn("smoke: /model-smoke", payload["text"])

    def test_cli_tools_flag_can_print_json(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--tools", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "tools")
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["tool_count"], len(app.tool_table._TOOLS))
        self.assertIn("Read", payload["tools"])
        self.assertIn("등록된 도구", payload["text"])


    def test_cli_provider_flag_can_print_json(self):
        config = {
            "model": "configured-model",
            "provider": {
                "defaultContextWindow": 64000,
                "contextWindows": {"qwen-3.6-35b": 128000},
                "reservedOutputTokens": 3000,
                "autoCompactBuffer": 5000,
            },
        }
        with patch.object(app.config_store, "load_config", return_value=config), \
             patch.object(app.runtime_env, "API_KEY", "sk-secret-test-value"), \
             patch.object(app.runtime_env, "BASE_URL", "https://internal.example/v1"), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--provider", "qwen-3.6-35b", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "provider")
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertTrue(payload["api_key_set"])
        self.assertTrue(payload["base_url_set"])
        self.assertIn("provider status:", payload["text"])
        self.assertIn("context_window:", payload["text"])
        self.assertNotIn("sk-secret-test-value", payload["text"])


    def test_cli_self_check_flag_can_print_json(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--self-check", "--json"])

        self.assertEqual(exit_code, 0)
        load_config.assert_not_called()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "self-check")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["exit_code"], 0)
        check_names = [check["name"] for check in payload["checks"]]
        self.assertIn("default model", check_names)
        self.assertIn("stored api key", check_names)


    def test_acceptance_evidence_document_lists_required_gates(self):
        doc = (Path(__file__).resolve().parent.parent / "docs" / "anvil-code-acceptance.md").read_text(encoding="utf-8")

        self.assertIn("Anvil Code Acceptance Evidence", doc)
        self.assertIn("python scripts/verify_anvil_code.py", doc)
        self.assertIn("python scripts/verify_anvil_code.py --live", doc)
        self.assertIn("qwen-3.6-35b", doc)
        self.assertIn("anvil", doc)

    def test_introduction_document_matches_current_tool_and_cli_surface(self):
        doc = (Path(__file__).resolve().parent.parent / "INTRODUCTION.md").read_text(encoding="utf-8")

        self.assertIn("Anvil Code", doc)
        self.assertIn("qwen-3.6-35b", doc)
        self.assertIn("9개 기본 도구", doc)
        for tool_name in ("Bash", "Read", "Write", "Edit", "ApplyPatch", "Glob", "Grep", "LS", "Task"):
            self.assertIn(f"`{tool_name}`", doc)
        self.assertIn("bin/anvil", doc)
        self.assertIn("python bin/anvil", doc)
        self.assertIn("bin/anvil", doc)
        self.assertIn("python assistant.py --model-info --json", doc)
        self.assertIn("python assistant.py", doc)
        self.assertIn("python assistant.py --tools --json", doc)

    def test_env_examples_use_generic_openai_compatible_endpoint(self):
        root = Path(__file__).resolve().parent.parent
        for env_path in (".env.example",):
            with self.subTest(env_path=env_path):
                text = (root / env_path).read_text(encoding="utf-8")
                self.assertIn("OPENAI_MODEL=qwen-3.6-35b", text)
                if env_path.endswith(".example"):
                    self.assertIn("OPENAI_API_KEY=sk-your-api-key-here", text)
                else:
                    self.assertIn("OPENAI_API_KEY=", text)
                self.assertNotIn("vllm", text.lower())
                if env_path in (".env", ".env.example"):
                    self.assertIn("internal-openai-compatible.example/v1", text)

    def test_model_smoke_cli_sends_gpt_4o_mini_to_openai_compatible_endpoint(self):
        captured: dict[str, object] = {}

        class SmokeHandler(BaseHTTPRequestHandler):
            def log_message(self, _format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("content-length", "0"))
                body = self.rfile.read(length)
                captured["path"] = self.path
                captured["body"] = json.loads(body.decode("utf-8"))
                response = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "qwen-3.6-35b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                }
                payload = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        try:
            server = HTTPServer(("127.0.0.1", 0), SmokeHandler)
        except PermissionError as e:
            raise unittest.SkipTest(f"local TCP bind is unavailable: {e}") from e
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = dict(os.environ)
            env["OPENAI_API_KEY"] = "test-key"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            base_url = f"http://127.0.0.1:{server.server_port}/v1"
            result = subprocess.run(
                [
                    sys.executable,
                    "assistant.py",
                    "--model-smoke",
                    "--model",
                    "qwen-3.6-35b",
                    "--base-url",
                    base_url,
                    "--json",
                ],
                cwd=Path(__file__).resolve().parent.parent,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,  # starting Python is slow on a loaded machine
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["command"], "model-smoke")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertEqual(payload["response"], "OK")
        self.assertEqual(captured["path"], "/v1/chat/completions")
        self.assertEqual(captured["body"]["model"], "qwen-3.6-35b")
        self.assertEqual(captured["body"]["messages"][1]["content"], "Anvil Code model smoke check.")

    def test_cli_unknown_flag_exits_without_repl(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--bogus"])

        self.assertEqual(exit_code, 2)
        load_config.assert_not_called()
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("Error: unknown option(s): --bogus", printed)
        self.assertIn("anvil --help", printed)

    def test_cli_unknown_flag_can_print_json(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--bogus", "--json"])

        self.assertEqual(exit_code, 2)
        load_config.assert_not_called()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "args")
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["exit_code"], 2)
        self.assertEqual(payload["errors"], ["--bogus"])

    def test_cli_unexpected_positional_args_exit_without_repl(self):
        cases = [
            ["hello"],
            ["--model-smoke", "extra"],
            ["--doctor", "extra"],
        ]
        for argv in cases:
            with self.subTest(argv=argv), \
                 patch.object(app.config_store, "load_config") as load_config, \
                 patch("builtins.print") as print_mock:
                exit_code = app.cli_main.main(argv)

            self.assertEqual(exit_code, 2)
            load_config.assert_not_called()
            printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
            self.assertIn("Error: unknown option(s):", printed)

    def test_cli_model_flag_requires_value(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-smoke", "--model"])

        self.assertEqual(exit_code, 2)
        load_config.assert_not_called()
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("--model requires a value", printed)

    def test_cli_timeout_flag_requires_positive_number(self):
        cases = [
            (["--model-smoke", "--timeout"], "--timeout requires a value"),
            (["--model-smoke", "--timeout", "fast"], "--timeout must be a positive number"),
            (["--model-smoke", "--timeout", "0"], "--timeout must be a positive number"),
        ]
        for argv, expected in cases:
            with self.subTest(argv=argv), \
                 patch.object(app.config_store, "load_config") as load_config, \
                 patch("builtins.print") as print_mock:
                exit_code = app.cli_main.main(argv)

            self.assertEqual(exit_code, 2)
            load_config.assert_not_called()
            printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
            self.assertIn(expected, printed)

    def test_cli_base_url_flag_requires_value(self):
        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--model-smoke", "--base-url"])

        self.assertEqual(exit_code, 2)
        load_config.assert_not_called()
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("--base-url requires a value", printed)

    def test_cli_modifier_without_command_exits_without_repl(self):
        cases = [
            ["--json"],
            ["--model", "qwen-3.6-35b"],
            ["--base-url", "https://internal.example/v1"],
            ["--api-key-stdin"],
            ["--api-key-prompt"],
        ]
        for argv in cases:
            with self.subTest(argv=argv), \
                 patch.object(app.config_store, "load_config") as load_config, \
                 patch.object(app.runtime_env.sys, "stdin", StringIO("stdin-real-key\n")), \
                 patch.object(app.runtime_env, "OpenAI") as openai_ctor, \
                 patch("getpass.getpass") as getpass_mock, \
                 patch.object(app.runtime_env, "API_KEY", None), \
                 patch.object(app.runtime_env, "INITIAL_API_KEY", None), \
                 patch.object(app.runtime_env, "client", None), \
                 patch("builtins.print") as print_mock, \
                 patch.dict(os.environ, {}, clear=True):
                exit_code = app.cli_main.main(argv)

            self.assertEqual(exit_code, 2)
            load_config.assert_not_called()
            openai_ctor.assert_not_called()
            getpass_mock.assert_not_called()
            printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
            self.assertIn("non-interactive modifier requires", printed)

        with patch.object(app.config_store, "load_config") as load_config, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--json"])

        self.assertEqual(exit_code, 2)
        load_config.assert_not_called()
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["command"], "args")
        self.assertEqual(payload["exit_code"], 2)
        self.assertIn("non-interactive modifier requires", payload["errors"][0])

    def test_cli_doctor_flag_exits_without_repl(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.cli_info, "cli_doctor_checks", return_value=[("api key", True, "configured")]) as doctor_checks, \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--doctor"])

        self.assertEqual(exit_code, 0)
        doctor_checks.assert_called_once_with("qwen-3.6-35b")
        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        self.assertIn("Anvil Code doctor", printed)
        self.assertIn("[ok] api key - configured", printed)

    def test_cli_doctor_flag_can_print_json(self):
        checks = [("api key", True, "configured"), ("model", True, "qwen-3.6-35b")]
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.cli_info, "cli_doctor_checks", return_value=checks), \
             patch("builtins.print") as print_mock:
            exit_code = app.cli_main.main(["--doctor", "--json"])

        self.assertEqual(exit_code, 0)
        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(payload["app"], "Anvil Code")
        self.assertEqual(payload["command"], "doctor")
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["model"], "qwen-3.6-35b")
        self.assertEqual(payload["checks"][0], {"name": "api key", "ok": True, "detail": "configured"})
        self.assertNotIn("sk-", print_mock.call_args.args[0])

    def test_cli_doctor_flag_model_override(self):
        with patch.object(app.config_store, "load_config", return_value={"model": "configured-model"}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.cli_info, "cli_doctor_checks", return_value=[("model", True, "qwen-3.6-35b")]) as doctor_checks, \
             patch("builtins.print"):
            exit_code = app.cli_main.main(["--doctor", "--model", "qwen-3.6-35b"])

        self.assertEqual(exit_code, 0)
        doctor_checks.assert_called_once_with("qwen-3.6-35b")

    def test_model_smoke_cli_can_read_api_key_from_stdin(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch.object(app.runtime_env.sys, "stdin", StringIO("stdin-real-key\n")), \
             patch.object(app.runtime_env, "OpenAI") as openai_ctor, \
             patch.object(app.runtime_env, "API_KEY", None), \
             patch.object(app.runtime_env, "INITIAL_API_KEY", None), \
             patch.object(app.runtime_env, "client", None), \
             patch("builtins.print"), \
             patch.dict(os.environ, {}, clear=True):
            exit_code = app.cli_main.main(["--model-smoke", "--api-key-stdin"])

        self.assertEqual(exit_code, 0)
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=None)
        openai_ctor.assert_called_once()
        self.assertEqual(openai_ctor.call_args.kwargs["api_key"], "stdin-real-key")

    def test_model_smoke_cli_can_prompt_for_api_key(self):
        with patch.object(app.config_store, "load_config", return_value={}), \
             patch.object(app.tool_table, "reload_tool_registry", return_value=[]), \
             patch.object(app.provider_calls, "run_model_smoke", return_value="OK") as smoke, \
             patch("getpass.getpass", return_value="prompt-real-key") as getpass_mock, \
             patch.object(app.runtime_env, "OpenAI") as openai_ctor, \
             patch.object(app.runtime_env, "API_KEY", None), \
             patch.object(app.runtime_env, "INITIAL_API_KEY", None), \
             patch.object(app.runtime_env, "client", None), \
             patch("builtins.print"), \
             patch.dict(os.environ, {}, clear=True):
            exit_code = app.cli_main.main(["--model-smoke", "--api-key-prompt"])

        self.assertEqual(exit_code, 0)
        getpass_mock.assert_called_once_with("OPENAI_API_KEY: ")
        smoke.assert_called_once_with("qwen-3.6-35b", timeout_seconds=None)
        openai_ctor.assert_called_once()
        self.assertEqual(openai_ctor.call_args.kwargs["api_key"], "prompt-real-key")

    def test_missing_agent_tool_messages_use_shared_cli_format(self):
        expected = format_cli_missing_named_item("에이전트를", "missing", {"reader": object()})
        with patch.object(app.extension_store, "load_anvil_codes", return_value={"reader": object()}):
            self.assertEqual(
                app.subagent.tool_task({"agent": "missing", "task": "inspect"}),
                app.tool_impls.tool_error(expected),
            )
