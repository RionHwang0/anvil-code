

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from anvil_code import app
from anvil_code.compaction import (
    compact_tool_result_text,
    compaction_completed_payload,
    compaction_failed_payload,
    compaction_started_payload,
    content_text_for_token_estimate,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_text_tokens,
    summary_source_messages,
    trim_summary_lines_to_token_budget,
    trim_tail_to_token_budget,
    turn_groups,
)
from anvil_code.config import validate_provider_context_windows
from anvil_code.media_pruning import prune_media_blocks_for_overflow
from anvil_code.provider import (
    active_model_from_config,
    auto_compact_threshold,
    classify_provider_error,
    context_window_size,
    exception_status_code,
    format_provider_status,
    is_context_overflow_error,
    provider_config_from_config,
    provider_context_overflow_payload,
    provider_context_overflow_recovered_payload,
    provider_error_source,
    provider_failed_payload,
    provider_int,
    provider_pruned_payload,
    provider_recovery_action,
    provider_retry_payload,
    provider_stream_failed_payload,
    retry_after_seconds,
)
from io import StringIO
from pathlib import Path
from tests.helpers import pushd
from types import SimpleNamespace
from unittest.mock import patch

class ProviderTests(unittest.TestCase):

    def test_openai_client_is_created_lazily_when_model_is_needed(self):
        sentinel_client = object()
        with patch.object(app.runtime_env, "client", None), \
             patch.object(app.runtime_env, "API_KEY", None), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                app.runtime_env.openai_client()

        with patch.object(app.runtime_env, "client", None), \
             patch.object(app.runtime_env, "API_KEY", "sk-your-api-key-here"), \
             patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                app.runtime_env.openai_client()

        with patch.object(app.runtime_env, "client", None), \
             patch.object(app.runtime_env, "API_KEY", None), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "sk-your-api-key-here"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                app.runtime_env.openai_client()

        with patch.object(app.runtime_env, "client", None), \
             patch.object(app.runtime_env, "API_KEY", None), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), \
             patch.object(app.runtime_env, "OpenAI", return_value=sentinel_client) as openai_ctor:
            self.assertIs(app.runtime_env.openai_client(), sentinel_client)
            openai_ctor.assert_called_once()

    def test_compaction_helpers(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": [{"type": "text", "text": "world"}]},
            {"role": "tool", "content": "0123456789" * 4},
            {"role": "user", "content": {"kind": "again"}},
        ]
        tail = messages[-2:]
        lines = [
            "[USER]: old " * 20,
            "[ASSISTANT]: middle",
            "[USER]: recent",
        ]

        self.assertEqual(
            app.compaction_run.content_text_for_token_estimate(messages[2]["content"]),
            content_text_for_token_estimate(messages[2]["content"]),
        )
        self.assertEqual(
            app.screen_session.estimate_message_tokens(messages[1]),
            estimate_message_tokens(messages[1]),
        )
        self.assertEqual(app.compaction_run.estimate_messages_tokens(messages), estimate_messages_tokens(messages))
        self.assertEqual(app.compaction_run.estimate_text_tokens("abcdef"), estimate_text_tokens("abcdef"))
        self.assertEqual(turn_groups(messages), turn_groups(messages))
        self.assertEqual(
            app.compaction_run.trim_tail_to_token_budget(messages, 10),
            trim_tail_to_token_budget(messages, 10),
        )
        self.assertEqual(
            app.compaction_run.compact_tool_result_text("abcdef", 3),
            compact_tool_result_text("abcdef", 3),
        )
        self.assertEqual(
            app.compaction_run.trim_summary_lines_to_token_budget(lines, 12),
            trim_summary_lines_to_token_budget(lines, 12),
        )
        self.assertEqual(
            app.compaction_run.summary_source_messages(messages, tail),
            summary_source_messages(messages, tail),
        )
        started = compaction_started_payload(
            5, 2, 16000, 4000, 64000, 2, 12, 1, 0, "qwen-3.6-35b", "qwen-3.6-35b", "default"
        )
        self.assertEqual(started["message_count"], 5)
        self.assertEqual(started["tail_trimmed_messages"], 1)
        completed = compaction_completed_payload(
            3, 2, 12, 0, 1, 25, 2, 100, "qwen-3.6-35b", "default", "summary"
        )
        self.assertEqual(completed["summary_chars"], len("summary"))
        self.assertEqual(completed["pruned_tool_results"], 1)
        self.assertEqual(compaction_failed_payload("boom"), {"error": "boom"})

    def test_provider_error_helpers(self):
        class Response:
            status_code = 429
            headers = {"Retry-After": "2.5"}

        exc = RuntimeError("rate limit exceeded")
        exc.response = Response()

        self.assertEqual(exception_status_code(exc), exception_status_code(exc))
        self.assertEqual(retry_after_seconds(exc), retry_after_seconds(exc))
        self.assertEqual(provider_error_source(exc), provider_error_source(exc))
        self.assertEqual(app.runtime_env.classify_provider_error(exc), classify_provider_error(exc))
        self.assertEqual(
            provider_recovery_action("rate_limit", True),
            provider_recovery_action("rate_limit", True),
        )
        self.assertEqual(app.runtime_env.classify_provider_error(exc)["action"], "wait_and_retry")
        error_info = classify_provider_error(exc)
        failed_payload = provider_failed_payload(2, 3, exc, error_info)
        self.assertEqual(failed_payload["attempt"], 2)
        self.assertEqual(failed_payload["category"], "rate_limit")
        retry_payload = provider_retry_payload(1, 3, 2, exc, error_info)
        self.assertEqual(retry_payload["sleep_seconds"], 2)
        self.assertEqual(retry_payload["action"], "wait_and_retry")
        stream_failed_payload = provider_stream_failed_payload(exc, error_info)
        self.assertEqual(stream_failed_payload["error"], "rate limit exceeded")
        self.assertEqual(stream_failed_payload["category"], "rate_limit")

        overflow = ValueError("maximum context window exceeded")
        overflow.status_code = 413
        self.assertTrue(app.chat_loop.is_context_overflow_error(overflow))
        self.assertEqual(
            app.chat_loop.is_context_overflow_error(overflow),
            is_context_overflow_error(overflow),
        )
        overflow_info = classify_provider_error(overflow)
        overflow_payload = provider_context_overflow_payload(5, overflow, overflow_info)
        self.assertEqual(overflow_payload["message_count"], 5)
        self.assertEqual(overflow_payload["action"], "compact_and_retry")
        pruned_payload = provider_pruned_payload("context_overflow", {"pruned_blocks": 2})
        self.assertEqual(pruned_payload["reason"], "context_overflow")
        self.assertEqual(pruned_payload["pruned_blocks"], 2)
        self.assertEqual(
            provider_context_overflow_recovered_payload(3),
            {"message_count": 3},
        )

    def test_provider_runtime_helpers(self):
        provider = {
            "defaultContextWindow": 64000,
            "contextWindows": {"internal-large": 200000},
            "reservedOutputTokens": 7000,
            "autoCompactBuffer": 3000,
        }
        config = {"model": "configured-model", "provider": provider}
        built_in_windows = {
            "qwen-3.6-35b": 128000,
        }

        self.assertEqual(provider_config_from_config(config), provider)
        self.assertEqual(provider_config_from_config({"provider": "bad"}), {})
        self.assertEqual(active_model_from_config(config, None, "default-model"), "configured-model")
        self.assertEqual(active_model_from_config(config, "requested-model", "default-model"), "requested-model")
        self.assertEqual(active_model_from_config({}, None, "default-model"), "default-model")
        self.assertEqual(
            provider_int(provider, "reservedOutputTokens", 4000, minimum=0),
            provider_int(provider, "reservedOutputTokens", 4000, minimum=0),
        )
        assistant_warnings: list[str] = []
        package_warnings: list[str] = []
        raw_context_windows = {" Internal-Large ": "200000", "bad": 0, "": 100}
        self.assertEqual(
            app.config_store.validate_provider_context_windows(raw_context_windows, assistant_warnings),
            validate_provider_context_windows(raw_context_windows, package_warnings),
        )
        self.assertEqual(assistant_warnings, package_warnings)
        self.assertTrue(any("provider.contextWindows.bad" in warning for warning in assistant_warnings))
        self.assertEqual(
            context_window_size("my-internal-large-model", provider, built_in_windows, 32000),
            200000,
        )
        self.assertEqual(
            context_window_size("qwen-3.6-35b", provider, built_in_windows, 32000),
            128000,
        )
        self.assertEqual(
            context_window_size(
                "qwen-3.6-35b",
                {"contextWindows": {"gpt-4o": 111, "qwen-3.6-35b": 222}},
                built_in_windows,
                32000,
            ),
            222,
        )
        self.assertEqual(
            auto_compact_threshold(
                "my-internal-large-model",
                provider,
                built_in_windows,
                32000,
                4000,
                8000,
            ),
            190000,
        )
        rendered = format_provider_status(
            "my-internal-large-model",
            {**provider, "compat": "kept"},
            200000,
            190000,
            True,
            False,
            4000,
            8000,
        )
        self.assertIn("provider status:", rendered)
        self.assertIn("context_window: 200000", rendered)
        self.assertIn("api_key: set", rendered)
        self.assertIn("base_url: unset", rendered)
        self.assertIn("context_windows: internal-large", rendered)
        self.assertIn("compatibility_keys: compat", rendered)


    def test_read_reports_media_files_without_decoding_them(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "image.png"
            target.write_bytes(
                b"\x89PNG\r\n\x1a\n"
                b"\x00\x00\x00\rIHDR"
                + (320).to_bytes(4, "big")
                + (200).to_bytes(4, "big")
                + b"\x08\x02\x00\x00\x00"
            )

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "__session_id": "media-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("텍스트로 읽을 수 없는 파일", result)
            self.assertIn("PNG image", result)

    def test_read_reports_large_media_file_without_streaming_text(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "large.png"
            target.write_bytes(b"\x89PNG\r\n\x1a\n" + (b"\x00" * (app.file_tools.MAX_READ_BYTES + 1)))

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "__session_id": "large-media-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("PNG image", result)

    def test_read_truncates_large_instruction_context_preview(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            target = root / "module.py"
            target.write_text("print('ok')\n", encoding="utf-8")
            instruction = root / "ANVIL_CODE.md"
            instruction.write_text("A" * (app.path_rules.MAX_READ_INSTRUCTION_CHARS + 50), encoding="utf-8")

            with pushd(root), \
                 patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "__session_id": "large-instruction-read-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIn('truncated="true"', result)
            self.assertIn(f'original_chars="{app.path_rules.MAX_READ_INSTRUCTION_CHARS + 50}"', result)
            self.assertIn("A" * app.path_rules.MAX_READ_INSTRUCTION_CHARS, result)
            self.assertNotIn("A" * (app.path_rules.MAX_READ_INSTRUCTION_CHARS + 1), result)


    def test_provider_status_lists_runtime_without_exposing_api_key(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "model": "qwen-3.6-35b",
                    "provider": {
                        "maxAttempts": 2,
                        "initialDelaySeconds": 0,
                        "maxDelaySeconds": 4,
                        "compactOnOverflow": False,
                        "defaultContextWindow": 64000,
                        "contextWindows": {
                            "internal-large": 200000
                        },
                        "reservedOutputTokens": 3000,
                        "autoCompactBuffer": 5000,
                        "overflowTextMaxChars": 9000,
                        "unknownProviderField": "kept",
                    },
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.runtime_env, "API_KEY", "sk-secret-test-value"), \
                 patch.object(app.runtime_env, "BASE_URL", "https://internal.example/v1"):
                rendered = app.cli_info.format_provider_status()

            self.assertIn("provider status:", rendered)
            self.assertIn("model: qwen-3.6-35b", rendered)
            self.assertIn("context_window:", rendered)
            self.assertIn("context_windows: internal-large", rendered)
            self.assertIn("api_key: set", rendered)
            self.assertIn("base_url: configured", rendered)
            self.assertIn("maxAttempts: 2", rendered)
            self.assertIn("initialDelaySeconds: 0", rendered)
            self.assertIn("maxDelaySeconds: 4", rendered)
            self.assertIn("compactOnOverflow: False", rendered)
            self.assertIn("reservedOutputTokens: 3000", rendered)
            self.assertIn("autoCompactBuffer: 5000", rendered)
            self.assertIn("overflowTextMaxChars: 9000", rendered)
            self.assertIn("compatibility_keys: unknownProviderField", rendered)
            self.assertNotIn("sk-secret-test-value", rendered)
            self.assertNotIn("internal.example", rendered)

    def test_provider_context_window_overrides_are_used(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "provider": {
                        "defaultContextWindow": 64000,
                        "contextWindows": {
                            "internal-large": 200000,
                            "bad": "nope",
                        },
                        "reservedOutputTokens": 10000,
                        "autoCompactBuffer": 2000,
                    }
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                large_window = app.compaction_run.get_context_window_size("my-internal-large-model")
                default_window = app.compaction_run.get_context_window_size("unknown-model")
                threshold = app.compaction_run.get_auto_compact_threshold("my-internal-large-model")
                config = app.config_store.load_config()

            self.assertEqual(large_window, 200000)
            self.assertEqual(default_window, 64000)
            self.assertEqual(threshold, 188000)
            self.assertEqual(config["provider"]["contextWindows"], {"internal-large": 200000})
            self.assertTrue(any(
                "provider.contextWindows.bad" in warning
                for warning in config["configWarnings"]
            ))

    def test_provider_reserved_token_overrides_adjust_threshold(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "provider": {
                        "contextWindows": {"compact-model": 50000},
                        "reservedOutputTokens": 7000,
                        "autoCompactBuffer": 3000,
                    }
                }),
                encoding="utf-8",
            )

            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                threshold = app.compaction_run.get_auto_compact_threshold("compact-model-v1")
                rendered = app.cli_info.format_provider_status("compact-model-v1")

            self.assertEqual(threshold, 40000)
            self.assertIn("auto_compact_threshold: 40000", rendered)
            self.assertIn("reservedOutputTokens: 7000", rendered)
            self.assertIn("autoCompactBuffer: 3000", rendered)

    def test_model_smoke_uses_current_model_without_tools(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="OK")
                )
            ]
        )
        with patch.object(app.provider_calls, "chat_completion_create", return_value=response) as create:
            result = app.provider_calls.run_model_smoke("qwen-3.6-35b", session_id="smoke-session", timeout_seconds=7.5)

        self.assertEqual(result, "OK")
        create.assert_called_once()
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["session_id"], "smoke-session")
        self.assertEqual(kwargs["model"], "qwen-3.6-35b")
        self.assertEqual(kwargs["temperature"], 0)
        self.assertEqual(kwargs["max_tokens"], 8)
        self.assertEqual(kwargs["timeout"], 7.5)
        self.assertNotIn("tools", kwargs)
        self.assertIn("Anvil Code model smoke check.", kwargs["messages"][1]["content"])

    def test_provider_retry_events_include_error_classification(self):
        class FakeResponse:
            status_code = 429
            headers = {"retry-after": "0"}

        class FakeProviderError(Exception):
            response = FakeResponse()

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                json.dumps({
                    "provider": {
                        "maxAttempts": 2,
                        "initialDelaySeconds": 0,
                        "maxDelaySeconds": 0,
                    }
                }),
                encoding="utf-8",
            )

            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.snapshot_store.time, "sleep", return_value=None), \
                 patch.object(
                     app.runtime_env.client.chat.completions,
                     "create",
                     side_effect=[FakeProviderError("rate limit reached"), "ok"],
                 ):
                result = app.provider_calls.chat_completion_create(session_id="provider-retry-session")

        self.assertEqual(result, "ok")

    def test_provider_failed_events_include_error_classification(self):
        class FakeResponse:
            status_code = 400
            headers = {}

        class FakeProviderError(Exception):
            response = FakeResponse()

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                json.dumps({"provider": {"maxAttempts": 1}}),
                encoding="utf-8",
            )

            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(
                     app.runtime_env.client.chat.completions,
                     "create",
                     side_effect=FakeProviderError("maximum context length exceeded"),
                 ):
                with self.assertRaises(FakeProviderError):
                    app.provider_calls.chat_completion_create(session_id="provider-failed-session")


    def test_media_blocks_are_pruned_for_context_overflow(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "input_file", "file": {"file_id": "file-123"}},
                ],
            },
            {"role": "assistant", "content": "ok"},
        ]

        result = app.compaction_run.prune_media_blocks_for_overflow(messages)

        self.assertEqual(result["pruned_blocks"], 2)
        self.assertEqual(result["pruned_messages"], 1)
        self.assertEqual(result["pruned_text_messages"], 0)
        self.assertEqual(result["pruned_text_chars"], 0)
        self.assertEqual(messages[0]["content"][0], {"type": "text", "text": "inspect this"})
        self.assertEqual(messages[0]["content"][1]["type"], "text")
        self.assertIn("image_url pruned", messages[0]["content"][1]["text"])
        self.assertEqual(messages[0]["content"][2]["type"], "text")
        self.assertIn("input_file pruned", messages[0]["content"][2]["text"])
        package_messages = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]},
        ]
        self.assertEqual(
            prune_media_blocks_for_overflow(package_messages),
            {"pruned_blocks": 1, "pruned_messages": 1, "pruned_text_messages": 0, "pruned_text_chars": 0},
        )
        self.assertIn("image_url pruned", package_messages[0]["content"][0]["text"])


    def test_text_content_is_pruned_for_context_overflow(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({"provider": {"overflowTextMaxChars": 12}}),
                encoding="utf-8",
            )
            messages = [
                {"role": "user", "content": "abcdefghijklmnopqrstuvwxyz"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "0123456789abcdefghijklmnopqrstuvwxyz"},
                    ],
                },
            ]
            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.compaction_run.prune_media_blocks_for_overflow(messages)

        self.assertEqual(result["pruned_blocks"], 0)
        self.assertEqual(result["pruned_messages"], 1)
        self.assertEqual(result["pruned_text_messages"], 2)
        self.assertGreater(result["pruned_text_chars"], 0)
        self.assertIn("text pruned during context-overflow recovery", messages[0]["content"])
        self.assertIn("text pruned during context-overflow recovery", messages[1]["content"][0]["text"])


    def test_chat_auto_continues_after_length_finish(self):
        class FakeUsage:
            prompt_tokens = 456

        class FakeDelta:
            def __init__(self, content):
                self.content = content
                self.tool_calls = None

        class FakeChoice:
            def __init__(self, content, finish_reason):
                self.delta = FakeDelta(content)
                self.finish_reason = finish_reason

        class FakeChunk:
            def __init__(self, content, finish_reason, usage=None):
                self.usage = usage
                self.choices = [FakeChoice(content, finish_reason)]

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "write a long answer"},
        ]

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(
                     app.provider_calls,
                     "chat_completion_create",
                     side_effect=[
                         [FakeChunk("part one", "length", FakeUsage())],
                         [FakeChunk("part two", "stop", FakeUsage())],
                     ],
                 ) as create_mock:
                prompt_tokens = app.chat_loop._chat(
                    messages,
                    "system",
                    model="qwen-3.6-35b",
                    session_id="auto-continue-session",
                    openai_tools=[],
                    quiet=True,
                )

        self.assertEqual(create_mock.call_count, 2)
        self.assertEqual(prompt_tokens, 456)
        self.assertEqual(messages[-3]["content"], "part one")
        self.assertIn("Continue exactly where you left off", messages[-2]["content"])
        self.assertEqual(messages[-1]["content"], "part two")

    def test_chat_recovers_reasoning_only_stream_with_non_stream_retry(self):
        class FakeStreamDelta:
            content = None
            reasoning = "I should answer, but this arrived on the reasoning channel."
            reasoning_content = None
            tool_calls = None

        class FakeStreamChoice:
            delta = FakeStreamDelta()
            finish_reason = "stop"

        class FakeStreamChunk:
            usage = None
            choices = [FakeStreamChoice()]

        class FakeMessage:
            content = "Recovered final answer."
            tool_calls = None

        class FakeChoice:
            message = FakeMessage()
            finish_reason = "stop"

        class FakeUsage:
            prompt_tokens = 111
            completion_tokens = 7
            total_tokens = 118

        class FakeResponse:
            choices = [FakeChoice()]
            usage = FakeUsage()

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "answer normally"},
        ]

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(
                     app.provider_calls,
                     "chat_completion_create",
                     side_effect=[[FakeStreamChunk()], FakeResponse()],
                 ) as create_mock:
                prompt_tokens = app.chat_loop._chat(
                    messages,
                    "system",
                    model="qwen-test",
                    session_id="reasoning-retry-session",
                    openai_tools=[],
                    quiet=True,
                )

        self.assertEqual(create_mock.call_count, 2)
        self.assertEqual(create_mock.call_args_list[0].kwargs["stream"], True)
        self.assertEqual(create_mock.call_args_list[1].kwargs["stream"], False)
        self.assertEqual(prompt_tokens, 111)
        self.assertEqual(messages[-1]["content"], "Recovered final answer.")

    def test_non_stream_response_extracts_tool_calls_for_reasoning_retry(self):
        function = SimpleNamespace(name="Read", arguments='{"path":"README.md"}')
        tool_call = SimpleNamespace(id="call_1", function=function)
        message = SimpleNamespace(content="", tool_calls=[tool_call])
        choice = SimpleNamespace(message=message, finish_reason="tool_calls")
        usage = SimpleNamespace(prompt_tokens=12, completion_tokens=3, total_tokens=15)
        response = SimpleNamespace(choices=[choice], usage=usage)

        content, tcs, finish_reason, prompt_tokens, completion_tokens, total_tokens = (
            app.chat_loop.extract_non_stream_assistant_response(response)
        )

        self.assertEqual(content, "")
        self.assertEqual(finish_reason, "tool_calls")
        self.assertEqual(prompt_tokens, 12)
        self.assertEqual(completion_tokens, 3)
        self.assertEqual(total_tokens, 15)
        self.assertEqual(tcs, [{"id": "call_1", "name": "Read", "args": '{"path":"README.md"}', "index": 0}])

    def test_chat_prints_blue_runtime_status_with_elapsed_times(self):
        class FakeUsage:
            prompt_tokens = 123

        class FakeDelta:
            content = "hello"
            tool_calls = None

        class FakeChoice:
            delta = FakeDelta()
            finish_reason = "stop"

        class FakeChunk:
            usage = FakeUsage()
            choices = [FakeChoice()]

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "say hello"},
        ]

        output = StringIO()
        with patch.object(app.config_store, "config_candidates", return_value=[]), \
             patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
             patch.object(app.provider_calls, "chat_completion_create", return_value=[FakeChunk()]), \
             patch("time.monotonic", side_effect=[10.0, 10.75, 12.49]), \
             redirect_stdout(output):
            prompt_tokens = app.chat_loop._chat(
                messages,
                "system",
                model="qwen-3.6-35b",
                openai_tools=[],
            )

        rendered = output.getvalue()
        self.assertEqual(prompt_tokens, 123)
        self.assertIn("THINKING", rendered)
        self.assertIn("STREAM", rendered)
        self.assertIn("first token after 0.8s", rendered)
        self.assertIn("DONE", rendered)
        self.assertIn("completed in 2.5s", rendered)
        self.assertIn("hello", rendered)


    def test_compaction_tail_preserves_recent_user_turns(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "recent request one"},
            {"role": "assistant", "content": "recent answer one"},
            {"role": "tool", "content": "tool output for recent one"},
            {"role": "user", "content": "recent request two"},
            {"role": "assistant", "content": "recent answer two"},
        ]

        tail = app.compaction_run.recent_tail_messages(messages, 2)
        source = app.compaction_run.summary_source_messages(messages, tail)

        self.assertEqual(
            [message["content"] for message in tail],
            [
                "recent request one",
                "recent answer one",
                "tool output for recent one",
                "recent request two",
                "recent answer two",
            ],
        )
        self.assertNotIn(messages[0], tail)
        self.assertEqual([message["content"] for message in source], ["system", "old request", "old answer"])

    def test_compaction_tail_keeps_available_user_turns(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "only request"},
            {"role": "assistant", "content": "only answer"},
        ]

        tail = app.compaction_run.recent_tail_messages(messages, 2)

        self.assertEqual(
            [message["content"] for message in tail],
            ["only request", "only answer"],
        )

    def test_compaction_summary_is_not_counted_as_recent_user_turn(self):
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "[이전 대화 요약]\nprior summary"},
            {"role": "assistant", "content": "이전 대화 내용을 확인했습니다. 계속 진행하겠습니다."},
            {"role": "user", "content": "new request"},
            {"role": "assistant", "content": "new answer"},
        ]

        tail = app.compaction_run.recent_tail_messages(messages, 2)
        prior_summaries, source = app.compaction_run.extract_prior_compaction_summaries(
            app.compaction_run.summary_source_messages(messages, tail)
        )

        self.assertEqual([message["content"] for message in tail], ["new request", "new answer"])
        self.assertEqual(prior_summaries, ["prior summary"])
        self.assertEqual([message["content"] for message in source], ["system", "이전 대화 내용을 확인했습니다. 계속 진행하겠습니다."])

    def test_compaction_tail_budget_trims_by_user_turn(self):
        tail = [
            {"role": "user", "content": "first " * 80},
            {"role": "assistant", "content": "first answer " * 80},
            {"role": "tool", "content": "first tool " * 80},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "second answer"},
        ]

        trimmed = app.compaction_run.trim_tail_to_token_budget(tail, 20)

        self.assertEqual(
            [message["content"] for message in trimmed],
            ["second", "second answer"],
        )

    def test_compaction_tail_budget_keeps_newest_messages_of_an_oversized_turn(self):
        tail = [
            {"role": "user", "content": "older"},
            {"role": "assistant", "content": "older answer"},
            {"role": "user", "content": "newest " * 100},
            {"role": "assistant", "content": "newest answer " * 100},
        ]

        trimmed = app.compaction_run.trim_tail_to_token_budget(tail, 10)

        # The newest message is always kept; the request it answers is restated
        # beside the summary by compact_conversation.
        self.assertEqual([message["content"] for message in trimmed], ["newest answer " * 100])

    def test_compaction_chains_prior_summary_into_summary_prompt(self):
        class FakeMessage:
            content = "updated summary"

        class FakeChoice:
            message = FakeMessage()

        class FakeResponse:
            choices = [FakeChoice()]

        captured = {}

        def fake_chat_completion_create(**kwargs):
            captured.update(kwargs)
            return FakeResponse()

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "[이전 대화 요약]\nprior summary"},
            {"role": "assistant", "content": "이전 대화 내용을 확인했습니다. 계속 진행하겠습니다."},
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "recent request"},
            {"role": "assistant", "content": "recent answer"},
        ]

        with tempfile.TemporaryDirectory() as runtime_dir:
            config_path = Path(runtime_dir) / "config.jsonc"
            config_path.write_text(
                json.dumps({"compaction": {"tailTurns": 1}}),
                encoding="utf-8",
            )
            with patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_chat_completion_create):
                compacted = app.compaction_run.compact_conversation(messages, "system", model="qwen-3.6-35b")

        summary_prompt = captured["messages"][1]["content"]
        self.assertIn("기존 압축 요약", summary_prompt)
        self.assertIn("[기존 요약 1]\nprior summary", summary_prompt)
        self.assertIn("[새로 요약할 대화]", summary_prompt)
        self.assertIn("[USER]: old request", summary_prompt)
        self.assertNotIn("[USER]: recent request", summary_prompt)
        self.assertEqual(compacted[1]["content"].splitlines()[0], "[이전 대화 요약]")
        self.assertEqual([message["content"] for message in compacted[-2:]], ["recent request", "recent answer"])

    def test_compaction_prunes_tool_output_in_summary_prompt(self):
        class FakeMessage:
            content = "summary after pruning"

        class FakeChoice:
            message = FakeMessage()

        class FakeResponse:
            choices = [FakeChoice()]

        captured = {}

        def fake_chat_completion_create(**kwargs):
            captured.update(kwargs)
            return FakeResponse()

        long_tool_output = "0123456789" * 20
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer"},
            {"role": "tool", "content": long_tool_output},
            {"role": "user", "content": "recent request"},
            {"role": "assistant", "content": "recent answer"},
        ]

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                # A summary budget this small forces tool output down to toolResultMaxChars.
                json.dumps({"compaction": {"tailTurns": 1, "toolResultMaxChars": 25, "summaryMaxTokens": 40}}),
                encoding="utf-8",
            )
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_chat_completion_create):
                app.compaction_run.compact_conversation(
                    messages,
                    "system",
                    model="qwen-3.6-35b",
                    session_id="tool-prune-compact-session",
                )

        summary_prompt = captured["messages"][1]["content"]
        self.assertIn("[TOOL]: 0123456789012345\n...[tool output pruned for compaction", summary_prompt)
        self.assertIn("]...\n23456789", summary_prompt)
        self.assertNotIn(long_tool_output, summary_prompt)
        self.assertEqual(messages[3]["content"], long_tool_output)

    def test_compaction_tool_output_pruning_can_be_disabled(self):
        rendered, pruned, omitted = app.compaction_run.compact_tool_result_text("abcdef", 0)

        self.assertEqual(rendered, "abcdef")
        self.assertFalse(pruned)
        self.assertEqual(omitted, 0)

    def test_compaction_summary_input_obeys_token_budget(self):
        class FakeMessage:
            content = "budgeted summary"

        class FakeChoice:
            message = FakeMessage()

        class FakeResponse:
            choices = [FakeChoice()]

        captured = {}

        def fake_chat_completion_create(**kwargs):
            captured.update(kwargs)
            return FakeResponse()

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old request " * 120},
            {"role": "assistant", "content": "old answer " * 120},
            {"role": "user", "content": "middle request " * 80},
            {"role": "assistant", "content": "middle answer " * 80},
            {"role": "user", "content": "recent request"},
            {"role": "assistant", "content": "recent answer"},
        ]

        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text(
                json.dumps({"compaction": {"tailTurns": 1, "summaryMaxTokens": 80}}),
                encoding="utf-8",
            )
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]), \
                 patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_chat_completion_create):
                app.compaction_run.compact_conversation(
                    messages,
                    "system",
                    model="qwen-3.6-35b",
                    session_id="summary-budget-session",
                )

        summary_prompt = captured["messages"][1]["content"]
        self.assertIn("older conversation omitted before compaction summary", summary_prompt)
        self.assertNotIn("old request old request old request", summary_prompt)
        self.assertIn("middle answer", summary_prompt)
        self.assertNotIn("recent request", summary_prompt)

    def test_compaction_uses_workspace_compaction_agent_settings(self):
        class FakeMessage:
            content = "agent summary"

        class FakeChoice:
            message = FakeMessage()

        class FakeResponse:
            choices = [FakeChoice()]

        captured = {}

        def fake_chat_completion_create(**kwargs):
            captured.update(kwargs)
            return FakeResponse()

        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old request"},
            {"role": "assistant", "content": "old answer"},
        ]

        with tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            extension = root / ".anvil-code"
            agent_dir = extension / "agent"
            agent_dir.mkdir(parents=True)
            (extension / "config.jsonc").write_text(
                json.dumps({"compaction": {"tailTurns": 0}}),
                encoding="utf-8",
            )
            (agent_dir / "compaction.md").write_text(
                """---
name: compaction
model: compact-model
temperature: 0.2
hidden: true
---
Workspace-specific compaction instructions.
""",
                encoding="utf-8",
            )

            with pushd(root), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.provider_calls, "chat_completion_create", side_effect=fake_chat_completion_create):
                compacted = app.compaction_run.compact_conversation(messages, "system", model="qwen-3.6-35b")

        self.assertEqual(captured["model"], "compact-model")
        self.assertEqual(captured["temperature"], 0.2)
        self.assertIn("dedicated compaction agent path", captured["messages"][0]["content"])
        self.assertIn("Workspace-specific compaction instructions.", captured["messages"][0]["content"])
        self.assertEqual(compacted[1]["content"].splitlines()[0], "[이전 대화 요약]")
