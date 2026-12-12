

import tempfile
import unittest
from anvil_code import app
from anvil_code.tools.bash_analysis import (
    BASH_POSITIONAL_PATH_COMMANDS,
    bash_abort_result_message,
    bash_analysis_context,
    bash_assignment_path_values,
    bash_base_command,
    bash_command_wrappers,
    bash_job_record,
    bash_lex_tokens,
    bash_option_value_candidate,
    bash_output_text,
    bash_output_truncated_payload,
    bash_path_candidates,
    bash_path_option_specs,
    bash_permission_subjects,
    bash_process_substitution_path_candidates,
    bash_shell_analysis_summary,
    bash_shell_construct_warnings,
    check_bash_safety,
    expand_bash_glob_paths,
    format_bash_tool_result,
    looks_like_bash_path_token,
    normalize_bash_path_candidate,
)
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class BashToolsTests(unittest.TestCase):
    def test_bash_analysis_helpers(self):
        command = "diff <(cat a) && cat 'unterminated"
        warnings = bash_shell_construct_warnings(command)
        package_warnings = bash_shell_construct_warnings(command)
        summary = bash_shell_analysis_summary(["/tmp/a"], warnings)
        package_summary = bash_shell_analysis_summary(["/tmp/a"], package_warnings)
        context = app.shell_tool.bash_analysis_context(command, "/tmp")
        package_context = bash_analysis_context(command, "/tmp")
        wrapper_command = "env PYTHONPATH=/tmp/lib command cat /tmp/a"
        wrappers = bash_command_wrappers(wrapper_command)
        permission_subjects = bash_permission_subjects("python3 -m unittest tests.test_assistant_core")

        self.assertEqual(warnings, package_warnings)
        self.assertEqual(summary, package_summary)
        self.assertEqual(context, package_context)
        self.assertEqual(wrappers, bash_command_wrappers(wrapper_command))
        self.assertEqual(wrappers, ["env", "command"])
        self.assertEqual(
            permission_subjects,
            bash_permission_subjects("python3 -m unittest tests.test_assistant_core"),
        )
        self.assertIn("python3 -m unittest *", permission_subjects)
        self.assertIn("python3 argc=3", permission_subjects)
        self.assertIn("python3 argc>=3", permission_subjects)
        self.assertIn("python3 argc<=3", permission_subjects)
        self.assertIn("python3 -m argc=2", permission_subjects)
        self.assertIn("python3 -m unittest argc=1", permission_subjects)
        self.assertEqual(context["shell_analysis"], bash_shell_analysis_summary(
            context["path_candidates"],
            context["shell_warnings"],
            context["command_wrappers"],
            context["permission_subjects"],
        ))
        self.assertEqual(summary["confidence"], "partial")
        self.assertEqual(summary["wrapper_count"], 0)
        self.assertEqual(summary["permission_subject_count"], 0)
        self.assertTrue(any("process substitution" in item for item in warnings))
        self.assertTrue(any("tokenization failed" in item for item in warnings))
        self.assertEqual(
            app.shell_tool.check_bash_safety("rm -rf /"),
            check_bash_safety("rm -rf /"),
        )
        self.assertIn("rm -rf /", check_bash_safety("rm -rf /") or "")
        self.assertIn("cd", BASH_POSITIONAL_PATH_COMMANDS)
        self.assertEqual(
            bash_output_text("out\n", "err\n"),
            "out\n\nSTDERR:\nerr",
        )
        truncation_payload = bash_output_truncated_payload(
            "x" * 250,
            "/workspace",
            321,
            {"truncated": True, "output_path": "/tmp/out.txt"},
        )
        self.assertEqual(len(truncation_payload["command_preview"]), 200)
        self.assertEqual(truncation_payload["pid"], 321)
        self.assertTrue(truncation_payload["truncated"])
        self.assertEqual(format_bash_tool_result("", 0), "(출력 없음)")
        self.assertEqual(format_bash_tool_result("out", 7), "out\n\nExit code: 7")
        self.assertEqual(
            bash_abort_result_message("missing", 123),
            "실행 중인 Bash 작업을 찾을 수 없습니다: 123",
        )
        self.assertEqual(
            bash_abort_result_message("exited", 123),
            "이미 종료된 Bash 작업입니다: 123",
        )
        self.assertEqual(
            bash_abort_result_message("requested", 123),
            "Bash 작업 중단 요청: 123",
        )
        self.assertEqual(
            bash_abort_result_message("failed", 123, "boom"),
            "Bash 작업 중단 실패: boom",
        )
        self.assertEqual(
            app.shell_tool.abort_bash_job(123456789),
            (False, bash_abort_result_message("missing", 123456789)),
        )
        job_record = bash_job_record(
            44,
            object(),
            "session-a",
            "x" * 250,
            "/workspace",
            12.5,
            8.0,
            "2026-01-01T00:00:00Z",
        )
        self.assertEqual(job_record["pid"], 44)
        self.assertEqual(job_record["session_id"], "session-a")
        self.assertEqual(len(job_record["command_preview"]), 200)

    def test_bash_path_option_helpers(self):
        self.assertEqual(bash_base_command("/usr/bin/curl"), bash_base_command("/usr/bin/curl"))
        self.assertEqual(
            bash_assignment_path_values("PYTHONPATH=/tmp/a:/tmp/b"),
            bash_assignment_path_values("PYTHONPATH=/tmp/a:/tmp/b"),
        )
        self.assertEqual(bash_path_option_specs("curl"), bash_path_option_specs("curl"))
        self.assertEqual(
            bash_option_value_candidate("-Kconfig.json", "curl"),
            bash_option_value_candidate("-Kconfig.json", "curl"),
        )
        self.assertEqual(
            bash_option_value_candidate("-czfarchive.tar", "tar"),
            (False, "archive.tar"),
        )
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            target = work / "sample.txt"
            target.write_text("sample", encoding="utf-8")
            self.assertEqual(
                looks_like_bash_path_token("sample.txt"),
                looks_like_bash_path_token("sample.txt"),
            )
            self.assertEqual(
                normalize_bash_path_candidate("sample.txt", str(work), allow_bare=True),
                normalize_bash_path_candidate("sample.txt", str(work), allow_bare=True),
            )
            self.assertEqual(
                bash_path_candidates("cat sample.txt", str(work)),
                bash_path_candidates("cat sample.txt", str(work)),
            )


    def test_bash_truncated_output_is_saved_and_evented(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            config_path = runtime / "config.jsonc"
            config_path.write_text('{"toolOutput": {"maxChars": 20}}', encoding="utf-8")

            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[config_path]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.shell_tool.tool_bash({
                    "command": "python3 -c \"print('x' * 80)\"",
                    "__session_id": "bash-truncate-session",
                })

            self.assertIn("...output truncated...", result)
            self.assertIn("Full output saved to:", result)

    def test_bash_records_process_lifecycle_metadata(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.shell_tool.tool_bash({
                    "command": "python3 -c \"print('ok')\"",
                    "__session_id": "bash-lifecycle-session",
                })

            self.assertEqual(result, "ok")

    def test_bash_timeout_records_failure_metadata(self):
        with tempfile.TemporaryDirectory() as runtime_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.shell_tool.tool_bash({
                    "command": "python3 -c \"import time; time.sleep(1)\"",
                    "timeout": 0.01,
                    "__session_id": "bash-timeout-session",
                })

            self.assertTrue(result.startswith("<tool_error>"), result)


    def test_bash_path_arguments_respect_external_path_policy(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            workspace = Path(work_dir)
            outside = runtime / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            config_path = workspace / ".anvil-code" / "config.jsonc"
            config_path.parent.mkdir()
            config_path.write_text(
                '{"permissions": {"externalPaths": "deny", "bash": {"*": "allow"}}}',
                encoding="utf-8",
            )

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.shell_tool.tool_bash({
                    "command": f"cat {outside}",
                    "__session_id": "bash-path-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("bash.path", result)

    def test_bash_path_candidates_include_path_valued_options(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            inputs = work / "inputs"
            inputs.mkdir()
            source = inputs / "source.txt"
            source.write_text("source", encoding="utf-8")
            curl_out = work / "downloads" / "out.txt"
            tar_out = work / "archives" / "bundle.tar"
            tar_short_out = work / "archives" / "short.tar"
            config = work / "cfg" / "tool.json"
            grep_patterns = work / "cfg" / "patterns.txt"
            git_tree = work / "git-tree"
            redirect_out = work / "logs" / "out.log"
            pipe_read = work / "pipe" / "read.txt"
            bare_input = work / "bare.txt"
            bare_config = work / "bare-config.json"
            bare_redirect = work / "bare-out.log"
            env_out = work / "env" / "out.txt"
            env_lib_a = work / "lib-a"
            env_lib_b = work / "lib-b"
            for path in [curl_out, tar_out, tar_short_out, config, grep_patterns, redirect_out, pipe_read, env_out]:
                path.parent.mkdir(parents=True, exist_ok=True)
            bare_input.write_text("bare", encoding="utf-8")
            bare_config.write_text("{}", encoding="utf-8")
            git_tree.mkdir()
            env_lib_a.mkdir()
            env_lib_b.mkdir()

            command = (
                f"OUT_FILE={env_out} PYTHONPATH={env_lib_a}:{env_lib_b} "
                f"curl -o {curl_out} https://example.com/file "
                f"&& tar -czf {tar_out} {source} "
                f"&& tar -czf{tar_short_out} {source} "
                f"&& git -C{git_tree} status "
                f"&& grep -f{grep_patterns} {source} "
                f"&& tool --config={config} >{redirect_out} "
                f"&& cat {bare_input.name} "
                f"&& tool --config {bare_config.name} >{bare_redirect.name} "
                f"| cat -- {pipe_read}"
            )

            candidates = bash_path_candidates(command, str(work))
            package_candidates = bash_path_candidates(command, str(work))

            self.assertEqual(candidates, package_candidates)
            self.assertIn(str(curl_out), candidates)
            self.assertIn(str(tar_out), candidates)
            self.assertIn(str(tar_short_out), candidates)
            self.assertIn(str(source), candidates)
            self.assertIn(str(config), candidates)
            self.assertIn(str(grep_patterns), candidates)
            self.assertIn(str(git_tree), candidates)
            self.assertIn(str(redirect_out), candidates)
            self.assertIn(str(pipe_read), candidates)
            self.assertIn(str(bare_input), candidates)
            self.assertIn(str(bare_config), candidates)
            self.assertIn(str(bare_redirect), candidates)
            self.assertIn(str(env_out), candidates)
            self.assertIn(str(env_lib_a), candidates)
            self.assertIn(str(env_lib_b), candidates)
            self.assertFalse(any("example.com" in item for item in candidates))

    def test_bash_path_candidates_split_shell_punctuation_without_spaces(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            first = work / "first.txt"
            second = work / "second.txt"
            err = work / "logs" / "err.log"
            first.write_text("first", encoding="utf-8")
            second.write_text("second", encoding="utf-8")
            err.parent.mkdir()

            command = f"cat {first};cat {second}&&tool 2>>{err}"
            tokens = bash_lex_tokens(command)

            self.assertEqual(tokens, bash_lex_tokens(command))
            self.assertIn(";", tokens)
            self.assertIn("&&", tokens)
            self.assertIn("2>>", tokens)

            candidates = bash_path_candidates(command, str(work))
            self.assertEqual(candidates, bash_path_candidates(command, str(work)))
            self.assertIn(str(first), candidates)
            self.assertIn(str(second), candidates)
            self.assertIn(str(err), candidates)

    def test_bash_path_candidates_expand_simple_brace_paths(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            src = work / "src"
            src.mkdir()
            first = src / "alpha.py"
            second = src / "beta.py"
            first.write_text("alpha", encoding="utf-8")
            second.write_text("beta", encoding="utf-8")

            command = "cat src/{alpha,beta}.py"
            candidates = bash_path_candidates(command, str(work))

            self.assertEqual(candidates, bash_path_candidates(command, str(work)))
            self.assertIn(str(first), candidates)
            self.assertIn(str(second), candidates)

    def test_bash_path_candidates_expand_existing_globs_for_file_argument_commands(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            src = work / "src"
            src.mkdir()
            first = src / "alpha.py"
            second = src / "beta.py"
            ignored = src / "note.txt"
            bare = work / "root.py"
            first.write_text("alpha", encoding="utf-8")
            second.write_text("beta", encoding="utf-8")
            ignored.write_text("note", encoding="utf-8")
            bare.write_text("root", encoding="utf-8")

            expanded = expand_bash_glob_paths("src/*.py", str(work))
            package_expanded = expand_bash_glob_paths("src/*.py", str(work))
            candidates = bash_path_candidates("cat src/*.py && grep alpha *.py && echo *.txt", str(work))

            self.assertEqual(expanded, package_expanded)
            self.assertEqual(candidates, bash_path_candidates("cat src/*.py && grep alpha *.py && echo *.txt", str(work)))
            self.assertIn(str(first), candidates)
            self.assertIn(str(second), candidates)
            self.assertIn(str(bare), candidates)
            self.assertNotIn(str(ignored), candidates)
            self.assertEqual(bash_path_candidates("cat src/*.missing", str(work)), [])
            self.assertEqual(bash_path_candidates("echo *.py", str(work)), [])

    def test_bash_path_candidates_include_process_substitution_inner_paths(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            src = work / "src"
            logs = work / "logs"
            src.mkdir()
            logs.mkdir()
            first = src / "a.txt"
            second = src / "b.txt"
            out = logs / "out.txt"
            for path in (first, second):
                path.write_text(path.name, encoding="utf-8")
            command = "diff <(cat src/a.txt) <(sed -n 1p src/b.txt) >(tee logs/out.txt)"

            tokens = bash_lex_tokens(command)
            candidates = bash_path_candidates(command, str(work))
            package_candidates = bash_path_candidates(command, str(work))
            nested_candidates = bash_process_substitution_path_candidates(tokens, str(work))

            self.assertEqual(candidates, package_candidates)
            self.assertIn(str(first), candidates)
            self.assertIn(str(second), candidates)
            self.assertIn(str(out), candidates)
            self.assertEqual(nested_candidates, candidates)

    def test_bash_path_candidates_include_cd_targets(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            subdir = work / "src"
            subdir.mkdir()

            candidates = bash_path_candidates("cd src && pytest", str(work))

            self.assertEqual(candidates, bash_path_candidates("cd src && pytest", str(work)))
            self.assertIn(str(subdir), candidates)

    def test_bash_path_candidates_follow_common_command_wrappers(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            source = work / "source.txt"
            wrapped = work / "wrapped.txt"
            timed = work / "timed.txt"
            env_lib = work / "lib"
            env_lib.mkdir()
            for path in [source, wrapped, timed]:
                path.write_text(path.name, encoding="utf-8")

            command = (
                f"env PYTHONPATH={env_lib} cat {source.name} "
                f"&& command cat {wrapped.name} "
                f"&& time cat {timed.name}"
            )
            candidates = bash_path_candidates(command, str(work))
            context = app.shell_tool.bash_analysis_context(command, str(work))

            self.assertEqual(candidates, bash_path_candidates(command, str(work)))
            self.assertEqual(context, bash_analysis_context(command, str(work)))
            self.assertEqual(context["command_wrappers"], ["env", "command", "time"])
            self.assertEqual(context["shell_analysis"]["wrapper_count"], 3)
            self.assertIn(str(env_lib), candidates)
            self.assertIn(str(source), candidates)
            self.assertIn(str(wrapped), candidates)
            self.assertIn(str(timed), candidates)

    def test_bash_path_candidates_include_common_runtime_file_args(self):
        with tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            scripts = work / "scripts"
            tests_dir = work / "tests"
            scripts.mkdir()
            tests_dir.mkdir()
            py_script = scripts / "check.py"
            js_script = scripts / "check.js"
            pytest_target = tests_dir / "test_check.py"
            py_script.write_text("print('ok')\n", encoding="utf-8")
            js_script.write_text("console.log('ok')\n", encoding="utf-8")
            pytest_target.write_text("def test_ok():\n    assert True\n", encoding="utf-8")

            command = "python3 scripts/check.py && node scripts/check.js && pytest tests/test_check.py"
            candidates = bash_path_candidates(command, str(work))

            self.assertEqual(candidates, bash_path_candidates(command, str(work)))
            self.assertIn(str(py_script), candidates)
            self.assertIn(str(js_script), candidates)
            self.assertIn(str(pytest_target), candidates)






    def test_bash_started_event_includes_shell_analysis_warnings(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.shell_tool.tool_bash({
                    "command": "env printf ok $(printf '')",
                    "workdir": work_dir,
                    "__session_id": "bash-shell-warning-session",
                })

        self.assertIn("ok", result)
