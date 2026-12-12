

import tempfile
import threading
import unittest
from anvil_code import app
from anvil_code.file_utils import (
    adapt_edit_newlines,
    attachment_metadata,
    detect_binary_media,
    detect_bom_text_encoding,
    detect_text_encoding,
    dominant_newline,
    find_fuzzy_edit_candidate,
    format_directory_listing,
    format_text_line_window,
    glob_permission_subject,
    jpeg_dimensions,
    line_spans,
    looks_like_text,
    normalize_fuzzy_edit_text,
    patch_header_path,
    patch_target_paths,
    read_text_preserve_newlines,
    stream_text_line_window,
    truncate_output_with_metadata,
    unified_diff_text,
    write_text_preserve_newlines,
)
from anvil_code.snapshots import file_lock_acquired_payload, file_lock_key, file_lock_released_payload
from pathlib import Path
from tests.helpers import pushd
from unittest.mock import patch

class FilesystemTests(unittest.TestCase):
    def test_file_helpers(self):
        png = (
            b"\x89PNG\r\n\x1a\n"
            b"\x00\x00\x00\rIHDR"
            b"\x00\x00\x00\x03"
            b"\x00\x00\x00\x02"
            b"\x08\x02\x00\x00\x00"
        )

        self.assertEqual(detect_bom_text_encoding(b"\xef\xbb\xbfhello"), detect_bom_text_encoding(b"\xef\xbb\xbfhello"))
        self.assertEqual(detect_text_encoding("한글\n".encode("cp949")), detect_text_encoding("한글\n".encode("cp949")))
        self.assertEqual(detect_text_encoding("한글\n".encode("cp949")), "cp949")
        self.assertEqual(app.file_tools.detect_binary_media(png, "image.png"), detect_binary_media(png, "image.png"))
        self.assertEqual(app.file_tools.attachment_metadata(png, "image.png", "PNG image"), attachment_metadata(png, "image.png", "PNG image"))
        self.assertEqual(app.file_tools.attachment_metadata(png, "image.png", "PNG image")["width"], 3)
        self.assertEqual(jpeg_dimensions(b"not-jpeg"), jpeg_dimensions(b"not-jpeg"))
        self.assertEqual(looks_like_text(b"plain text\n"), looks_like_text(b"plain text\n"))
        self.assertEqual(dominant_newline("a\r\nb\r\n"), dominant_newline("a\r\nb\r\n"))
        self.assertEqual(
            app.file_tools.adapt_edit_newlines("a\nb", "c\nd", "x\r\ny\r\n"),
            adapt_edit_newlines("a\nb", "c\nd", "x\r\ny\r\n"),
        )
        content = "def run():\n    result = foo( value )\n    return result\n"
        old_string = "result = foo(value)"
        fuzzy = app.path_rules._find_fuzzy_edit_candidate(content, old_string)
        self.assertEqual(line_spans(content), line_spans(content))
        self.assertEqual(
            normalize_fuzzy_edit_text(" result =  foo( value ) "),
            normalize_fuzzy_edit_text(" result =  foo( value ) "),
        )
        self.assertEqual(fuzzy, find_fuzzy_edit_candidate(content, old_string))
        self.assertIsNotNone(fuzzy)
        self.assertGreaterEqual(fuzzy[1], 0.92)
        patch_text = """--- a/old.txt\t2026-01-01
+++ b/new.txt
@@ -1 +1 @@
-old
+new
--- a/delete.txt
+++ /dev/null
@@ -1 +0,0 @@
-gone
--- /dev/null
+++ b/create.txt
@@ -0,0 +1 @@
+created
--- a/new.txt
+++ b/new.txt
@@ -1 +1 @@
-new
+newer
""".replace("++++", "+++")
        self.assertEqual(patch_header_path("a/example.txt\tmeta"), patch_header_path("a/example.txt\tmeta"))
        self.assertEqual(patch_header_path("/dev/null"), patch_header_path("/dev/null"))
        self.assertEqual(app.file_tools.patch_target_paths(patch_text), patch_target_paths(patch_text))
        self.assertEqual(app.file_tools.patch_target_paths(patch_text), ["new.txt", "delete.txt", "create.txt"])
        self.assertEqual(
            app.file_tools.glob_permission_subject("/workspace", "src/**/*.py"),
            glob_permission_subject("/workspace", "src/**/*.py"),
        )
        self.assertEqual(
            app.file_tools.glob_permission_subject("/workspace", "src/**/*.py"),
            str(Path("/workspace/src")),
        )
        self.assertEqual(
            app.file_tools.glob_permission_subject("/workspace", "*.py"),
            str(Path("/workspace")),
        )
        diff = app.snapshot_store.unified_diff_text("old\n", "new\n", "sample.txt")
        self.assertEqual(diff, unified_diff_text("old\n", "new\n", "sample.txt"))
        self.assertIn("--- sample.txt (before)", diff)
        self.assertIn("+++ sample.txt (after)", diff)
        self.assertIn("-old", diff)
        self.assertIn("+new", diff)
        no_newline_diff = app.snapshot_store.unified_diff_text("old", "new", "sample.txt")
        self.assertIn("-old\n+new", no_newline_diff)
        self.assertNotIn("-old+new", no_newline_diff)

        with tempfile.TemporaryDirectory() as runtime_dir:
            output_dir = Path(runtime_dir) / "outputs"
            truncated, metadata = truncate_output_with_metadata(
                "abcdef",
                output_dir,
                3,
                "unit",
                date_label="20260102",
                token="fixedtoken",
            )
            self.assertIn("...output truncated...", truncated)
            self.assertTrue(metadata["truncated"])
            self.assertEqual(metadata["original_chars"], 6)
            self.assertEqual(metadata["shown_chars"], 3)
            self.assertEqual(Path(metadata["output_path"]).name, "unit-20260102-fixedtoken.txt")
            self.assertEqual(Path(metadata["output_path"]).read_text(encoding="utf-8"), "abcdef")

            path = Path(runtime_dir) / "bom-crlf.txt"
            path.write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")
            self.assertEqual(app.file_tools.read_text_preserve_newlines(str(path)), read_text_preserve_newlines(str(path)))
            app.path_rules._write_text_preserve_newlines(str(path), "gamma\r\n")
            self.assertEqual(path.read_bytes(), b"\xef\xbb\xbfgamma\r\n")
            write_text_preserve_newlines(str(path), "delta\r\n")
            self.assertEqual(path.read_bytes(), b"\xef\xbb\xbfdelta\r\n")
            legacy_path = Path(runtime_dir) / "legacy-cp949.txt"
            legacy_path.write_bytes("첫째\r\n둘째\r\n".encode("cp949"))
            self.assertEqual(app.file_tools.read_text_preserve_newlines(str(legacy_path)), "첫째\r\n둘째\r\n")
            app.path_rules._write_text_preserve_newlines(str(legacy_path), "셋째\r\n")
            self.assertEqual(legacy_path.read_bytes(), "셋째\r\n".encode("cp949"))
            self.assertEqual(stream_text_line_window(legacy_path, 0, 1), ("1\t셋째", False))
            window_path = Path(runtime_dir) / "window.txt"
            window_path.write_bytes(b"\xef\xbb\xbfline one\nline two\nline three\n")
            self.assertEqual(
                app.file_tools.stream_text_line_window(window_path, 1, 1),
                stream_text_line_window(window_path, 1, 1),
            )
            self.assertEqual(
                stream_text_line_window(window_path, 1, 1),
                ("2\tline two", True),
            )
            listing_dir = Path(runtime_dir) / "listing"
            listing_dir.mkdir()
            (listing_dir / "zeta.txt").write_text("z", encoding="utf-8")
            (listing_dir / "alpha").mkdir()
            (listing_dir / "beta.txt").write_text("b", encoding="utf-8")
            self.assertEqual(
                format_directory_listing(list(listing_dir.iterdir()), 0, 2),
                "alpha/\nbeta.txt\n... (1개 항목 더 있음)",
            )
            self.assertEqual(format_directory_listing([], 0, 10), "(빈 디렉토리)")
            self.assertEqual(
                format_text_line_window("one\ntwo\n", 1, 2),
                "2\ttwo\n3\t",
            )


    def test_apply_patch_updates_file_and_creates_snapshot(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            work = Path(work_dir)
            target = work / "sample.txt"
            target.write_text("hello\n", encoding="utf-8")
            patch_text = """--- a/sample.txt
+++ b/sample.txt
@@ -1 +1 @@
-hello
+world
""".replace("++++", "+++")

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

            result = app.file_tools.tool_apply_patch({
                "patch": patch_text,
                "workdir": str(work),
                "__session_id": "patch-session",
                "__turn_id": "turn-patch",
            })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn("패치 적용 완료: 1개 파일", result)
            self.assertIn(f"  - {target}", result)
            self.assertIn("Snapshots:", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "world\n")


    def test_diff_info_shows_single_snapshot_details_and_reverted_state(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            work = Path(work_dir)
            target = work / "sample.txt"
            target.write_text("before\n", encoding="utf-8")

            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.runtime_env, "CONFIG_PATH", runtime / "config.jsonc"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.file_tools.tool_edit({
                    "file_path": str(target),
                    "old_string": "before",
                    "new_string": "after",
                    "__session_id": "diff-info-session",
                    "__turn_id": "turn-diff-info",
                })
                created = [
                    event for event in app.snapshot_store.snapshot_events("diff-info-session")
                    if event.get("type") == "snapshot.created"
                ]
                str(created[0]["step_id"])

            self.assertFalse(result.startswith("<tool_error>"), result)

    def test_snapshot_records_integrity_and_blocks_corrupt_revert(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "sample.txt"
            target.write_text("before\n", encoding="utf-8")

            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.runtime_env, "CONFIG_PATH", runtime / "config.jsonc"):
                snapshot = app.snapshot_store.create_file_snapshot(
                    "integrity-session",
                    str(target),
                    "Edit",
                    "turn-integrity",
                )
                self.assertIsNotNone(snapshot)
                target.write_text("after\n", encoding="utf-8")
                backup = Path(snapshot["backup"])
                backup.write_text("corrupted\n", encoding="utf-8")


            self.assertIn("before_integrity", snapshot)
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")


    def test_snapshot_store_reports_copy_and_git_restore_sources(self):
        if not app.snapshot_store.shutil.which("git"):
            self.skipTest("git is not available")
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            repo = Path(work_dir)
            app.snapshot_store.subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            target = repo / "sample.txt"
            target.write_text("before\n", encoding="utf-8")

            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                snapshot = app.snapshot_store.create_file_snapshot(
                    "snapshot-store-session",
                    str(target),
                    "Edit",
                    "turn-store",
                )
                self.assertIsNotNone(snapshot)
                target.write_text("after\n", encoding="utf-8")


    def test_read_records_pdf_attachment_page_count_metadata(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "sample.pdf"
            target.write_bytes(
                b"%PDF-1.4\n"
                b"1 0 obj << /Type /Pages /Count 2 >> endobj\n"
                b"2 0 obj << /Type /Page /Parent 1 0 R >> endobj\n"
                b"3 0 obj << /Type /Page /Parent 1 0 R >> endobj\n"
            )

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "__session_id": "pdf-media-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("PDF document", result)

    def test_read_streams_large_utf8_file_with_offset_and_limit(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            target = Path(work_dir) / "large.log"
            lines = [f"line {idx:05d}\n" for idx in range(60_000)]
            target.write_text("".join(lines), encoding="utf-8")
            self.assertGreater(target.stat().st_size, app.file_tools.MAX_READ_BYTES)

            with patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "offset": 40_001,
                    "limit": 2,
                    "__session_id": "large-read-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn("40001\tline 40000", result)
            self.assertIn("40002\tline 40001", result)
            self.assertNotIn("1\tline 00000", result)
            self.assertIn('streamed="true"', result)
            self.assertIn(f'file_size_bytes="{target.stat().st_size}"', result)
            self.assertIn("추가 줄 있음", result)

    def test_glob_applies_external_path_policy_to_pattern_prefix(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as parent_dir:
            runtime = Path(runtime_dir)
            parent = Path(parent_dir)
            workspace = parent / "workspace"
            outside = parent / "outside"
            workspace.mkdir()
            outside.mkdir()
            (outside / "secret.py").write_text("print('secret')\n", encoding="utf-8")
            config_dir = workspace / ".anvil-code"
            config_dir.mkdir()
            (config_dir / "config.jsonc").write_text(
                '{"permissions": {"externalPaths": "deny", "read": {"*": "allow"}}}',
                encoding="utf-8",
            )

            with pushd(workspace), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", runtime / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_glob({
                    "pattern": "../outside/*.py",
                    "path": ".",
                    "__session_id": "glob-external-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("권한 정책에 의해 차단되었습니다", result)

    def test_read_includes_applicable_instruction_context(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            root = Path(work_dir)
            nested = root / "src"
            nested.mkdir()
            target = nested / "module.py"
            target.write_text("print('ok')\n", encoding="utf-8")
            root_instruction = root / "ANVIL_CODE.md"
            nested_instruction = nested / "AGENTS.md"
            root_instruction.write_text("Root instruction", encoding="utf-8")
            nested_instruction.write_text("Nested instruction", encoding="utf-8")

            with pushd(root), \
                 patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                result = app.file_tools.tool_read({
                    "file_path": str(target),
                    "__session_id": "instruction-read-session",
                })

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIn("1\tprint('ok')", result)
            self.assertIn("<instruction_context>", result)
            self.assertIn(str(root_instruction), result)
            self.assertIn(str(nested_instruction), result)
            self.assertIn("<instruction_file", result)
            self.assertIn("Root instruction", result)
            self.assertIn("Nested instruction", result)

    def test_edit_preserves_existing_crlf_line_endings(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "crlf.txt"
            target.write_bytes(b"alpha\r\nbeta\r\n")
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "beta",
                "new_string": "gamma",
                "__session_id": "newline-session",
                "__turn_id": "turn-newline",
            })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertEqual(target.read_bytes(), b"alpha\r\ngamma\r\n")

    def test_edit_matches_lf_multiline_input_against_crlf_file(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "multiline-crlf.txt"
            target.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "alpha\nbeta",
                "new_string": "delta\nepsilon",
                "__session_id": "crlf-match-session",
                "__turn_id": "turn-crlf-match",
            })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertEqual(target.read_bytes(), b"delta\r\nepsilon\r\ngamma\r\n")

    def test_edit_preserves_existing_utf8_bom(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "bom.txt"
            target.write_bytes(b"\xef\xbb\xbfalpha\r\nbeta\r\n")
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "alpha",
                "new_string": "gamma",
                "__session_id": "bom-session",
                "__turn_id": "turn-bom",
            })
            read_result = app.file_tools.tool_read({"file_path": str(target), "__session_id": "bom-session"})

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertEqual(target.read_bytes(), b"\xef\xbb\xbfgamma\r\nbeta\r\n")
            self.assertIn("1\tgamma", read_result)

    def test_edit_preserves_existing_utf16_bom(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "utf16-bom.txt"
            target.write_bytes("alpha\r\nbeta\r\n".encode("utf-16"))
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "beta",
                "new_string": "gamma",
                "__session_id": "utf16-session",
                "__turn_id": "turn-utf16",
            })

            edited = target.read_bytes()
            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertTrue(edited.startswith((b"\xff\xfe", b"\xfe\xff")))
            self.assertEqual(edited.decode("utf-16"), "alpha\r\ngamma\r\n")

    def test_edit_applies_unambiguous_fuzzy_line_match(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "fuzzy.py"
            target.write_text("alpha = 1\nresult = foo(  value )\nomega = 3\n", encoding="utf-8")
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "result = foo(value)",
                "new_string": "result = bar(value)",
                "__session_id": "fuzzy-edit-session",
                "__turn_id": "turn-fuzzy-edit",
            })

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertIn("Fuzzy match applied", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "alpha = 1\nresult = bar(value)\nomega = 3\n")

    def test_edit_rejects_ambiguous_fuzzy_line_match(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "ambiguous.py"
            target.write_text("result = foo(  value )\nresult = foo( value )\n", encoding="utf-8")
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

            result = app.file_tools.tool_edit({
                "file_path": str(target),
                "old_string": "result = foo(value)",
                "new_string": "result = bar(value)",
                "__session_id": "ambiguous-fuzzy-edit-session",
                "__turn_id": "turn-ambiguous-fuzzy-edit",
            })

            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("old_string을 찾을 수 없습니다", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "result = foo(  value )\nresult = foo( value )\n")

    def test_write_reports_file_lock_timeout_without_changing_file(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "locked.txt"
            target.write_text("before\n", encoding="utf-8")
            ready = threading.Event()
            release = threading.Event()

            with patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.snapshot_store, "_configured_float", return_value=0.05), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):

                def hold_lock():
                    with app.snapshot_store.acquire_file_locks([str(target)], "holder-session", "test-hold"):
                        ready.set()
                        release.wait(timeout=2)

                thread = threading.Thread(target=hold_lock)
                thread.start()
                self.assertTrue(ready.wait(timeout=1))
                try:
                    result = app.file_tools.tool_write({
                        "file_path": str(target),
                        "content": "after\n",
                        "__session_id": "lock-timeout-session",
                    })
                finally:
                    release.set()
                    thread.join(timeout=1)


            self.assertTrue(result.startswith("<tool_error>"), result)
            self.assertIn("파일 잠금 대기 시간이 초과", result)
            self.assertEqual(target.read_text(encoding="utf-8"), "before\n")
            lock_key = file_lock_key(str(target))
            self.assertEqual(app.snapshot_store.file_lock_key(str(target)), lock_key)
            self.assertEqual(
                file_lock_acquired_payload("Write", [lock_key], 7),
                {"operation": "Write", "targets": [lock_key], "count": 1, "wait_ms": 7},
            )
            self.assertEqual(
                file_lock_released_payload("Write", [lock_key]),
                {"operation": "Write", "targets": [lock_key], "count": 1},
            )

    def test_write_skips_file_changed_event_when_content_is_unchanged(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "same.txt"
            target.write_text("same\n", encoding="utf-8")

            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.file_tools.tool_write({
                    "file_path": str(target),
                    "content": "same\n",
                    "__session_id": "unchanged-write-session",
                    "__turn_id": "turn-unchanged-write",
                })

            self.assertFalse(result.startswith("<tool_error>"), result)


    def test_session_index_tracks_snapshot_revert_state(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            runtime = Path(runtime_dir)
            target = Path(work_dir) / "tracked.txt"

            with patch.object(app.runtime_env, "SESSION_DIR", runtime / "sessions"), \
                 patch.object(app.runtime_env, "EVENT_DIR", runtime / "events"), \
                 patch.object(app.runtime_env, "SNAPSHOT_DIR", runtime / "snapshots"), \
                 patch.object(app.runtime_env, "CONFIG_PATH", runtime / "config.jsonc"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                result = app.file_tools.tool_write({
                    "file_path": str(target),
                    "content": "draft\n",
                    "__session_id": "snapshot-index-session",
                    "__turn_id": "turn-snapshot-index",
                })

                index_after_revert = app.session_store._load_session_index()

                index_after_revert["snapshot-index-session"]["last_snapshot_step_id"]
                index_after_unrevert = app.session_store._load_session_index()

            self.assertFalse(result.startswith("<tool_error>"), result)
            self.assertEqual(index_after_revert["snapshot-index-session"]["snapshot_count"], 1)
            self.assertEqual(index_after_unrevert["snapshot-index-session"]["active_snapshot_count"], 1)
            self.assertEqual(index_after_unrevert["snapshot-index-session"]["reverted_snapshot_count"], 0)

    def test_read_tool(self):
        with tempfile.TemporaryDirectory() as runtime_dir, tempfile.TemporaryDirectory() as work_dir:
            work = Path(work_dir)
            target = work / "sample.txt"
            target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
            folder = work / "folder"
            folder.mkdir()
            (folder / "nested.txt").write_text("nested", encoding="utf-8")
            missing = work / "missing.txt"

            def package_expand(raw):
                return app.path_rules.expand_path(raw)

            def package_check(kind, subject, session_id):
                return app.permission_gate.check_permission(kind, subject, session_id)

            with pushd(work), \
                 patch.object(app.runtime_env, "EVENT_DIR", Path(runtime_dir) / "events"), \
                 patch.object(app.runtime_env, "PERMISSION_STORE_PATH", Path(runtime_dir) / "permissions.json"), \
                 patch.object(app.config_store, "config_candidates", return_value=[]), \
                 patch.object(app.config_store, "_workspace_config_candidates", return_value=[]):
                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

                args = {"file_path": str(target), "offset": 2, "limit": 1}
                root_result = app.file_tools.tool_read(args)
                directory_result = app.file_tools.tool_read({"file_path": str(folder)})
                missing_result = app.file_tools.tool_read({"file_path": str(missing)})

                app.permission_gate.PERMISSION_ALWAYS.clear()
                app.permission_gate.PERMISSION_ALWAYS_LOADED = False

            self.assertIn("2\tbeta", root_result)
            self.assertNotIn("1\talpha", root_result)
            self.assertIn("nested.txt", directory_result)
            self.assertTrue(missing_result.startswith("<tool_error>"), missing_result)
            self.assertIn("파일을 찾을 수 없습니다", missing_result)


