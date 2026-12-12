"""Read, Write, Edit and Grep: bounds, the read-before-edit rule, documents, rewinding changes."""
from __future__ import annotations

import json
from unittest.mock import patch
import pytest
from anvil_code import app
import time
import zipfile
from anvil_code.document_text import DocumentReadError, document_text
import os
from anvil_code.image_input import ImageAttachment
from anvil_code.ocr_client import OcrConfig, OcrResult, augment_prompt_with_ocr
import shutil

os.environ.setdefault("OPENAI_API_KEY", "test-key")


@pytest.fixture
def workspace_with_file(workspace):
    (workspace / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    return workspace


@pytest.mark.edit_guard
def test_edit_requires_reading_the_file_first(runtime):
    target = runtime / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")
    call = {"file_path": str(target), "old_string": "x = 1", "new_string": "x = 2", "__session_id": "guard"}
    refused = app.file_tools.tool_edit(dict(call))
    assert refused.startswith("<tool_error>") and "Read" in refused
    assert target.read_text(encoding="utf-8") == "x = 1\n"
    app.file_tools.tool_read({"file_path": str(target), "__session_id": "guard"})
    assert not app.file_tools.tool_edit(dict(call)).startswith("<tool_error>")
    assert target.read_text(encoding="utf-8") == "x = 2\n"
    # Its own write counts as seen, so a follow-up edit needs no second read.
    again = {**call, "old_string": "x = 2", "new_string": "x = 3"}
    assert not app.file_tools.tool_edit(again).startswith("<tool_error>")


@pytest.mark.edit_guard
def test_edit_is_refused_when_the_file_changed_after_reading(runtime):
    target = runtime / "b.py"
    target.write_text("x = 1\n", encoding="utf-8")
    app.file_tools.tool_read({"file_path": str(target), "__session_id": "stale"})
    target.write_text("x = 1\ny = 2  # changed by someone else\n", encoding="utf-8")
    refused = app.file_tools.tool_edit({
        "file_path": str(target), "old_string": "x = 1", "new_string": "x = 9", "__session_id": "stale",
    })
    assert refused.startswith("<tool_error>") and "변경" in refused
    assert "x = 9" not in target.read_text(encoding="utf-8")


@pytest.mark.edit_guard
def test_write_may_create_but_not_overwrite_unread_files(runtime):
    fresh = runtime / "new.txt"
    assert not app.file_tools.tool_write({"file_path": str(fresh), "content": "hello", "__session_id": "w"}).startswith("<tool_error>")
    other = runtime / "existing.txt"
    other.write_text("keep me", encoding="utf-8")
    refused = app.file_tools.tool_write({"file_path": str(other), "content": "gone", "__session_id": "w"})
    assert refused.startswith("<tool_error>")
    assert other.read_text(encoding="utf-8") == "keep me"


def test_edit_never_replaces_text_that_only_resembles_the_target(runtime):
    target = runtime / "c.py"
    target.write_text("total = price * quantity\n", encoding="utf-8")
    refused = app.file_tools.tool_edit({
        "file_path": str(target), "old_string": "total = price * quantitx", "new_string": "total = 0",
    })
    assert refused.startswith("<tool_error>")
    assert target.read_text(encoding="utf-8") == "total = price * quantity\n"


def test_edit_explains_line_number_prefixes(runtime):
    target = runtime / "d.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")
    # A copied line-number column is removed when the rest then matches the file...
    fixed = app.file_tools.tool_edit({
        "file_path": str(target), "old_string": "2\t    return 1", "new_string": "    return 2",
    })
    assert not fixed.startswith("<tool_error>")
    assert target.read_text(encoding="utf-8") == "def f():\n    return 2\n"
    # ...and explained when it still does not.
    refused = app.file_tools.tool_edit({
        "file_path": str(target), "old_string": "2\t    return 99", "new_string": "    return 3",
    })
    assert refused.startswith("<tool_error>") and "줄 번호" in refused


def test_rewind_restores_files_changed_after_a_point_in_time(runtime, monkeypatch):
    from datetime import datetime, timezone

    monkeypatch.chdir(runtime)
    kept = runtime / "kept.py"
    target = runtime / "calc.py"
    kept.write_text("a = 1\n", encoding="utf-8")
    target.write_text("x = 1\n", encoding="utf-8")
    session = "rewind-session"
    app.file_tools.tool_edit({"file_path": str(kept), "old_string": "a = 1", "new_string": "a = 2", "__session_id": session})
    time.sleep(0.05)
    mark = datetime.now(timezone.utc).isoformat()
    time.sleep(0.05)
    app.file_tools.tool_edit({"file_path": str(target), "old_string": "x = 1", "new_string": "x = 2", "__session_id": session})
    app.file_tools.tool_edit({"file_path": str(target), "old_string": "x = 2", "new_string": "x = 3", "__session_id": session})
    created = runtime / "new.txt"
    app.file_tools.tool_write({"file_path": str(created), "content": "made later", "__session_id": session})

    result = app.screen_session.rewind_session_files(session, mark)

    assert result == {"restored": 3, "failed": []}
    assert target.read_text(encoding="utf-8") == "x = 1\n"
    assert not created.exists()
    assert kept.read_text(encoding="utf-8") == "a = 2\n"  # changed before the mark: untouched


W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


S = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def make_docx(path):
    body = (
        f'<w:document xmlns:w="{W}"><w:body>'
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>퇴직연금 업무 안내</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>중도인출은 </w:t></w:r><w:r><w:t>회사를 거쳐 신청합니다.</w:t></w:r></w:p>'
        '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>구분</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>서류</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>DC</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>신청서</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
        '</w:body></w:document>'
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", body)


def make_xlsx(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets><sheet name="수수료" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{S}"><si><t>상품</t></si><si><t>수수료율</t></si><si><t>IRP</t></si></sst>')
        archive.writestr("xl/worksheets/sheet1.xml", (
            f'<worksheet xmlns="{S}"><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>0.25</v></c><c r="D2"><f>B2*2</f><v>0.5</v></c></row>'
            '</sheetData></worksheet>'
        ))


def make_pptx(path):
    with zipfile.ZipFile(path, "w") as archive:
        for number, text in ((1, "분기 실적"), (2, "다음 단계")):
            archive.writestr(f"ppt/slides/slide{number}.xml", f'<p:sld xmlns:p="x" xmlns:a="{A}"><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:sld>')


def test_word_excel_powerpoint_and_notebook_are_read_as_text(workspace):
    make_docx(workspace / "guide.docx")
    make_xlsx(workspace / "fees.xlsx")
    make_pptx(workspace / "deck.pptx")
    (workspace / "nb.ipynb").write_text(json.dumps({"cells": [
        {"cell_type": "markdown", "source": ["# 분석"]},
        {"cell_type": "code", "source": ["print(1+1)"], "outputs": [{"output_type": "stream", "text": ["2\n"]}]},
    ]}), encoding="utf-8")

    word = app.file_tools.tool_read({"file_path": str(workspace / "guide.docx")})
    assert "# 퇴직연금 업무 안내" in word and "중도인출은 회사를 거쳐 신청합니다." in word
    assert "| DC | 신청서 |" in word and word.startswith("1\t")

    sheet = app.file_tools.tool_read({"file_path": str(workspace / "fees.xlsx")})
    assert "## Sheet: 수수료" in sheet and "1: 상품 | 수수료율" in sheet and "2: IRP | 0.25 |  | 0.5" in sheet

    deck = app.file_tools.tool_read({"file_path": str(workspace / "deck.pptx")})
    assert deck.index("분기 실적") < deck.index("다음 단계") and "## Slide 2" in deck

    notebook = app.file_tools.tool_read({"file_path": str(workspace / "nb.ipynb")})
    assert "## Cell 2 [code]" in notebook and "print(1+1)" in notebook and "[output]" in notebook

    part = app.file_tools.tool_read({"file_path": str(workspace / "guide.docx"), "offset": 2, "limit": 1})
    assert part.startswith("2\t") and "퇴직연금 업무 안내" not in part.split("\n(문서")[0]


def test_broken_or_unsupported_documents_fail_with_a_reason(workspace):
    (workspace / "broken.docx").write_bytes(b"not a zip")
    result = app.file_tools.tool_read({"file_path": str(workspace / "broken.docx")})
    assert result.startswith("<tool_error>") and "손상" in result
    with pytest.raises(DocumentReadError):
        document_text(str(workspace / "missing.xlsx"))


def test_documents_cannot_be_edited_as_text(workspace):
    make_docx(workspace / "guide.docx")
    app.file_tools.tool_read({"file_path": str(workspace / "guide.docx"), "__session_id": "doc"})
    result = app.file_tools.tool_edit({
        "file_path": str(workspace / "guide.docx"), "old_string": "중도인출", "new_string": "인출", "__session_id": "doc",
    })
    assert result.startswith("<tool_error>")


def test_json_diagnostics_do_not_call_missing_helpers(tmp_path):
    valid_json = tmp_path / "valid.json"
    valid_json.write_text('{"enabled": true}', encoding="utf-8")
    valid_jsonc = tmp_path / "valid.jsonc"
    valid_jsonc.write_text('{"enabled": true, // comment\n}', encoding="utf-8")

    with patch.object(app.snapshot_store, "diagnostic_after_edit_enabled", return_value=True):
        assert app.snapshot_store._run_file_diagnostics(str(valid_json)) == []
        assert app.snapshot_store._run_file_diagnostics(str(valid_jsonc)) == []


def test_ocr_runs_with_bounded_parallelism_and_preserves_attachment_order():
    attachments = [
        ImageAttachment(index, f"/{index}.png", f"{index}.png", "image/png", 1, "AA==")
        for index in range(1, 4)
    ]
    config = OcrConfig(True, "ocr", None, "key", 5.0, "prompt", max_concurrency=3)
    progress = []

    def fake_ocr(attachment, _config):
        time.sleep(0.1)
        return OcrResult(attachment, f"text-{attachment.id}")

    started = time.monotonic()
    with patch("anvil_code.ocr_client.run_glm_ocr", side_effect=fake_ocr):
        _prompt, results = augment_prompt_with_ocr(
            "inspect",
            attachments,
            config,
            progress_callback=progress.append,
        )
    elapsed = time.monotonic() - started
    assert elapsed < 0.25
    assert [result.attachment.id for result in results] == [1, 2, 3]
    assert len(progress) == 3


def test_read_is_bounded_and_says_where_to_continue(workspace_with_file):
    big = workspace_with_file / "big.txt"
    big.write_text("\n".join(f"line {i} " + "x" * 80 for i in range(1, 3001)), encoding="utf-8")
    result = app.file_tools.tool_read({"file_path": str(big)})
    assert len(result) < 62_000
    assert "이어 읽으려면 offset:" in result
    next_offset = int(result.rsplit("offset: ", 1)[1].split(".")[0])
    following = app.file_tools.tool_read({"file_path": str(big), "offset": next_offset})
    assert following.startswith(f"{next_offset}\tline {next_offset} ")
    small = app.file_tools.tool_read({"file_path": str(workspace_with_file / "a.py")})
    assert "이어 읽으려면" not in small and "return 1" in small


def test_read_shortens_a_single_enormous_line(workspace_with_file):
    minified = workspace_with_file / "min.js"
    minified.write_text("var a=1;" * 20_000, encoding="utf-8")
    result = app.file_tools.tool_read({"file_path": str(minified)})
    assert len(result) < 3_000 and "생략" in result


def make_matches(workspace_with_file, count=450):
    for index in range(3):
        lines = [f"match_{n} = {n}" for n in range(count // 3)]
        (workspace_with_file / f"m{index}.py").write_text("\n".join(lines), encoding="utf-8")


@pytest.mark.parametrize("use_rg", [True, False])
def test_grep_pages_results_and_shows_context(workspace_with_file, use_rg):
    if use_rg and not shutil.which("rg"):
        pytest.skip("ripgrep is not installed here")
    make_matches(workspace_with_file)
    which = shutil.which if use_rg else (lambda name: None)
    with patch.object(app.snapshot_store.shutil, "which", side_effect=which):
        first = app.file_tools.tool_grep({"pattern": "match_", "output": "content"})
        assert first.count("\n") < 215 and "전체 450줄 중 1~200줄" in first and "offset: 200" in first
        second = app.file_tools.tool_grep({"pattern": "match_", "output": "content", "offset": 400})
        assert "401~450" in second or "이어 보려면" not in second
        assert second.count("match_") == 50
        few = app.file_tools.tool_grep({"pattern": "match_", "output": "content", "head_limit": 5})
        assert few.count("match_") == 5
        (workspace_with_file / "ctx.py").write_text("one\ntwo\nNEEDLE here\nfour\nfive\n", encoding="utf-8")
        context = app.file_tools.tool_grep({"pattern": "NEEDLE", "output": "content", "context": 1, "case_sensitive": True})
        assert "two" in context and "four" in context and "five" not in context
        assert "ctx.py" in context and str(workspace_with_file) not in context  # relative to the working directory
        files = app.file_tools.tool_grep({"pattern": "match_"})
        assert "매칭 파일 3개" in files


def test_grep_works_without_any_search_program(workspace_with_file):
    (workspace_with_file / "multi.py").write_text("def g(\n    a,\n):\n    pass\n", encoding="utf-8")
    with patch.object(app.snapshot_store.shutil, "which", side_effect=lambda name: None):
        result = app.file_tools.tool_grep({"pattern": "def g\\(\\n\\s+a", "output": "content", "multiline": True})
        plain = app.file_tools.tool_grep({"pattern": "pass", "output": "content"})
    assert "multi.py:1:def g(" in result and "multi.py:4:    pass" in plain
    if shutil.which("rg"):
        found = app.file_tools.tool_grep({"pattern": "def g\\(\\n\\s+a", "output": "content", "multiline": True})
        assert "def g(" in found


def test_grep_shortens_very_long_matching_lines(workspace_with_file):
    (workspace_with_file / "long.txt").write_text("needle " + "y" * 5_000 + "\n", encoding="utf-8")
    result = app.file_tools.tool_grep({"pattern": "needle", "output": "content"})
    assert len(result) < 700 and "자)" in result


def test_line_number_column_copied_into_an_edit_does_not_reach_the_file(workspace_with_file):
    target = workspace_with_file / "a.py"
    # What a model sends after copying from Read output: a tab before each line.
    result = app.file_tools.tool_edit({
        "file_path": str(target),
        "old_string": "\t    return 1",
        "new_string": "\t    return 2",
    })
    assert not result.startswith("<tool_error>"), result
    assert target.read_text(encoding="utf-8") == "def f():\n    return 2\n"
    result = app.file_tools.tool_edit({
        "file_path": str(target),
        "old_string": "1\tdef f():\n2\t    return 2",
        "new_string": "1\tdef g():\n2\t    return 3",
    })
    assert not result.startswith("<tool_error>"), result
    assert target.read_text(encoding="utf-8") == "def g():\n    return 3\n"


def test_real_tabs_in_a_file_are_left_alone(workspace_with_file):
    makefile = workspace_with_file / "Makefile"
    makefile.write_text("build:\n\tgcc main.c\n", encoding="utf-8")
    result = app.file_tools.tool_edit({"file_path": str(makefile), "old_string": "\tgcc main.c", "new_string": "\tclang main.c"})
    assert not result.startswith("<tool_error>")
    assert makefile.read_text(encoding="utf-8") == "build:\n\tclang main.c\n"


def test_search_skips_tool_caches(workspace_with_file):
    cache = workspace_with_file / ".pytest_cache" / "v"
    cache.mkdir(parents=True)
    (cache / "nodeids").write_text('"tests/test_a.py::test_f"', encoding="utf-8")
    (workspace_with_file / "test_a.py").write_text("def test_f():\n    pass\n", encoding="utf-8")
    result = app.file_tools.tool_grep({"pattern": "test_f", "output": "content"})
    assert "test_a.py" in result and ".pytest_cache" not in result


def test_python_grep_matches_grep_output_shapes(tmp_path):
    from anvil_code.app.file_tools import python_grep

    (tmp_path / "a.py").write_text("one\nTwo needle\nthree\nfour\nneedle five\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("nothing\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "c.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\0needle")
    a = str(tmp_path / "a.py")
    assert python_grep("NEEDLE", str(tmp_path)).stdout == a
    assert python_grep("NEEDLE", str(tmp_path), case_sensitive=True).returncode == 1
    assert python_grep("needle", str(tmp_path), output_mode="count").stdout == f"{a}:2"
    content = python_grep("needle", str(tmp_path), output_mode="content", before=1).stdout.splitlines()
    assert content == [f"{a}-1-one", f"{a}:2:Two needle", "--", f"{a}-4-four", f"{a}:5:needle five"]
    assert python_grep("needle", str(tmp_path), include="*.txt").returncode == 1
    multi = python_grep(r"three\nfour", str(tmp_path), output_mode="content", multiline=True)
    assert multi.stdout == f"{a}:3:three"
    assert python_grep("(", str(tmp_path)).returncode == 2


def test_file_tools_stop_when_permission_is_refused(workspace_with_file):
    target = workspace_with_file / "a.py"
    before = target.read_text(encoding="utf-8")
    app.file_tools.note_file_seen("refused", str(target))
    calls = [
        (app.file_tools.tool_read, {"file_path": str(target)}),
        (app.file_tools.tool_write, {"file_path": str(target), "content": "changed\n"}),
        (app.file_tools.tool_edit, {"file_path": str(target), "old_string": "return 1", "new_string": "return 2"}),
        (app.file_tools.tool_glob, {"pattern": "*.py", "path": str(workspace_with_file)}),
        (app.file_tools.tool_grep, {"pattern": "return", "path": str(workspace_with_file)}),
        (app.file_tools.tool_ls, {"path": str(workspace_with_file)}),
    ]
    with patch.object(app.permission_gate, "check_permission", return_value="blocked here"):
        for tool, arguments in calls:
            result = tool({**arguments, "__session_id": "refused"})
            assert result.startswith("<tool_error>") and "blocked here" in result, (tool.__name__, result)
    assert target.read_text(encoding="utf-8") == before
