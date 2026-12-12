"""Plain text from office documents and notebooks, using only the standard library.

Word, Excel and PowerPoint files are zip archives of XML; notebooks are JSON.
PDF text needs a real parser, so it is read through the ``pdftotext`` program
when the machine has one. Nothing here adds a package dependency.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

DOCUMENT_SUFFIXES = frozenset({".docx", ".xlsx", ".xlsm", ".pptx", ".ipynb", ".pdf"})
MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
MAX_SHEET_ROWS = 5_000
MAX_SHEET_COLUMNS = 60

_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_DRAW = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class DocumentReadError(Exception):
    """The document could not be turned into text; the message says why."""


def is_document(path: str) -> bool:
    return Path(path).suffix.lower() in DOCUMENT_SUFFIXES


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element | None:
    try:
        with archive.open(name) as handle:
            return ElementTree.parse(handle).getroot()
    except (KeyError, ElementTree.ParseError):
        return None


def _paragraph_text(paragraph: ElementTree.Element) -> str:
    parts: list[str] = []
    for node in paragraph.iter():
        if node.tag == f"{_WORD}t":
            parts.append(node.text or "")
        elif node.tag == f"{_WORD}tab":
            parts.append("\t")
        elif node.tag in {f"{_WORD}br", f"{_WORD}cr"}:
            parts.append("\n")
    return "".join(parts)


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        root = _xml(archive, "word/document.xml")
    if root is None:
        raise DocumentReadError("Word 문서의 본문(word/document.xml)을 찾지 못했습니다.")
    body = root.find(f"{_WORD}body")
    lines: list[str] = []
    for block in (body if body is not None else root):
        if block.tag == f"{_WORD}p":
            style = block.find(f"{_WORD}pPr/{_WORD}pStyle")
            text = _paragraph_text(block)
            level = ""
            if style is not None:
                match = re.match(r"(?:Heading|heading|제목)\s*(\d)", style.get(f"{_WORD}val", ""))
                if match and text.strip():
                    level = "#" * int(match.group(1)) + " "
            lines.append(level + text)
        elif block.tag == f"{_WORD}tbl":
            for row in block.iter(f"{_WORD}tr"):
                cells = [
                    " ".join(_paragraph_text(p) for p in cell.iter(f"{_WORD}p")).strip()
                    for cell in row.findall(f"{_WORD}tc")
                ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines).strip()


def _column_index(reference: str) -> int:
    letters = "".join(char for char in reference if char.isalpha())
    index = 0
    for char in letters.upper():
        index = index * 26 + (ord(char) - 64)
    return max(0, index - 1)


def xlsx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        strings = _xml(archive, "xl/sharedStrings.xml")
        if strings is not None:
            for item in strings.findall(f"{_SHEET}si"):
                shared.append("".join(node.text or "" for node in item.iter(f"{_SHEET}t")))
        workbook = _xml(archive, "xl/workbook.xml")
        relations = _xml(archive, "xl/_rels/workbook.xml.rels")
        targets = {}
        if relations is not None:
            for relation in relations.findall(f"{_PKG_REL}Relationship"):
                targets[relation.get("Id")] = relation.get("Target", "")
        sheets: list[tuple[str, str]] = []
        if workbook is not None:
            for sheet in workbook.iter(f"{_SHEET}sheet"):
                target = targets.get(sheet.get(f"{_REL}id"), "")
                if target:
                    name = target.lstrip("/")
                    sheets.append((sheet.get("name", "Sheet"), name if name.startswith("xl/") else f"xl/{name}"))
        if not sheets:
            sheets = [
                (Path(name).stem, name) for name in sorted(archive.namelist())
                if name.startswith("xl/worksheets/") and name.endswith(".xml")
            ]
        output: list[str] = []
        for title, member in sheets:
            root = _xml(archive, member)
            if root is None:
                continue
            output.append(f"## Sheet: {title}")
            row_count = 0
            for row in root.iter(f"{_SHEET}row"):
                values: dict[int, str] = {}
                for cell in row.findall(f"{_SHEET}c"):
                    kind = cell.get("t", "")
                    raw = cell.findtext(f"{_SHEET}v")
                    if kind == "s" and raw is not None and raw.isdigit() and int(raw) < len(shared):
                        value = shared[int(raw)]
                    elif kind == "inlineStr":
                        value = "".join(node.text or "" for node in cell.iter(f"{_SHEET}t"))
                    elif kind == "b":
                        value = "TRUE" if raw == "1" else "FALSE"
                    else:
                        value = raw or ""
                    formula = cell.findtext(f"{_SHEET}f")
                    if formula and not value:
                        value = f"={formula}"
                    values[_column_index(cell.get("r", ""))] = value.replace("\n", " ")
                if not values:
                    continue
                width = min(max(values) + 1, MAX_SHEET_COLUMNS)
                cells = [values.get(index, "") for index in range(width)]
                output.append(f"{row.get('r', '')}: " + " | ".join(cells).rstrip(" |"))
                row_count += 1
                if row_count >= MAX_SHEET_ROWS:
                    output.append(f"... (이 시트는 {MAX_SHEET_ROWS}행까지만 표시했습니다)")
                    break
            output.append("")
    if not output:
        raise DocumentReadError("Excel 파일에서 시트를 찾지 못했습니다.")
    return "\n".join(output).strip()


def xlsx_rows(path: Path) -> list[list[str]]:
    """Cell values of the first sheet, row by row (line breaks inside cells kept)."""
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        strings = _xml(archive, "xl/sharedStrings.xml")
        if strings is not None:
            for item in strings.findall(f"{_SHEET}si"):
                shared.append("".join(node.text or "" for node in item.iter(f"{_SHEET}t")))
        members = sorted(
            (name for name in archive.namelist() if name.startswith("xl/worksheets/") and name.endswith(".xml")),
            key=lambda name: (len(name), name),
        )
        root = _xml(archive, members[0]) if members else None
        if root is None:
            raise DocumentReadError("Excel 파일에서 시트를 찾지 못했습니다.")
        rows: list[list[str]] = []
        for row in root.iter(f"{_SHEET}row"):
            values: dict[int, str] = {}
            for cell in row.findall(f"{_SHEET}c"):
                kind = cell.get("t", "")
                raw = cell.findtext(f"{_SHEET}v")
                if kind == "s" and raw is not None and raw.isdigit() and int(raw) < len(shared):
                    value = shared[int(raw)]
                elif kind == "inlineStr":
                    value = "".join(node.text or "" for node in cell.iter(f"{_SHEET}t"))
                else:
                    value = raw or ""
                values[_column_index(cell.get("r", ""))] = value
            rows.append([values.get(index, "") for index in range(max(values) + 1)] if values else [])
    return rows


def pptx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = sorted(
            (name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
            key=lambda name: int(re.search(r"(\d+)\.xml$", name).group(1)),
        )
        output: list[str] = []
        for number, name in enumerate(names, 1):
            root = _xml(archive, name)
            if root is None:
                continue
            output.append(f"## Slide {number}")
            for paragraph in root.iter(f"{_DRAW}p"):
                text = "".join(node.text or "" for node in paragraph.iter(f"{_DRAW}t")).strip()
                if text:
                    output.append(text)
            output.append("")
    if not output:
        raise DocumentReadError("PowerPoint 파일에서 슬라이드를 찾지 못했습니다.")
    return "\n".join(output).strip()


def notebook_text(path: Path) -> str:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise DocumentReadError(f"노트북 JSON을 읽지 못했습니다: {exc}") from exc
    output: list[str] = []
    for index, cell in enumerate(notebook.get("cells") or [], 1):
        kind = str(cell.get("cell_type") or "code")
        source = cell.get("source") or ""
        source = "".join(source) if isinstance(source, list) else str(source)
        output.append(f"## Cell {index} [{kind}]")
        output.append(source.rstrip())
        for result in cell.get("outputs") or []:
            text = result.get("text")
            if text is None and isinstance(result.get("data"), dict):
                text = result["data"].get("text/plain")
            if text is None and result.get("ename"):
                text = f"{result.get('ename')}: {result.get('evalue')}"
            if text:
                text = "".join(text) if isinstance(text, list) else str(text)
                clipped = text.rstrip()
                if len(clipped) > 2_000:
                    clipped = clipped[:2_000] + "\n... (출력 생략)"
                output.append("[output]")
                output.append(clipped)
        output.append("")
    return "\n".join(output).strip()


def pdf_text(path: Path) -> str:
    program = shutil.which("pdftotext")
    if not program:
        raise DocumentReadError(
            "PDF에서 텍스트를 꺼내려면 pdftotext(poppler-utils)가 필요한데 이 환경에 없습니다. "
            "PDF를 텍스트로 변환한 파일이 있으면 그 파일을 읽으세요."
        )
    try:
        result = subprocess.run(
            [program, "-layout", "-enc", "UTF-8", str(path), "-"],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise DocumentReadError(f"pdftotext 실행에 실패했습니다: {exc}") from exc
    if result.returncode != 0:
        raise DocumentReadError(result.stderr.strip() or "pdftotext가 PDF를 읽지 못했습니다.")
    pages = result.stdout.split("\f")
    output: list[str] = []
    for number, page in enumerate(pages, 1):
        if page.strip():
            output.append(f"## Page {number}")
            output.append(page.rstrip())
            output.append("")
    if not output:
        raise DocumentReadError("이 PDF에는 꺼낼 수 있는 텍스트가 없습니다(스캔한 이미지일 수 있습니다).")
    return "\n".join(output).strip()


def document_text(path: str) -> str:
    """Text of a supported document. Raises DocumentReadError with a usable reason."""
    target = Path(path)
    suffix = target.suffix.lower()
    try:
        size = target.stat().st_size
    except OSError as exc:
        raise DocumentReadError(f"파일을 열 수 없습니다: {exc}") from exc
    if size > MAX_DOCUMENT_BYTES:
        raise DocumentReadError(f"문서가 너무 큽니다 ({size} bytes).")
    try:
        if suffix == ".docx":
            return docx_text(target)
        if suffix in {".xlsx", ".xlsm"}:
            return xlsx_text(target)
        if suffix == ".pptx":
            return pptx_text(target)
        if suffix == ".ipynb":
            return notebook_text(target)
        if suffix == ".pdf":
            return pdf_text(target)
    except zipfile.BadZipFile as exc:
        raise DocumentReadError("파일이 손상되었거나 암호로 보호되어 있습니다.") from exc
    raise DocumentReadError(f"지원하지 않는 문서 형식입니다: {suffix}")
