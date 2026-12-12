"""File text and media helpers for Anvil Code tools."""
from __future__ import annotations

import glob as glob_module
import re
from datetime import date
from difflib import SequenceMatcher, unified_diff
from pathlib import Path
from uuid import uuid4


def detect_bom_text_encoding(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith(b"\xff\xfe\x00\x00") or raw.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32"
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return "utf-16"
    return "utf-8"


LEGACY_TEXT_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "cp949",
    "euc-kr",
    "shift_jis",
    "latin-1",
)


def detect_text_encoding(raw: bytes) -> str:
    bom_encoding = detect_bom_text_encoding(raw)
    if bom_encoding != "utf-8":
        return bom_encoding
    for encoding in LEGACY_TEXT_ENCODINGS:
        try:
            raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return encoding
    return "utf-8"


def read_text_preserve_newlines(path: str) -> str:
    raw = Path(path).read_bytes()
    encoding = detect_text_encoding(raw)
    with open(path, "r", encoding=encoding, newline="") as f:
        return f.read()


def write_text_preserve_newlines(path: str, content: str) -> None:
    file_path = Path(path)
    raw = file_path.read_bytes() if file_path.exists() else b""
    encoding = detect_text_encoding(raw)
    try:
        encoded = content.encode(encoding)
    except UnicodeEncodeError:
        encoded = content.encode("utf-8")
    file_path.write_bytes(encoded)


def stream_text_line_window(path: Path, offset: int, limit: int) -> tuple[str, bool]:
    lines: list[str] = []
    has_more = False
    encoding = detect_text_encoding(path.read_bytes())
    with path.open("r", encoding=encoding, newline="") as f:
        for idx, line in enumerate(f):
            if idx < offset:
                continue
            if len(lines) >= limit:
                has_more = True
                break
            lines.append(f"{idx + 1}\t{line.rstrip(chr(13) + chr(10))}")
    return "\n".join(lines), has_more


def format_directory_listing(entries: list[Path], offset: int, limit: int) -> str:
    sorted_entries = sorted(entries, key=lambda path: (not path.is_dir(), path.name.lower()))
    sliced = sorted_entries[offset: offset + limit]
    lines = []
    for entry in sliced:
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{entry.name}{suffix}")
    if offset + limit < len(sorted_entries):
        lines.append(f"... ({len(sorted_entries) - offset - limit}개 항목 더 있음)")
    return "\n".join(lines) or "(빈 디렉토리)"


def format_text_line_window(content: str, offset: int, limit: int) -> str:
    lines = content.split("\n")
    sliced = lines[offset: offset + limit]
    # Files with Windows line endings keep them on disk; the carriage return is not shown.
    return "\n".join(f"{offset + idx + 1}\t{line.rstrip(chr(13))}" for idx, line in enumerate(sliced))


def unified_diff_text(old: str, new: str, file_path: str) -> str:
    if old and not old.endswith("\n"):
        old += "\n"
    if new and not new.endswith("\n"):
        new += "\n"
    return "".join(
        unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"{file_path} (before)",
            tofile=f"{file_path} (after)",
        )
    ).strip()


def truncate_output_with_metadata(
    text: str,
    output_dir: Path,
    limit: int,
    prefix: str = "tool-output",
    date_label: str | None = None,
    token: str | None = None,
) -> tuple[str, dict | None]:
    if len(text) <= limit:
        return text, None
    output_dir.mkdir(parents=True, exist_ok=True)
    date_part = date_label or date.today().strftime("%Y%m%d")
    token_part = token or uuid4().hex[:12]
    output_path = output_dir / f"{prefix}-{date_part}-{token_part}.txt"
    output_path.write_text(text, encoding="utf-8", errors="replace")
    # The first error of a build is at the top and the summary of a test run
    # at the bottom: keep both ends and drop the middle.
    head_size = limit // 3 if limit >= 600 else 0
    tail_size = limit - head_size
    head = text[:head_size]
    tail = text[-tail_size:]
    if head:
        cut = head.rfind("\n")
        if cut > head_size // 2:
            head = head[:cut]
        omitted = len(text) - len(head) - len(tail)
        shown = f"{head}\n\n... [{omitted} characters omitted from the middle] ...\n\n{tail}"
    else:
        shown = tail
    metadata = {
        "truncated": True,
        "output_path": str(output_path),
        "original_chars": len(text),
        "shown_chars": len(head) + len(tail),
    }
    return f"...output truncated...\nFull output saved to: {output_path}\n\n{shown}", metadata


def line_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        end = pos + len(line)
        content_end = end
        if line.endswith("\r\n"):
            content_end -= 2
        elif line.endswith(("\n", "\r")):
            content_end -= 1
        spans.append((pos, content_end, text[pos:content_end]))
        pos = end
    if text and not spans:
        spans.append((0, len(text), text))
    return spans


def normalize_fuzzy_edit_text(text: str) -> str:
    return "\n".join(" ".join(line.strip().split()) for line in text.splitlines()).strip()


def find_fuzzy_edit_candidate(
    content: str,
    old_str: str,
    threshold: float = 0.92,
    min_gap: float = 0.03,
) -> tuple[str, float] | None:
    old_lines = old_str.splitlines() or [old_str]
    window_size = len(old_lines)
    spans = line_spans(content)
    if not spans or window_size <= 0 or window_size > len(spans):
        return None
    normalized_old = normalize_fuzzy_edit_text(old_str)
    if not normalized_old:
        return None
    ranked: list[tuple[float, str]] = []
    for idx in range(0, len(spans) - window_size + 1):
        start = spans[idx][0]
        end = spans[idx + window_size - 1][1]
        candidate = content[start:end]
        normalized_candidate = normalize_fuzzy_edit_text(candidate)
        if not normalized_candidate:
            continue
        score = SequenceMatcher(None, normalized_old, normalized_candidate).ratio()
        if score >= threshold:
            ranked.append((score, candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0], reverse=True)
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < min_gap:
        return None
    return ranked[0][1], ranked[0][0]


def patch_header_path(raw_path: str) -> str | None:
    path = raw_path.strip().split("\t", 1)[0].split(" ", 1)[0]
    if path == "/dev/null":
        return None
    if path.startswith("a/") or path.startswith("b/"):
        path = path[2:]
    return path or None


def patch_target_paths(patch_text: str) -> list[str]:
    targets: list[str] = []
    pending_old: str | None = None
    for line in patch_text.splitlines():
        if line.startswith("--- "):
            pending_old = patch_header_path(line[4:])
            continue
        if line.startswith("+++ "):
            new_path = patch_header_path(line[4:])
            target = new_path or pending_old
            if target and target not in targets:
                targets.append(target)
            pending_old = None
    return targets


def glob_permission_subject(base_path: str, pattern: str) -> str:
    full_pattern = str(Path(base_path) / pattern)
    parts = Path(full_pattern).parts
    prefix_parts = []
    for part in parts:
        if glob_module.has_magic(part):
            break
        prefix_parts.append(part)
    if not prefix_parts:
        return base_path
    try:
        return str(Path(*prefix_parts))
    except Exception:
        return base_path


def looks_like_text(raw: bytes) -> bool:
    if not raw:
        return True
    sample = raw[:4096]
    text_bytes = set(range(32, 127)) | {9, 10, 12, 13}
    non_text = sum(1 for byte in sample if byte not in text_bytes)
    return (non_text / max(1, len(sample))) < 0.30


def detect_binary_media(raw: bytes, path: str = "") -> str | None:
    signatures = [
        (b"\x89PNG\r\n\x1a\n", "PNG image"),
        (b"\xff\xd8\xff", "JPEG image"),
        (b"GIF87a", "GIF image"),
        (b"GIF89a", "GIF image"),
        (b"%PDF-", "PDF document"),
        (b"PK\x03\x04", "ZIP archive"),
        (b"\x1f\x8b", "gzip archive"),
        (b"Rar!\x1a\x07", "RAR archive"),
        (b"7z\xbc\xaf\x27\x1c", "7z archive"),
    ]
    for prefix, label in signatures:
        if raw.startswith(prefix):
            return label
    suffix = Path(path).suffix.lower()
    extension_labels = {
        ".png": "PNG image",
        ".jpg": "JPEG image",
        ".jpeg": "JPEG image",
        ".gif": "GIF image",
        ".pdf": "PDF document",
        ".zip": "ZIP archive",
        ".gz": "gzip archive",
        ".rar": "RAR archive",
        ".7z": "7z archive",
    }
    if suffix in extension_labels and not looks_like_text(raw):
        return extension_labels[suffix]
    if b"\0" in raw[:4096]:
        return "binary file"
    return None


def jpeg_dimensions(raw: bytes) -> tuple[int, int] | None:
    if not raw.startswith(b"\xff\xd8"):
        return None
    idx = 2
    while idx + 9 < len(raw):
        if raw[idx] != 0xFF:
            idx += 1
            continue
        marker = raw[idx + 1]
        idx += 2
        if marker in {0xD8, 0xD9}:
            continue
        if idx + 2 > len(raw):
            return None
        length = int.from_bytes(raw[idx:idx + 2], "big")
        if length < 2 or idx + length > len(raw):
            return None
        if marker in {
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        }:
            if idx + 7 <= len(raw):
                height = int.from_bytes(raw[idx + 3:idx + 5], "big")
                width = int.from_bytes(raw[idx + 5:idx + 7], "big")
                return width, height
            return None
        idx += length
    return None


def attachment_metadata(raw: bytes, file_path: str, media_type: str) -> dict:
    metadata: dict[str, object] = {}
    try:
        if media_type == "PNG image" and raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24:
            metadata["width"] = int.from_bytes(raw[16:20], "big")
            metadata["height"] = int.from_bytes(raw[20:24], "big")
        elif media_type == "GIF image" and raw.startswith((b"GIF87a", b"GIF89a")) and len(raw) >= 10:
            metadata["width"] = int.from_bytes(raw[6:8], "little")
            metadata["height"] = int.from_bytes(raw[8:10], "little")
        elif media_type == "JPEG image":
            dimensions = jpeg_dimensions(raw)
            if dimensions:
                metadata["width"], metadata["height"] = dimensions
        elif media_type == "PDF document":
            text = raw[:1_000_000].decode("latin-1", errors="ignore")
            page_count = len(re.findall(r"/Type\s*/Page\b", text))
            if page_count:
                metadata["page_count"] = page_count
        if metadata:
            metadata["kind"] = "media"
    except Exception:
        return {}
    return metadata


def dominant_newline(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf >= lf and crlf >= cr and crlf > 0:
        return "\r\n"
    if cr > lf and cr > 0:
        return "\r"
    return "\n"


def adapt_edit_newlines(old_str: str, new_str: str, content: str) -> tuple[str, str]:
    newline = dominant_newline(content)
    if newline == "\n":
        return old_str, new_str
    normalized_old = old_str.replace("\r\n", "\n").replace("\r", "\n")
    normalized_new = new_str.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in normalized_old and "\n" not in normalized_new:
        return old_str, new_str
    return normalized_old.replace("\n", newline), normalized_new.replace("\n", newline)
