"""Image attachment helpers for Anvil Code prompt input."""
from __future__ import annotations

import base64
import mimetypes
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse


SUPPORTED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


@dataclass(frozen=True)
class ImageAttachment:
    id: int
    path: str
    name: str
    mime: str
    size_bytes: int
    base64_data: str

    @property
    def ref(self) -> str:
        return f"[Image #{self.id}]"

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{self.base64_data}"


def _mime_from_bytes(raw: bytes, path: Path) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"RIFF") and len(raw) >= 12 and raw[8:12] == b"WEBP":
        return "image/webp"
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed in SUPPORTED_IMAGE_MIMES:
        return guessed
    return None


def is_supported_image_path(path: str) -> bool:
    cleaned = path.strip().strip("'\"")
    return Path(cleaned).suffix.lower() in SUPPORTED_IMAGE_EXTS


def normalize_pasted_path(text: str) -> str:
    cleaned = text.strip().strip("'\"")
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        return unquote(parsed.path)
    return cleaned


def pasted_image_paths(text: str, cwd: str | None = None) -> list[str]:
    """Return existing supported image paths found in pasted terminal text."""
    raw = text.strip()
    if not raw:
        return []
    candidates: list[str] = []
    try:
        candidates.extend(shlex.split(raw))
    except ValueError:
        candidates.extend(raw.splitlines())
    candidates.extend(line.strip() for line in raw.splitlines())

    found: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = normalize_pasted_path(candidate)
        if not is_supported_image_path(normalized):
            continue
        try:
            path = resolve_image_path(normalized, cwd)
        except Exception:
            continue
        if not path.exists() or not path.is_file():
            continue
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        found.append(key)
    return found


def resolve_image_path(raw_path: str, cwd: str | None = None) -> Path:
    text = raw_path.strip()
    if not text:
        raise ValueError("이미지 경로가 필요합니다.")
    try:
        parts = shlex.split(text)
        if len(parts) == 1:
            text = parts[0]
    except ValueError:
        text = text.strip("'\"")
    text = os.path.expanduser(os.path.expandvars(text))
    path = Path(text)
    if not path.is_absolute():
        path = Path(cwd or os.getcwd()) / path
    return path.resolve()


def read_image_attachment(
    raw_path: str,
    image_id: int,
    cwd: str | None = None,
    max_bytes: int = 20 * 1024 * 1024,
) -> ImageAttachment:
    path = resolve_image_path(raw_path, cwd)
    if not path.exists():
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {path}")
    if not path.is_file():
        raise ValueError(f"이미지 경로가 파일이 아닙니다: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"이미지 파일이 비어 있습니다: {path}")
    if max_bytes > 0 and size > max_bytes:
        raise ValueError(f"이미지 파일이 너무 큽니다: {size} bytes > {max_bytes} bytes")
    raw = path.read_bytes()
    mime = _mime_from_bytes(raw[:64], path)
    if mime not in SUPPORTED_IMAGE_MIMES:
        raise ValueError(
            "지원하지 않는 이미지 형식입니다. 지원 형식: png, jpg, jpeg, gif, webp"
        )
    return ImageAttachment(
        id=image_id,
        path=str(path),
        name=path.name,
        mime=mime,
        size_bytes=size,
        base64_data=base64.b64encode(raw).decode("ascii"),
    )


def format_attachment_list(attachments: list[ImageAttachment]) -> str:
    if not attachments:
        return "attached images: none"
    lines = ["attached images:"]
    for image in attachments:
        lines.append(
            f"  {image.ref} {image.name}  {image.mime}  {image.size_bytes} bytes"
        )
    return "\n".join(lines)
