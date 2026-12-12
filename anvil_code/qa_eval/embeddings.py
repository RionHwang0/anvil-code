"""Sentence embeddings from an OpenAI-compatible server, set by three environment values.

EMBEDDING_BASE_URL   endpoint, e.g. https://host/v1 (".../embeddings" is also accepted)
EMBEDDING_MODEL      model name
EMBEDDING_API_KEY    key (any string if the server does not check it)
"""
from __future__ import annotations

import json
import math
import os
import threading
import urllib.error
import urllib.request

BATCH_SIZE = 32


class EmbeddingError(Exception):
    pass


def embedding_settings(environ=None) -> dict | None:
    source = os.environ if environ is None else environ
    base_url = str(source.get("EMBEDDING_BASE_URL") or "").strip()
    model = str(source.get("EMBEDDING_MODEL") or "").strip()
    if not base_url or not model:
        return None
    url = base_url.rstrip("/")
    if not url.endswith("/embeddings"):
        url += "/embeddings"
    return {"url": url, "model": model, "api_key": str(source.get("EMBEDDING_API_KEY") or "").strip()}


def cosine(first: list[float], second: list[float]) -> float:
    dot = sum(a * b for a, b in zip(first, second, strict=False))
    size = math.sqrt(sum(a * a for a in first)) * math.sqrt(sum(b * b for b in second))
    return dot / size if size else 0.0


class Embedder:
    """``embedder(texts)`` returns one vector per text; repeated texts are asked once."""

    def __init__(self, settings: dict, timeout: float = 60.0) -> None:
        self.settings = settings
        self.timeout = timeout
        self.model = settings["model"]
        self._known: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _request(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.settings["model"], "input": texts}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.settings["url"], data=payload, method="POST")
        request.add_header("Content-Type", "application/json; charset=utf-8")
        if self.settings["api_key"]:
            request.add_header("Authorization", f"Bearer {self.settings['api_key']}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise EmbeddingError(f"임베딩 서버가 오류를 돌려줬습니다 (HTTP {error.code}): {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            raise EmbeddingError(f"임베딩 서버에 연결하지 못했습니다: {error}") from error
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingError("임베딩 서버의 응답 형식이 예상과 다릅니다 (data 목록이 없거나 개수가 다름).")
        ordered = sorted(items, key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") for item in ordered]
        if not all(isinstance(vector, list) and vector for vector in vectors):
            raise EmbeddingError("임베딩 서버의 응답에 벡터가 없습니다.")
        return vectors

    def __call__(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            missing = list(dict.fromkeys(text for text in texts if text not in self._known))
        for start in range(0, len(missing), BATCH_SIZE):
            batch = missing[start:start + BATCH_SIZE]
            vectors = self._request(batch)
            with self._lock:
                self._known.update(zip(batch, vectors, strict=True))
        with self._lock:
            return [self._known[text] for text in texts]


def embedder_from_env(environ=None) -> Embedder | None:
    settings = embedding_settings(environ)
    return Embedder(settings) if settings else None
