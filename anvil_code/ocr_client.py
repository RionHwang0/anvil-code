"""GLM-OCR bridge for image-to-text prompt augmentation."""
from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable

from openai import OpenAI

from anvil_code.image_input import ImageAttachment


DEFAULT_OCR_PROMPT = """Analyze this image for a coding assistant.
Return concise but complete Korean text.
Include:
- visible text/OCR
- UI structure and important regions
- error messages, file paths, numbers, labels, table values
- any ambiguity or unreadable areas
Do not solve the user's task yet; only describe the image content."""


@dataclass(frozen=True)
class OcrConfig:
    enabled: bool
    model: str
    base_url: str | None
    api_key: str | None
    timeout_seconds: float
    prompt: str
    max_concurrency: int = 3


@dataclass(frozen=True)
class OcrResult:
    attachment: ImageAttachment
    text: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def ocr_config_from_app_config(config: dict[str, Any], environ: dict[str, str] | None = None) -> OcrConfig:
    env = environ or os.environ
    raw = config.get("ocr")
    ocr = raw if isinstance(raw, dict) else {}

    enabled_value = ocr.get("enabled", env.get("ANVIL_CODE_OCR_ENABLED", "true"))
    enabled = str(enabled_value).strip().lower() not in {"0", "false", "no", "off"}

    model = str(
        ocr.get("model")
        or env.get("OCR_MODEL")
        or env.get("GLM_OCR_MODEL")
        or env.get("ANVIL_CODE_OCR_MODEL")
        or "glm-ocr"
    ).strip()
    base_url = str(
        ocr.get("baseUrl")
        or ocr.get("base_url")
        or env.get("OCR_BASE_URL")
        or env.get("GLM_OCR_BASE_URL")
        or env.get("ANVIL_CODE_OCR_BASE_URL")
        or env.get("OPENAI_BASE_URL")
        or ""
    ).strip() or None
    api_key_env = str(ocr.get("apiKeyEnv") or "OCR_API_KEY").strip()
    api_key = str(
        ocr.get("apiKey")
        or env.get(api_key_env)
        or env.get("OCR_API_KEY")
        or env.get("GLM_OCR_API_KEY")
        or env.get("ANVIL_CODE_OCR_API_KEY")
        or env.get("OPENAI_API_KEY")
        or ""
    ).strip() or None
    try:
        timeout_seconds = float(
            ocr.get("timeoutSeconds")
            or env.get("ANVIL_CODE_OCR_TIMEOUT_SECONDS")
            or 60
        )
    except (TypeError, ValueError):
        timeout_seconds = 60.0
    prompt = str(ocr.get("prompt") or DEFAULT_OCR_PROMPT).strip() or DEFAULT_OCR_PROMPT
    try:
        max_concurrency = int(
            ocr.get("maxConcurrency")
            or env.get("ANVIL_CODE_OCR_MAX_CONCURRENCY")
            or 3
        )
    except (TypeError, ValueError):
        max_concurrency = 3
    return OcrConfig(
        enabled=enabled,
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=max(1.0, timeout_seconds),
        prompt=prompt,
        max_concurrency=max(1, min(8, max_concurrency)),
    )


def run_glm_ocr(attachment: ImageAttachment, config: OcrConfig) -> OcrResult:
    if not config.enabled:
        return OcrResult(attachment, "", "OCR is disabled")
    if not config.api_key:
        return OcrResult(attachment, "", "OCR API key is not configured")
    if not config.model:
        return OcrResult(attachment, "", "OCR model is not configured")

    try:
        client = OpenAI(
            api_key=config.api_key,
            timeout=config.timeout_seconds,
            **({"base_url": config.base_url} if config.base_url else {}),
        )
        response = client.chat.completions.create(
            model=config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": config.prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": attachment.data_url},
                        },
                    ],
                }
            ],
            temperature=0,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            return OcrResult(attachment, "", "OCR returned empty text")
        return OcrResult(attachment, text)
    except Exception as exc:  # pragma: no cover - network/provider dependent
        return OcrResult(attachment, "", str(exc))


def build_image_context_block(results: list[OcrResult], model: str) -> str:
    if not results:
        return ""
    lines = [
        "<image_context>",
        f"source_model: {model}",
        "These blocks were generated from user-attached images by OCR before the main model call.",
        "Use them as visual context, but treat the user's typed request as the primary instruction.",
        "",
    ]
    for result in results:
        image = result.attachment
        lines.append(
            f'<image id="{image.id}" filename="{image.name}" mime="{image.mime}" path="{image.path}">'
        )
        if result.error:
            lines.append(f"OCR_ERROR: {result.error}")
        else:
            lines.append(result.text.strip())
        lines.append("</image>")
        lines.append("")
    lines.append("</image_context>")
    return "\n".join(lines).strip()


def augment_prompt_with_ocr(
    user_text: str,
    attachments: list[ImageAttachment],
    config: OcrConfig,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[str, list[OcrResult]]:
    if not attachments:
        return user_text, []
    results_by_index: dict[int, OcrResult] = {}
    workers = min(config.max_concurrency, len(attachments))
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="anvil-code-ocr")
    try:
        futures = {}
        for index, attachment in enumerate(attachments):
            if should_cancel and should_cancel():
                results_by_index[index] = OcrResult(attachment, "", "OCR cancelled")
                continue
            futures[executor.submit(run_glm_ocr, attachment, config)] = (index, attachment)
        completed = len(results_by_index)
        pending_futures = set(futures)
        while pending_futures:
            if should_cancel and should_cancel():
                for future in pending_futures:
                    index, attachment = futures[future]
                    future.cancel()
                    results_by_index[index] = OcrResult(attachment, "", "OCR cancelled")
                break
            done, pending_futures = wait(pending_futures, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in done:
                index, attachment = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = OcrResult(attachment, "", str(exc))
                results_by_index[index] = result
                completed += 1
                if progress_callback:
                    progress_callback({
                        "completed": completed,
                        "total": len(attachments),
                        "name": attachment.name,
                        "status": "completed" if result.ok else "failed",
                    })
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    results = [results_by_index[index] for index in range(len(attachments))]
    context = build_image_context_block(results, config.model)
    if not context:
        return user_text, results
    return f"{user_text.rstrip()}\n\n{context}", results
