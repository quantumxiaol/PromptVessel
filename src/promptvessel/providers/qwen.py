from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI


DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-vl-max-latest"


@dataclass(frozen=True)
class QwenUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class QwenVesselResponse:
    raw_text: str
    model: str
    finish_reason: str | None
    usage: QwenUsage
    request_seconds: float


class QwenVLProvider:
    """Thin DashScope/OpenAI-compatible client for vessel-box prompting."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        self.base_url = (base_url or os.getenv("QWEN_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
        self.model = model or os.getenv("QWEN_MODEL") or DEFAULT_QWEN_MODEL
        self.timeout_seconds = timeout_seconds
        if not self.api_key:
            raise ValueError("QWEN_API_KEY is missing. Set it in environment or .env.")
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout_seconds)

    def infer_vessel_boxes(
        self,
        *,
        ref1_path: str | Path,
        ref2_path: str | Path,
        target_grid_path: str | Path,
        prompt_text: str,
        max_tokens: int = 1800,
        temperature: float = 0.0,
    ) -> QwenVesselResponse:
        messages = [
            {
                "role": "system",
                "content": "You are a precise CTA CE vessel candidate region detector. Return only JSON.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Reference 1：左侧是 CTA CE 原图，右侧是人工/标签投影出的血管区域。",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_url(ref1_path)},
                    },
                    {
                        "type": "text",
                        "text": "Reference 2：左侧是 CTA CE 原图，右侧是人工/标签投影出的血管区域。",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_url(ref2_path)},
                    },
                    {
                        "type": "text",
                        "text": "Target：这是待处理 CTA CE 原图，带黄色网格。只在这张 Target 上输出候选框。",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_to_data_url(target_grid_path)},
                    },
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]

        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        request_seconds = time.perf_counter() - started

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return QwenVesselResponse(
            raw_text=choice.message.content or "",
            model=getattr(response, "model", self.model) or self.model,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=QwenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            ),
            request_seconds=request_seconds,
        )


def image_to_data_url(path: str | Path) -> str:
    image_path = Path(path).expanduser()
    mime = mime_type_for_path(image_path)
    with image_path.open("rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def mime_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"
