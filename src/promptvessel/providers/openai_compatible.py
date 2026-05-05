from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI


@dataclass(frozen=True)
class VesselUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True)
class VesselResponse:
    raw_text: str
    model: str
    finish_reason: str | None
    usage: VesselUsage
    request_seconds: float


class OpenAICompatibleVesselProvider:
    """OpenAI-compatible multimodal chat client for vessel-box prompting."""

    provider_name = "openai-compatible"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str | None,
        model: str | None,
        api_key_env: str,
        base_url_env: str,
        model_env: str,
        default_base_url: str,
        default_model: str,
        timeout_seconds: float = 120.0,
        max_tokens_parameter: str = "max_tokens",
        include_temperature: bool = True,
    ) -> None:
        self.api_key_env = api_key_env
        self.base_url_env = base_url_env
        self.model_env = model_env
        self.api_key = api_key or os.getenv(api_key_env)
        self.base_url = (base_url or os.getenv(base_url_env) or default_base_url).rstrip("/")
        self.model = model or os.getenv(model_env) or default_model
        self.timeout_seconds = timeout_seconds
        self.max_tokens_parameter = max_tokens_parameter
        self.include_temperature = include_temperature
        if not self.api_key:
            raise ValueError(f"{api_key_env} is missing. Set it in environment or .env.")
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
    ) -> VesselResponse:
        started = time.perf_counter()
        create_kwargs: dict[str, object] = {
            "model": self.model,
            "messages": build_messages(
                ref1_path=ref1_path,
                ref2_path=ref2_path,
                target_grid_path=target_grid_path,
                prompt_text=prompt_text,
            ),
            self.max_tokens_parameter: max_tokens,
        }
        if self.include_temperature:
            create_kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(
            **create_kwargs,
        )
        request_seconds = time.perf_counter() - started

        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return VesselResponse(
            raw_text=choice.message.content or "",
            model=getattr(response, "model", self.model) or self.model,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=VesselUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            ),
            request_seconds=request_seconds,
        )


def build_messages(
    *,
    ref1_path: str | Path,
    ref2_path: str | Path,
    target_grid_path: str | Path,
    prompt_text: str,
) -> list[dict[str, object]]:
    return [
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
                {"type": "image_url", "image_url": {"url": image_to_data_url(ref1_path)}},
                {
                    "type": "text",
                    "text": "Reference 2：左侧是 CTA CE 原图，右侧是人工/标签投影出的血管区域。",
                },
                {"type": "image_url", "image_url": {"url": image_to_data_url(ref2_path)}},
                {
                    "type": "text",
                    "text": "Target：这是待处理 CTA CE 原图，带黄色网格。只在这张 Target 上输出候选框。",
                },
                {"type": "image_url", "image_url": {"url": image_to_data_url(target_grid_path)}},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]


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
