from __future__ import annotations

from pathlib import Path

from promptvessel.providers.openai_compatible import (
    OpenAICompatibleVesselProvider,
    VesselResponse as QwenVesselResponse,
    VesselUsage as QwenUsage,
    image_to_data_url,
)


DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-vl-max-latest"


class QwenVLProvider(OpenAICompatibleVesselProvider):
    provider_name = "qwen-vl"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            model=model,
            api_key_env="QWEN_API_KEY",
            base_url_env="QWEN_BASE_URL",
            model_env="QWEN_MODEL",
            default_base_url=DEFAULT_QWEN_BASE_URL,
            default_model=DEFAULT_QWEN_MODEL,
            timeout_seconds=timeout_seconds,
        )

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
        return super().infer_vessel_boxes(
            ref1_path=ref1_path,
            ref2_path=ref2_path,
            target_grid_path=target_grid_path,
            prompt_text=prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
        )


__all__ = [
    "DEFAULT_QWEN_BASE_URL",
    "DEFAULT_QWEN_MODEL",
    "QwenUsage",
    "QwenVesselResponse",
    "QwenVLProvider",
    "image_to_data_url",
]
