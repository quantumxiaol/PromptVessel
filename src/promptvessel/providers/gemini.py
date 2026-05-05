from __future__ import annotations

from pathlib import Path

from promptvessel.providers.openai_compatible import (
    OpenAICompatibleVesselProvider,
    VesselResponse as GeminiVesselResponse,
    VesselUsage as GeminiUsage,
    image_to_data_url,
)


DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GEMINI_MODEL = "gemini-3.1-pro-preview-thinking"


class GeminiProvider(OpenAICompatibleVesselProvider):
    provider_name = "gemini-vl"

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
            api_key_env="GEMINI_API_KEY",
            base_url_env="GEMINI_BASE_URL",
            model_env="GEMINI_MODEL",
            default_base_url=DEFAULT_GEMINI_BASE_URL,
            default_model=DEFAULT_GEMINI_MODEL,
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
    ) -> GeminiVesselResponse:
        return super().infer_vessel_boxes(
            ref1_path=ref1_path,
            ref2_path=ref2_path,
            target_grid_path=target_grid_path,
            prompt_text=prompt_text,
            max_tokens=max_tokens,
            temperature=temperature,
        )


__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "GeminiProvider",
    "GeminiUsage",
    "GeminiVesselResponse",
    "image_to_data_url",
]
