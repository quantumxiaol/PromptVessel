from __future__ import annotations

from typing import Literal

from med_vlm_service.config import get_settings
from med_vlm_service.providers.base import OpenAILikeProvider
from med_vlm_service.providers.roi_parser import parse_roi_for_gemini
from med_vlm_service.schema.roi import NormalizedROI


class GeminiProvider(OpenAILikeProvider):
    name = "gemini-vl"
    api_key_env_name = "GEMINI_API_KEY"
    provider_error_name = "Gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        image_input_mode: Literal["base64", "url", "auto"] = "base64",
    ) -> None:
        settings = get_settings()
        super().__init__(
            api_key=api_key or settings.gemini_api_key,
            base_url=base_url or settings.gemini_base_url,
            model=model or settings.gemini_model,
            timeout_seconds=timeout_seconds or settings.request_timeout_seconds,
            image_input_mode=image_input_mode,
        )

    def _parse_roi(self, raw_text: str, *, width: int, height: int) -> NormalizedROI:
        return parse_roi_for_gemini(raw_text, width=width, height=height)
