from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import httpx
from PIL import Image

from med_vlm_service.core.registry import ImageRecord, ImageRegistry
from med_vlm_service.prompts import load_prompt
from med_vlm_service.providers.roi_parser import parse_roi_from_text
from med_vlm_service.schema.roi import NormalizedROI, ROIExtractionResult

ImageMode = Literal["base64", "url", "auto"]

_DEFAULT_ONE_SHOT_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "asserts" / "block_example.png"
)
_DEFAULT_ONE_SHOT_EXAMPLE_PROMPT = (
    "1-shot 示例：先看这张参考图。红色框对应闭塞区域。"
    "随后请在待分析图像中按同一语义定位 ROI。"
)


class VLMProvider(ABC):
    name = "base"

    @abstractmethod
    async def detect_roi(
        self,
        *,
        image_records: list[ImageRecord],
        registry: ImageRegistry,
        task: str,
        target_image_index: int = 0,
    ) -> ROIExtractionResult:
        raise NotImplementedError


class OpenAILikeProvider(VLMProvider):
    api_key_env_name = "API_KEY"
    provider_error_name = "Provider"

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str,
        model: str,
        timeout_seconds: float,
        image_input_mode: ImageMode = "base64",
        prompt_template: str | None = None,
        enable_one_shot_example: bool = True,
        one_shot_example_path: str | Path | None = None,
        one_shot_example_prompt: str = _DEFAULT_ONE_SHOT_EXAMPLE_PROMPT,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.image_input_mode = image_input_mode
        self.prompt_template = prompt_template or load_prompt("roi_prompt.txt")
        self.enable_one_shot_example = enable_one_shot_example
        self.one_shot_example_path = self._resolve_one_shot_example_path(one_shot_example_path)
        self.one_shot_example_prompt = one_shot_example_prompt

    async def detect_roi(
        self,
        *,
        image_records: list[ImageRecord],
        registry: ImageRegistry,
        task: str,
        target_image_index: int = 0,
    ) -> ROIExtractionResult:
        if not self.api_key:
            raise ValueError(
                f"{self.api_key_env_name} is missing. Set it in environment or .env"
            )
        if not image_records:
            raise ValueError("image_records cannot be empty")
        if target_image_index < 0 or target_image_index >= len(image_records):
            raise ValueError(
                f"target_image_index out of range: {target_image_index}, "
                f"expected 0 <= index < {len(image_records)}"
            )

        target_image_record = image_records[target_image_index]
        image_urls = [
            self._build_image_payload_url(image_record=image_record, registry=registry)
            for image_record in image_records
        ]
        one_shot_image_url = self._build_one_shot_example_data_url()
        prompt = self._build_prompt(
            task=task,
            image_records=image_records,
            target_image_index=target_image_index,
        )

        payload = self._build_payload(
            prompt=prompt,
            image_urls=image_urls,
            target_image_index=target_image_index,
            one_shot_image_url=one_shot_image_url,
        )
        data = await self._post_chat_completions(payload)

        message = data["choices"][0]["message"]
        raw_text = self._flatten_message_content(message.get("content", ""))

        source_path = registry.resolve_path(target_image_record.image_id)
        width, height = await asyncio.to_thread(self._read_image_size, source_path)
        roi = self._parse_roi(raw_text, width=width, height=height)

        return ROIExtractionResult(
            image_id=target_image_record.image_id,
            provider=self.name,
            roi=roi,
            raw_response=raw_text,
        )

    def _build_prompt(
        self,
        *,
        task: str,
        image_records: list[ImageRecord],
        target_image_index: int,
    ) -> str:
        target_record = image_records[target_image_index]
        target_reference = target_record.remote_url or target_record.path
        all_references = "\n".join(
            f"{index + 1}. {record.remote_url or record.path}"
            for index, record in enumerate(image_records)
        )
        prompt = self.prompt_template.format(
            task=task,
            image_reference=target_reference,
            target_image_reference=target_reference,
            image_count=len(image_records),
            target_image_index=target_image_index + 1,
            image_references=all_references,
        )

        if len(image_records) > 1:
            prompt += (
                f"\n\n补充要求：当前输入包含 {len(image_records)} 张待分析图像。"
                f"你必须仅针对第 {target_image_index + 1} 张待分析图像输出 ROI JSON，"
                "其余图像只作为参考，不要为其单独返回结果。"
            )
        return prompt

    def _build_payload(
        self,
        *,
        prompt: str,
        image_urls: list[str],
        target_image_index: int,
        one_shot_image_url: str | None = None,
    ) -> dict[str, object]:
        if not image_urls:
            raise ValueError("image_urls cannot be empty")

        user_content: list[dict[str, object]] = [{"type": "text", "text": prompt}]

        if one_shot_image_url:
            user_content.extend(
                [
                    {"type": "text", "text": self.one_shot_example_prompt},
                    {"type": "image_url", "image_url": {"url": one_shot_image_url}},
                ]
            )

        for index, image_url in enumerate(image_urls):
            image_role = "目标图像" if index == target_image_index else "参考图像"
            user_content.extend(
                [
                    {"type": "text", "text": f"{image_role} {index + 1}"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]
            )

        return {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise ROI detector for medical images.",
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
        }

    def _parse_roi(self, raw_text: str, *, width: int, height: int) -> NormalizedROI:
        return parse_roi_from_text(raw_text, width=width, height=height)

    async def _post_chat_completions(self, payload: dict[str, object]) -> dict[str, object]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            try:
                response = await client.post(
                    self._chat_completions_url(),
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
            except httpx.ReadTimeout as exc:
                raise TimeoutError(
                    f"{self.provider_error_name} request timed out. "
                    f"Check {self.api_key_env_name} key/quota/upstream latency, "
                    "or lower request complexity / set MED_VLM_REQUEST_TIMEOUT_SECONDS."
                ) from exc
            except httpx.HTTPStatusError as exc:
                details = self._extract_error_message(exc.response)
                raise RuntimeError(
                    f"{self.provider_error_name} API error {exc.response.status_code}: {details}"
                ) from exc

            data = response.json()
            if not isinstance(data, dict):
                raise ValueError(f"Unexpected response payload: {data}")
            return data

    def _chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _build_image_payload_url(self, *, image_record: ImageRecord, registry: ImageRegistry) -> str:
        if self.image_input_mode == "url":
            if image_record.remote_url:
                return image_record.remote_url
            raise ValueError(
                "image_mode=url requires a remote URL. "
                "Use a URL input, pass remote_url for local/base64 input, "
                "or provide an uploader."
            )

        if self.image_input_mode == "auto" and image_record.remote_url:
            return image_record.remote_url

        return registry.to_base64_data_url(image_record.image_id)

    def _resolve_one_shot_example_path(self, path: str | Path | None) -> Path | None:
        if not self.enable_one_shot_example:
            return None
        if path is None:
            return _DEFAULT_ONE_SHOT_EXAMPLE_PATH
        return Path(path).expanduser().resolve()

    def _build_one_shot_example_data_url(self) -> str | None:
        if not self.enable_one_shot_example:
            return None
        if self.one_shot_example_path is None:
            return None
        if not self.one_shot_example_path.exists():
            raise FileNotFoundError(
                f"One-shot example image not found: {self.one_shot_example_path}"
            )
        return self._path_to_data_url(self.one_shot_example_path)

    @staticmethod
    def _flatten_message_content(content: object) -> str:
        if isinstance(content, str):
            return content

        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
                elif isinstance(item, str):
                    chunks.append(item)
            return "\n".join(chunks)

        return str(content)

    @staticmethod
    def _read_image_size(path: Path) -> tuple[int, int]:
        with Image.open(path) as image:
            return image.size

    @staticmethod
    def _path_to_data_url(path: Path) -> str:
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        body = response.text
        if not body:
            return "Empty error response"

        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return body[:500]

        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                message = error.get("message")
                if isinstance(message, str) and message.strip():
                    return message.strip()
            message = payload.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()

        return body[:500]
