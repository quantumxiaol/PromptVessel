from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Settings, get_settings
from .image_io import ensure_image_path, open_rgb, render_overlay, write_json
from .parsing import extract_json
from .prompts import build_prompt
from .schemas import AnnotationResponse


@dataclass
class LoadedModel:
    processor: Any
    model: Any
    device: str
    dtype: Any


class VLMAnnotator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._loaded: LoadedModel | None = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    @property
    def device(self) -> str:
        if self._loaded:
            return self._loaded.device
        return self.settings.device

    def load(self) -> LoadedModel:
        if self._loaded is not None:
            return self._loaded

        import torch
        from transformers import AutoProcessor

        source = self.settings.model_source
        if source == str(self.settings.model_path) and not self.settings.model_path_has_weights:
            raise RuntimeError(
                "Model directory exists but no complete weight file was found. "
                f"Rerun scripts/download_model.py to finish downloading: {self.settings.model_path}"
            )
        device = _select_device(self.settings.device)
        dtype = _select_dtype(self.settings.dtype, device)

        processor = AutoProcessor.from_pretrained(
            source,
            trust_remote_code=self.settings.trust_remote_code,
        )
        model = _load_model(
            source=source,
            dtype=dtype,
            trust_remote_code=self.settings.trust_remote_code,
        )
        model.to(device)
        model.eval()

        if device == "mps":
            torch.mps.empty_cache()

        self._loaded = LoadedModel(processor=processor, model=model, device=device, dtype=dtype)
        return self._loaded

    def annotate_paths(
        self,
        image_path: str | Path,
        example_original_path: str | Path | None = None,
        example_marked_path: str | Path | None = None,
        prompt: str | None = None,
        output_dir: str | Path | None = None,
        case_id: str | None = None,
        slice_index: int | None = None,
        save_overlay: bool = True,
        max_new_tokens: int | None = None,
    ) -> AnnotationResponse:
        started = time.perf_counter()
        target_path = ensure_image_path(image_path)
        example_original = ensure_image_path(example_original_path) if example_original_path else None
        example_marked = ensure_image_path(example_marked_path) if example_marked_path else None

        loaded = self.load()
        target_image = open_rgb(target_path)
        example_original_image = open_rgb(example_original) if example_original else None
        example_marked_image = open_rgb(example_marked) if example_marked else None

        raw_text = self._generate(
            loaded=loaded,
            target_image=target_image,
            target_name=target_path.name,
            example_original_image=example_original_image,
            example_marked_image=example_marked_image,
            prompt=build_prompt(prompt),
            max_new_tokens=max_new_tokens or self.settings.max_new_tokens,
        )
        parsed = extract_json(raw_text)

        out_dir = Path(output_dir).expanduser() if output_dir else self.settings.output_dir
        stem = _output_stem(target_path, case_id, slice_index)
        json_path = out_dir / f"{stem}.vlm.json"
        overlay_path = out_dir / f"{stem}.overlay.png"

        response_payload: dict[str, Any] = {
            "image_path": str(target_path),
            "model_source": self.settings.model_source,
            "device": loaded.device,
            "raw_text": raw_text,
            "parsed": parsed,
            "case_id": case_id,
            "slice_index": slice_index,
            "example_original_path": str(example_original) if example_original else None,
            "example_marked_path": str(example_marked) if example_marked else None,
        }
        write_json(json_path, response_payload)

        saved_overlay: Path | None = None
        if save_overlay and parsed:
            saved_overlay = render_overlay(target_path, parsed, overlay_path)

        elapsed = time.perf_counter() - started
        return AnnotationResponse(
            image_path=str(target_path),
            json_path=str(json_path),
            overlay_path=str(saved_overlay) if saved_overlay else None,
            model_source=self.settings.model_source,
            device=loaded.device,
            elapsed_seconds=round(elapsed, 3),
            raw_text=raw_text,
            parsed=parsed,
        )

    def _generate(
        self,
        loaded: LoadedModel,
        target_image: Image.Image,
        target_name: str,
        example_original_image: Image.Image | None,
        example_marked_image: Image.Image | None,
        prompt: str,
        max_new_tokens: int,
    ) -> str:
        import torch

        messages = _messages(
            target_name=target_name,
            target_image=target_image,
            example_original_image=example_original_image,
            example_marked_image=example_marked_image,
            prompt=prompt,
        )
        inputs = _processor_inputs(loaded.processor, messages, loaded.device, loaded.dtype)

        with torch.inference_mode():
            output_ids = loaded.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated_ids = output_ids[0][input_length:]
        return loaded.processor.decode(generated_ids, skip_special_tokens=True).strip()


def _messages(
    target_name: str,
    target_image: Image.Image,
    example_original_image: Image.Image | None,
    example_marked_image: Image.Image | None,
    prompt: str,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if example_original_image is not None and example_marked_image is not None:
        content.extend(
            [
                {"type": "text", "text": "参考标注示例：下面第一张是原始 CE 图，第二张是人工标记后的图。"},
                {"type": "image", "image": example_original_image},
                {"type": "image", "image": example_marked_image},
            ]
        )
    content.extend(
        [
            {"type": "text", "text": f"待处理 CE 图像：{target_name}。"},
            {"type": "image", "image": target_image},
            {"type": "text", "text": prompt},
        ]
    )
    return [{"role": "user", "content": content}]


def _processor_inputs(processor: Any, messages: list[dict[str, Any]], device: str, dtype: Any) -> dict[str, Any]:
    import torch

    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    except TypeError:
        rendered = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        images = _images_from_messages(messages)
        inputs = processor(text=rendered, images=images, return_tensors="pt")

    return {
        key: _move_value(value, device, dtype)
        for key, value in dict(inputs).items()
    }


def _move_value(value: Any, device: str, dtype: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        if torch.is_floating_point(value):
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    return value


def _images_from_messages(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        for item in message.get("content", []):
            if isinstance(item, dict) and item.get("type") == "image" and isinstance(item.get("image"), Image.Image):
                images.append(item["image"])
    return images


def _select_device(configured: str) -> str:
    import torch

    requested = configured.lower()
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _select_dtype(configured: str, device: str) -> Any:
    import torch

    requested = configured.lower()
    if requested in {"float32", "fp32"}:
        return torch.float32
    if requested in {"float16", "fp16", "half"}:
        return torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if device in {"mps", "cuda"}:
        return torch.float16
    return torch.float32


def _load_model(source: str, dtype: Any, trust_remote_code: bool) -> Any:
    errors: list[str] = []
    for class_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        try:
            transformers = __import__("transformers", fromlist=[class_name])
            model_cls = getattr(transformers, class_name)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{class_name}: {exc}")
            continue

        for dtype_key in ("torch_dtype", "dtype"):
            try:
                return model_cls.from_pretrained(
                    source,
                    **{dtype_key: dtype},
                    trust_remote_code=trust_remote_code,
                )
            except TypeError as exc:
                errors.append(f"{class_name}({dtype_key}): {exc}")
                continue
            except Exception as exc:
                errors.append(f"{class_name}({dtype_key}): {exc}")
                break

    joined = "\n".join(errors[-6:])
    raise RuntimeError(f"Unable to load VLM model from {source}.\n{joined}")


def _output_stem(image_path: Path, case_id: str | None, slice_index: int | None) -> str:
    parts = []
    if case_id:
        parts.append(_safe_part(case_id))
    if slice_index is not None:
        parts.append(f"slice{slice_index:04d}")
    parts.append(_safe_part(image_path.stem))
    return "_".join(parts)


def _safe_part(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)
