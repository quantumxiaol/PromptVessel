from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from infer_vessel_boxes import parse_json_object, render_overlay  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL_PATH = PROJECT_ROOT / "modelsweights/gemma-4-e4b"
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt"
DEFAULT_TEST_DATA_DIR = PROJECT_ROOT / "test_data"


@dataclass(frozen=True)
class LoadedModel:
    processor: Any
    model: Any
    device: str
    dtype: Any


@dataclass(frozen=True)
class GenerateResult:
    raw_text: str
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    preprocess_seconds: float
    generate_seconds: float
    decode_seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load local Gemma, run one CTA CE slice with two prompt examples, and save JSON + overlay."
    )
    parser.add_argument("--target", default=None, help="Target slice image. Defaults to the first image in test_data/.")
    parser.add_argument("--test-data-dir", default=str(DEFAULT_TEST_DATA_DIR), help="Used only when --target is omitted.")
    parser.add_argument("--prompt-dir", default=str(DEFAULT_PROMPT_DIR), help="Directory containing ref panels and prompt text.")
    parser.add_argument("--ref1", default=None, help="Reference 1 panel. Defaults to <prompt-dir>/ref1_panel.png.")
    parser.add_argument("--ref2", default=None, help="Reference 2 panel. Defaults to <prompt-dir>/ref2_panel.png.")
    parser.add_argument(
        "--prompt-text",
        default=None,
        help="Prompt text file. Defaults to <prompt-dir>/vessel_boxes_prompt.txt, with built-in fallback.",
    )
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Local Gemma model directory.")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, cpu, or explicit torch device.")
    parser.add_argument("--dtype", default="auto", help="auto, float16, bfloat16, or float32.")
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--grid-step", type=int, default=64)
    parser.add_argument("--out-json", default=None, help="Defaults to <target_stem>_processed.json beside target.")
    parser.add_argument("--out-overlay", default=None, help="Defaults to <target_stem>_processed.png beside target.")
    parser.add_argument("--out-mask", default=None, help="Defaults to <target_stem>_processed_mask.png beside target.")
    parser.add_argument("--out-report", default=None, help="Defaults to <target_stem>_processed_report.json beside target.")
    parser.add_argument("--save-target-grid", action="store_true", help="Also save the grid image sent to the VLM.")
    parser.add_argument("--print-prompt", action="store_true", help="Print the full prompt text to stdout.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_path = resolve_target(args.target, args.test_data_dir)
    prompt_dir = Path(args.prompt_dir).expanduser()
    ref1_path = Path(args.ref1).expanduser() if args.ref1 else prompt_dir / "ref1_panel.png"
    ref2_path = Path(args.ref2).expanduser() if args.ref2 else prompt_dir / "ref2_panel.png"
    prompt_path = Path(args.prompt_text).expanduser() if args.prompt_text else prompt_dir / "vessel_boxes_prompt.txt"

    ensure_file(target_path, "target image")
    ensure_file(ref1_path, "reference 1 panel")
    ensure_file(ref2_path, "reference 2 panel")

    out_json = Path(args.out_json).expanduser() if args.out_json else target_path.with_name(f"{target_path.stem}_processed.json")
    out_overlay = (
        Path(args.out_overlay).expanduser() if args.out_overlay else target_path.with_name(f"{target_path.stem}_processed.png")
    )
    out_mask = Path(args.out_mask).expanduser() if args.out_mask else target_path.with_name(f"{target_path.stem}_processed_mask.png")
    out_report = (
        Path(args.out_report).expanduser()
        if args.out_report
        else target_path.with_name(f"{target_path.stem}_processed_report.json")
    )

    total_started = time.perf_counter()
    prep_started = time.perf_counter()
    ref1 = Image.open(ref1_path).convert("RGB")
    ref2 = Image.open(ref2_path).convert("RGB")
    target_raw = Image.open(target_path).convert("RGB")
    target_grid = render_grid(target_raw, step=args.grid_step)
    target_grid_path: Path | None = None
    if args.save_target_grid:
        target_grid_path = target_path.with_name(f"{target_path.stem}_vlm_grid.png")
        target_grid.save(target_grid_path)

    prompt_text = build_prompt_text(prompt_path, max_boxes=args.max_boxes)
    prep_seconds = time.perf_counter() - prep_started
    if args.print_prompt:
        print("----- PROMPT TEXT BEGIN -----")
        print(prompt_text)
        print("----- PROMPT TEXT END -----")

    memory_before_load = memory_snapshot("before_load", None)
    load_started = time.perf_counter()
    loaded = load_model(args.model_path, args.device, args.dtype)
    load_seconds = time.perf_counter() - load_started
    memory_after_load = memory_snapshot("after_load", loaded.device)

    generation = generate(
        loaded=loaded,
        ref1=ref1,
        ref2=ref2,
        target_grid=target_grid,
        prompt_text=prompt_text,
        max_new_tokens=args.max_new_tokens,
    )
    memory_after_generate = memory_snapshot("after_generate", loaded.device)

    parse_started = time.perf_counter()
    result = parse_json_object(generation.raw_text)
    boxes = result.get("boxes", [])
    result["boxes"] = boxes[: args.max_boxes] if isinstance(boxes, list) else []
    parse_seconds = time.perf_counter() - parse_started

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    render_started = time.perf_counter()
    render_overlay(target_path, result, out_overlay, out_mask)
    render_seconds = time.perf_counter() - render_started
    total_seconds = time.perf_counter() - total_started

    report = {
        "target": {
            "path": str(target_path),
            "size": list(target_raw.size),
            "grid_size": list(target_grid.size),
            "grid_step": args.grid_step,
            "grid_path": str(target_grid_path) if target_grid_path else None,
        },
        "references": {
            "ref1": {"path": str(ref1_path), "size": list(ref1.size)},
            "ref2": {"path": str(ref2_path), "size": list(ref2.size)},
        },
        "prompt": {
            "path": str(prompt_path) if prompt_path.exists() else None,
            "chars": len(prompt_text),
            "text": prompt_text,
        },
        "model": {
            "path": str(Path(args.model_path).expanduser()),
            "device": loaded.device,
            "dtype": str(loaded.dtype),
            "max_new_tokens": args.max_new_tokens,
            "max_boxes": args.max_boxes,
        },
        "tokens": {
            "input_tokens": generation.input_tokens,
            "output_tokens": generation.output_tokens,
            "total_tokens": generation.total_tokens,
        },
        "timing_seconds": {
            "prepare_images_and_prompt": round(prep_seconds, 3),
            "load_model": round(load_seconds, 3),
            "processor_preprocess": round(generation.preprocess_seconds, 3),
            "generate": round(generation.generate_seconds, 3),
            "decode": round(generation.decode_seconds, 3),
            "parse_json": round(parse_seconds, 3),
            "render_overlay": round(render_seconds, 3),
            "total": round(total_seconds, 3),
        },
        "memory": {
            "before_load": memory_before_load,
            "after_load": memory_after_load,
            "after_generate": memory_after_generate,
        },
        "outputs": {
            "json": str(out_json),
            "overlay": str(out_overlay),
            "mask": str(out_mask),
            "report": str(out_report),
            "box_count": len(result.get("boxes", [])) if isinstance(result.get("boxes"), list) else 0,
        },
        "raw_text": generation.raw_text,
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with out_report.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"Target: {target_path}")
    print(f"Reference 1: {ref1_path} size={ref1.size}")
    print(f"Reference 2: {ref2_path} size={ref2.size}")
    print(f"Prompt: {prompt_path if prompt_path.exists() else '<built-in fallback>'} chars={len(prompt_text)}")
    print(f"Model: {Path(args.model_path).expanduser()} device={loaded.device} dtype={loaded.dtype}")
    print(
        "Tokens: "
        f"input={generation.input_tokens} output={generation.output_tokens} total={generation.total_tokens}"
    )
    print(
        "Timing seconds: "
        f"prepare={prep_seconds:.3f} load={load_seconds:.3f} "
        f"preprocess={generation.preprocess_seconds:.3f} generate={generation.generate_seconds:.3f} "
        f"decode={generation.decode_seconds:.3f} parse={parse_seconds:.3f} render={render_seconds:.3f} "
        f"total={total_seconds:.3f}"
    )
    print(f"Memory after load: {format_memory_line(memory_after_load)}")
    print(f"Memory after generate: {format_memory_line(memory_after_generate)}")
    print(f"JSON: {out_json}")
    print(f"Overlay: {out_overlay}")
    print(f"Mask: {out_mask}")
    print(f"Report: {out_report}")


def resolve_target(target: str | None, test_data_dir: str) -> Path:
    if target:
        return Path(target).expanduser().resolve()
    directory = Path(test_data_dir).expanduser()
    images = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise FileNotFoundError(f"No image found in test data directory: {directory}")
    return images[0].resolve()


def ensure_file(path: Path, label: str) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def build_prompt_text(prompt_path: Path, max_boxes: int) -> str:
    if prompt_path.exists():
        template = prompt_path.read_text(encoding="utf-8")
    else:
        template = DEFAULT_PROMPT_TEXT
    return template.replace("{max_boxes}", str(max_boxes)).strip()


def render_grid(raw: Image.Image, step: int) -> Image.Image:
    image = raw.convert("RGBA")
    grid = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(grid)
    width, height = image.size
    for x in range(0, width, step):
        draw.line([(x, 0), (x, height)], fill=(255, 220, 0, 92), width=1)
        if x > 0:
            draw.text((x + 2, 2), str(x), fill=(255, 230, 0, 180))
    for y in range(0, height, step):
        draw.line([(0, y), (width, y)], fill=(255, 220, 0, 92), width=1)
        if y > 0:
            draw.text((2, y + 2), str(y), fill=(255, 230, 0, 180))
    return Image.alpha_composite(image, grid).convert("RGB")


def load_model(model_path: str, configured_device: str, configured_dtype: str) -> LoadedModel:
    import torch
    from transformers import AutoProcessor

    source = str(Path(model_path).expanduser())
    device = select_device(configured_device)
    dtype = select_dtype(configured_dtype, device)

    processor = AutoProcessor.from_pretrained(source, trust_remote_code=True)
    model = load_model_class(source=source, dtype=dtype)
    model.to(device)
    model.eval()

    if device == "mps":
        torch.mps.empty_cache()
    return LoadedModel(processor=processor, model=model, device=device, dtype=dtype)


def load_model_class(source: str, dtype: Any) -> Any:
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
                return model_cls.from_pretrained(source, **{dtype_key: dtype}, trust_remote_code=True)
            except TypeError as exc:
                errors.append(f"{class_name}({dtype_key}): {exc}")
                continue
            except Exception as exc:
                errors.append(f"{class_name}({dtype_key}): {exc}")
                break

    raise RuntimeError("Unable to load Gemma model:\n" + "\n".join(errors[-6:]))


def generate(
    loaded: LoadedModel,
    ref1: Image.Image,
    ref2: Image.Image,
    target_grid: Image.Image,
    prompt_text: str,
    max_new_tokens: int,
) -> GenerateResult:
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Reference 1：左侧是 CTA CE 原图，右侧是人工/标签投影出的血管区域。"},
                {"type": "image", "image": ref1},
                {"type": "text", "text": "Reference 2：左侧是 CTA CE 原图，右侧是人工/标签投影出的血管区域。"},
                {"type": "image", "image": ref2},
                {"type": "text", "text": "Target：这是待处理 CTA CE 原图，带黄色网格。只在这张 Target 上输出候选框。"},
                {"type": "image", "image": target_grid},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    preprocess_started = time.perf_counter()
    inputs = processor_inputs(loaded.processor, messages, loaded.device, loaded.dtype)
    preprocess_seconds = time.perf_counter() - preprocess_started
    input_tokens = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else None

    reset_peak_memory_stats(loaded.device)

    generate_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = loaded.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    generate_seconds = time.perf_counter() - generate_started

    input_length = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
    generated_ids = output_ids[0][input_length:]
    output_tokens = int(generated_ids.shape[-1]) if hasattr(generated_ids, "shape") else None
    total_tokens = int(output_ids.shape[-1]) if hasattr(output_ids, "shape") else None

    decode_started = time.perf_counter()
    raw_text = loaded.processor.decode(generated_ids, skip_special_tokens=True).strip()
    decode_seconds = time.perf_counter() - decode_started
    return GenerateResult(
        raw_text=raw_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        preprocess_seconds=preprocess_seconds,
        generate_seconds=generate_seconds,
        decode_seconds=decode_seconds,
    )


def processor_inputs(processor: Any, messages: list[dict[str, Any]], device: str, dtype: Any) -> dict[str, Any]:
    try:
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    except TypeError:
        rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        images = images_from_messages(messages)
        inputs = processor(text=rendered, images=images, return_tensors="pt")
    return {key: move_value(value, device, dtype) for key, value in dict(inputs).items()}


def images_from_messages(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        for item in message.get("content", []):
            if isinstance(item, dict) and item.get("type") == "image" and isinstance(item.get("image"), Image.Image):
                images.append(item["image"])
    return images


def move_value(value: Any, device: str, dtype: Any) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        if torch.is_floating_point(value):
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    return value


def select_device(configured: str) -> str:
    import torch

    requested = configured.lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_dtype(configured: str, device: str) -> Any:
    import torch

    requested = configured.lower()
    if requested in {"float32", "fp32"}:
        return torch.float32
    if requested in {"float16", "fp16", "half"}:
        return torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if device == "cuda":
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def reset_peak_memory_stats(device: str) -> None:
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def memory_snapshot(stage: str, device: str | None) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "stage": stage,
        "process_max_rss_mb": round(max_rss_mb(), 2),
    }
    try:
        import torch

        if device and device.startswith("cuda") and torch.cuda.is_available():
            snapshot["cuda"] = {
                "device_name": torch.cuda.get_device_name(),
                "memory_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
                "memory_reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
                "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
                "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
            }
        if device == "mps" and hasattr(torch, "mps"):
            mps_info: dict[str, Any] = {}
            for attr in ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory"):
                fn = getattr(torch.mps, attr, None)
                if callable(fn):
                    try:
                        mps_info[f"{attr}_mb"] = round(fn() / 1024**2, 2)
                    except Exception:
                        pass
            if mps_info:
                snapshot["mps"] = mps_info
    except Exception as exc:
        snapshot["accelerator_memory_error"] = str(exc)
    return snapshot


def max_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system().lower() == "darwin":
        return value / 1024**2
    return value / 1024.0


def format_memory_line(snapshot: dict[str, Any]) -> str:
    parts = [f"process_max_rss_mb={snapshot.get('process_max_rss_mb')}"]
    cuda = snapshot.get("cuda")
    if isinstance(cuda, dict):
        parts.append(f"cuda_allocated_mb={cuda.get('memory_allocated_mb')}")
        parts.append(f"cuda_reserved_mb={cuda.get('memory_reserved_mb')}")
        parts.append(f"cuda_peak_allocated_mb={cuda.get('max_memory_allocated_mb')}")
    mps = snapshot.get("mps")
    if isinstance(mps, dict):
        parts.extend(f"{key}={value}" for key, value in mps.items())
    return " ".join(parts)


DEFAULT_PROMPT_TEXT = """
你是 CTA CE 图像的血管候选区域标注助手。

任务：
- 学习两张 reference 中右侧红色区域的标注风格。
- 只在 Target 图上输出候选血管区域。
- 输出 coarse candidate boxes，用于叠加到原图上辅助医生查看，不要输出像素级 mask。
- 坐标必须是 Target 图全幅的归一化 box_2d，格式为 [ymin, xmin, ymax, xmax]，每个数值范围 0 到 1000。
- 最多输出 {max_boxes} 个 box。
- 不要标注明显骨头、颅底骨质、钙化、界面文字、黄色网格线、窗体 UI。
- 对贴骨、疑似漏标、疑似血管断裂处，可以用 possible_vessel 或 uncertain_low_confidence。

只输出 JSON，不要输出 Markdown、解释文字或代码块。JSON schema：
{
  "boxes": [
    {
      "label": "vessel_candidate",
      "confidence": 0.0,
      "box_2d": [0, 0, 0, 0],
      "note": "short note"
    }
  ],
  "global_note": "short note"
}
"""


if __name__ == "__main__":
    main()
