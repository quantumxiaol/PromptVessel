from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from infer_vessel_boxes import parse_json_object, render_overlay  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_PROMPT_DIR = PROJECT_ROOT / "prompt"
DEFAULT_TEST_DATA_DIR = PROJECT_ROOT / "test_data"


def build_api_parser(
    *,
    description: str,
    provider_name: str,
    default_base_url: str,
    default_model: str,
    default_output_suffix: str,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--target", default=None, help="Target slice image. Defaults to the first image in test_data/.")
    parser.add_argument("--test-data-dir", default=str(DEFAULT_TEST_DATA_DIR), help="Used only when --target is omitted.")
    parser.add_argument("--prompt-dir", default=str(DEFAULT_PROMPT_DIR), help="Directory containing ref panels and prompt text.")
    parser.add_argument("--ref1", default=None, help="Reference 1 panel. Defaults to <prompt-dir>/ref1_panel.png.")
    parser.add_argument("--ref2", default=None, help="Reference 2 panel. Defaults to <prompt-dir>/ref2_panel.png.")
    parser.add_argument(
        "--prompt-text",
        default=None,
        help="Prompt text file. Defaults to <prompt-dir>/vessel_boxes_prompt.txt.",
    )
    parser.add_argument("--base-url", default=None, help=f"Defaults to provider env or {default_base_url}.")
    parser.add_argument("--model", default=None, help=f"Defaults to provider env or {default_model}.")
    parser.add_argument("--api-key", default=None, help=f"Defaults to {provider_name.upper()} API key env.")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=1800)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--grid-step", type=int, default=64)
    parser.add_argument("--output-suffix", default=default_output_suffix)
    parser.add_argument("--out-json", default=None, help="Defaults to <target_stem><output-suffix>.json beside target.")
    parser.add_argument("--out-overlay", default=None, help="Defaults to <target_stem><output-suffix>.png beside target.")
    parser.add_argument(
        "--out-mask",
        default=None,
        help="Defaults to <target_stem><output-suffix>_mask.png beside target.",
    )
    parser.add_argument(
        "--out-report",
        default=None,
        help="Defaults to <target_stem><output-suffix>_report.json beside target.",
    )
    parser.add_argument("--save-target-grid", action="store_true", help=f"Also save the grid image sent to {provider_name}.")
    parser.add_argument("--print-prompt", action="store_true", help="Print the full prompt text to stdout.")
    return parser


def run_api_single_slice(
    *,
    args: argparse.Namespace,
    provider_cls: type,
    provider_label: str,
    grid_name: str,
) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv()

    target_path = resolve_target(args.target, args.test_data_dir)
    prompt_dir = Path(args.prompt_dir).expanduser()
    ref1_path = Path(args.ref1).expanduser() if args.ref1 else prompt_dir / "ref1_panel.png"
    ref2_path = Path(args.ref2).expanduser() if args.ref2 else prompt_dir / "ref2_panel.png"
    prompt_path = Path(args.prompt_text).expanduser() if args.prompt_text else prompt_dir / "vessel_boxes_prompt.txt"

    ensure_file(target_path, "target image")
    ensure_file(ref1_path, "reference 1 panel")
    ensure_file(ref2_path, "reference 2 panel")
    ensure_file(prompt_path, "prompt text")

    out_json = Path(args.out_json).expanduser() if args.out_json else target_path.with_name(f"{target_path.stem}{args.output_suffix}.json")
    out_overlay = (
        Path(args.out_overlay).expanduser()
        if args.out_overlay
        else target_path.with_name(f"{target_path.stem}{args.output_suffix}.png")
    )
    out_mask = (
        Path(args.out_mask).expanduser()
        if args.out_mask
        else target_path.with_name(f"{target_path.stem}{args.output_suffix}_mask.png")
    )
    out_report = (
        Path(args.out_report).expanduser()
        if args.out_report
        else target_path.with_name(f"{target_path.stem}{args.output_suffix}_report.json")
    )

    total_started = time.perf_counter()
    prep_started = time.perf_counter()
    ref1 = Image.open(ref1_path).convert("RGB")
    ref2 = Image.open(ref2_path).convert("RGB")
    target_raw = Image.open(target_path).convert("RGB")
    target_grid = render_grid(target_raw, step=args.grid_step)
    prompt_text = build_prompt_text(prompt_path, max_boxes=args.max_boxes)
    prep_seconds = time.perf_counter() - prep_started

    if args.print_prompt:
        print("----- PROMPT TEXT BEGIN -----")
        print(prompt_text)
        print("----- PROMPT TEXT END -----")

    target_grid_path, cleanup_grid = write_target_grid(target_path, target_grid, save=args.save_target_grid, grid_name=grid_name)
    provider = provider_cls(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        timeout_seconds=args.timeout,
    )

    try:
        response = provider.infer_vessel_boxes(
            ref1_path=ref1_path,
            ref2_path=ref2_path,
            target_grid_path=target_grid_path,
            prompt_text=prompt_text,
            max_tokens=args.max_tokens,
            temperature=0.0,
        )

        parse_started = time.perf_counter()
        result = parse_json_object(response.raw_text)
        boxes = result.get("boxes", [])
        result["boxes"] = boxes[: args.max_boxes] if isinstance(boxes, list) else []
        parse_seconds = time.perf_counter() - parse_started

        write_json(out_json, result)

        render_started = time.perf_counter()
        render_overlay(target_path, result, out_overlay, out_mask)
        render_seconds = time.perf_counter() - render_started
        total_seconds = time.perf_counter() - total_started

        report = build_report(
            args=args,
            provider_label=provider_label,
            target_path=target_path,
            target_raw=target_raw,
            target_grid=target_grid,
            target_grid_path=target_grid_path,
            ref1_path=ref1_path,
            ref1=ref1,
            ref2_path=ref2_path,
            ref2=ref2,
            prompt_path=prompt_path,
            prompt_text=prompt_text,
            provider=provider,
            response=response,
            result=result,
            outputs={
                "json": str(out_json),
                "overlay": str(out_overlay),
                "mask": str(out_mask),
                "report": str(out_report),
            },
            timing={
                "prepare_images_and_prompt": prep_seconds,
                "api_request": response.request_seconds,
                "parse_json": parse_seconds,
                "render_overlay": render_seconds,
                "total": total_seconds,
            },
        )
        write_json(out_report, report)

        print_summary(
            target_path=target_path,
            ref1_path=ref1_path,
            ref1=ref1,
            ref2_path=ref2_path,
            ref2=ref2,
            prompt_path=prompt_path,
            prompt_text=prompt_text,
            provider=provider,
            provider_label=provider_label,
            response=response,
            timing=report["timing_seconds"],
            outputs=report["outputs"],
        )
    except Exception as exc:
        total_seconds = time.perf_counter() - total_started
        write_json(
            out_report,
            {
                "error": str(exc),
                "target": {"path": str(target_path), "size": list(target_raw.size)},
                "references": {
                    "ref1": {"path": str(ref1_path), "size": list(ref1.size)},
                    "ref2": {"path": str(ref2_path), "size": list(ref2.size)},
                },
                "prompt": {"path": str(prompt_path), "chars": len(prompt_text), "text": prompt_text},
                "provider": {
                    "name": provider_label,
                    "base_url": provider.base_url if "provider" in locals() else args.base_url,
                    "model": provider.model if "provider" in locals() else args.model,
                },
                "timing_seconds": {"prepare_images_and_prompt": round(prep_seconds, 3), "total": round(total_seconds, 3)},
            },
        )
        raise
    finally:
        if cleanup_grid:
            target_grid_path.unlink(missing_ok=True)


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
    return prompt_path.read_text(encoding="utf-8").replace("{max_boxes}", str(max_boxes)).strip()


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


def write_target_grid(target_path: Path, target_grid: Image.Image, *, save: bool, grid_name: str) -> tuple[Path, bool]:
    if save:
        path = target_path.with_name(f"{target_path.stem}_{grid_name}_grid.png")
        target_grid.save(path)
        return path, False

    handle = tempfile.NamedTemporaryFile(prefix=f"{target_path.stem}_{grid_name}_grid_", suffix=".png", delete=False)
    path = Path(handle.name)
    handle.close()
    target_grid.save(path)
    return path, True


def build_report(
    *,
    args: argparse.Namespace,
    provider_label: str,
    target_path: Path,
    target_raw: Image.Image,
    target_grid: Image.Image,
    target_grid_path: Path,
    ref1_path: Path,
    ref1: Image.Image,
    ref2_path: Path,
    ref2: Image.Image,
    prompt_path: Path,
    prompt_text: str,
    provider: Any,
    response: Any,
    result: dict[str, object],
    outputs: dict[str, str],
    timing: dict[str, float],
) -> dict[str, object]:
    return {
        "target": {
            "path": str(target_path),
            "size": list(target_raw.size),
            "grid_size": list(target_grid.size),
            "grid_step": args.grid_step,
            "grid_path": str(target_grid_path) if args.save_target_grid else None,
        },
        "references": {
            "ref1": {"path": str(ref1_path), "size": list(ref1.size)},
            "ref2": {"path": str(ref2_path), "size": list(ref2.size)},
        },
        "prompt": {"path": str(prompt_path), "chars": len(prompt_text), "text": prompt_text},
        "provider": {
            "name": provider_label,
            "base_url": provider.base_url,
            "model": provider.model,
            "response_model": response.model,
            "finish_reason": response.finish_reason,
            "timeout_seconds": args.timeout,
            "max_tokens": args.max_tokens,
            "max_boxes": args.max_boxes,
        },
        "tokens": {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        },
        "timing_seconds": {key: round(value, 3) for key, value in timing.items()},
        "outputs": {
            **outputs,
            "box_count": len(result.get("boxes", [])) if isinstance(result.get("boxes"), list) else 0,
        },
        "raw_text": response.raw_text,
    }


def print_summary(
    *,
    target_path: Path,
    ref1_path: Path,
    ref1: Image.Image,
    ref2_path: Path,
    ref2: Image.Image,
    prompt_path: Path,
    prompt_text: str,
    provider: Any,
    provider_label: str,
    response: Any,
    timing: dict[str, float],
    outputs: dict[str, object],
) -> None:
    print(f"Target: {target_path}")
    print(f"Reference 1: {ref1_path} size={ref1.size}")
    print(f"Reference 2: {ref2_path} size={ref2.size}")
    print(f"Prompt: {prompt_path} chars={len(prompt_text)}")
    print(f"Provider: {provider_label} base_url={provider.base_url} model={provider.model}")
    print(
        "Tokens: "
        f"input={response.usage.prompt_tokens} "
        f"output={response.usage.completion_tokens} "
        f"total={response.usage.total_tokens}"
    )
    print(
        "Timing seconds: "
        f"prepare={timing['prepare_images_and_prompt']:.3f} "
        f"api_request={timing['api_request']:.3f} "
        f"parse={timing['parse_json']:.3f} "
        f"render={timing['render_overlay']:.3f} "
        f"total={timing['total']:.3f}"
    )
    print(f"Finish reason: {response.finish_reason}")
    print(f"JSON: {outputs['json']}")
    print(f"Overlay: {outputs['overlay']}")
    print(f"Mask: {outputs['mask']}")
    print(f"Report: {outputs['report']}")


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
