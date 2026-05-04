from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_image_path(path: str | Path) -> Path:
    image_path = Path(path).expanduser()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if image_path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image suffix: {image_path.suffix}")
    return image_path.resolve()


def open_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def list_images(image_dir: str | Path) -> list[Path]:
    directory = Path(image_dir).expanduser()
    if not directory.exists():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    images = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(images, key=natural_key)


def natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return output_path


def render_overlay(
    image_path: str | Path,
    annotation: dict[str, Any],
    output_path: str | Path,
) -> Path:
    source = open_rgb(image_path).convert("RGBA")
    width, height = source.size
    overlay = Image.new("RGBA", source.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    regions = annotation.get("vessel_regions") or []
    if not isinstance(regions, list):
        regions = []

    for index, region in enumerate(regions, start=1):
        if not isinstance(region, dict):
            continue
        coord_space = str(region.get("coord_space", "")).lower()
        polygon = _points(region.get("points_2d"), width, height, coord_space)
        bbox = _bbox(region.get("bbox_2d"), width, height, coord_space)

        if polygon and len(polygon) >= 3:
            draw.polygon(polygon, fill=(255, 48, 48, 72), outline=(255, 0, 0, 230))
        if bbox:
            draw.rectangle(bbox, outline=(255, 0, 0, 255), width=3)
            _draw_label(draw, bbox, index, region)

    combined = Image.alpha_composite(source, overlay).convert("RGB")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output)
    return output


def _draw_label(draw: ImageDraw.ImageDraw, bbox: tuple[int, int, int, int], index: int, region: dict[str, Any]) -> None:
    confidence = region.get("confidence")
    suffix = ""
    if isinstance(confidence, int | float):
        suffix = f" {confidence:.2f}"
    text = f"{index}{suffix}"
    x1, y1, _x2, _y2 = bbox
    label_box = (x1, max(0, y1 - 16), x1 + max(28, 8 * len(text)), y1)
    draw.rectangle(label_box, fill=(255, 0, 0, 220))
    draw.text((label_box[0] + 3, label_box[1] + 2), text, fill=(255, 255, 255, 255))


def _bbox(value: Any, width: int, height: int, coord_space: str) -> tuple[int, int, int, int] | None:
    if not isinstance(value, Iterable) or isinstance(value, str):
        return None
    values = list(value)
    if len(values) != 4:
        return None
    try:
        coords = [float(item) for item in values]
    except (TypeError, ValueError):
        return None

    x_scale, y_scale = _scales(coords[0::2], coords[1::2], width, height, coord_space)
    x1, y1, x2, y2 = (
        int(round(coords[0] * x_scale)),
        int(round(coords[1] * y_scale)),
        int(round(coords[2] * x_scale)),
        int(round(coords[3] * y_scale)),
    )
    x1, x2 = sorted((_clip(x1, 0, width - 1), _clip(x2, 0, width - 1)))
    y1, y2 = sorted((_clip(y1, 0, height - 1), _clip(y2, 0, height - 1)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _points(value: Any, width: int, height: int, coord_space: str) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        return []
    raw_points: list[tuple[float, float]] = []
    for point in value:
        if not isinstance(point, list | tuple) or len(point) < 2:
            continue
        try:
            raw_points.append((float(point[0]), float(point[1])))
        except (TypeError, ValueError):
            continue
    if not raw_points:
        return []

    x_values = [point[0] for point in raw_points]
    y_values = [point[1] for point in raw_points]
    x_scale, y_scale = _scales(x_values, y_values, width, height, coord_space)
    return [
        (
            _clip(int(round(x * x_scale)), 0, width - 1),
            _clip(int(round(y * y_scale)), 0, height - 1),
        )
        for x, y in raw_points
    ]


def _scales(x_values: list[float], y_values: list[float], width: int, height: int, coord_space: str) -> tuple[float, float]:
    if coord_space in {"normalized", "normalized_0_1", "fraction", "relative"}:
        return float(width), float(height)
    if coord_space in {"0_1000", "normalized_0_1000"}:
        return width / 1000.0, height / 1000.0

    max_x = max((abs(value) for value in x_values), default=0.0)
    max_y = max((abs(value) for value in y_values), default=0.0)
    if max_x <= 1.5 and max_y <= 1.5:
        return float(width), float(height)
    if (max_x > width or max_y > height) and max_x <= 1000 and max_y <= 1000:
        return width / 1000.0, height / 1000.0
    return 1.0, 1.0


def _clip(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))
