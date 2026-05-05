from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from med_vlm_service.schema.roi import NormalizedROI


_FLOAT_RE = r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?"
_ROI_FIELD_PATTERN = re.compile(
    rf'"roi"\s*:\s*\[\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*\]',
    flags=re.IGNORECASE,
)
_GENERIC_LIST_PATTERN = re.compile(
    rf'\[\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*\]'
)
_BOX_PATTERN = re.compile(
    rf"<box>\s*\(\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*,\s*({_FLOAT_RE})\s*\)\s*</box>",
    flags=re.IGNORECASE,
)


@dataclass(slots=True)
class ParsedQuad:
    values: list[float]
    order: Literal["yx", "xy"]
    value_space: Literal["normalized", "pixel"]


def parse_roi_from_text(text: str, *, width: int, height: int) -> NormalizedROI:
    parsed = _extract_quad(text)
    if parsed is None:
        raise ValueError(f"Unable to parse ROI from model output: {text}")

    ymin, xmin, ymax, xmax = _to_yx_order(parsed.values, parsed.order)
    scaled = _normalize_values(
        [ymin, xmin, ymax, xmax],
        width=width,
        height=height,
        value_space=parsed.value_space,
    )

    y1, y2 = sorted((scaled[0], scaled[2]))
    x1, x2 = sorted((scaled[1], scaled[3]))

    if y1 == y2:
        y2 = min(1000, y1 + 1)
    if x1 == x2:
        x2 = min(1000, x1 + 1)

    if y2 <= y1 or x2 <= x1:
        raise ValueError(f"Invalid ROI after normalization: {[y1, x1, y2, x2]}")

    return NormalizedROI(ymin=y1, xmin=x1, ymax=y2, xmax=x2)


def parse_roi_for_qwen(text: str, *, width: int, height: int) -> NormalizedROI:
    return parse_roi_from_text(text, width=width, height=height)


def parse_roi_for_gemini(text: str, *, width: int, height: int) -> NormalizedROI:
    return parse_roi_from_text(text, width=width, height=height)


def parse_roi_for_gpt(text: str, *, width: int, height: int) -> NormalizedROI:
    return parse_roi_from_text(text, width=width, height=height)


def _extract_quad(text: str) -> ParsedQuad | None:
    roi_match = _ROI_FIELD_PATTERN.search(text)
    if roi_match:
        values = [float(roi_match.group(i)) for i in range(1, 5)]
        return ParsedQuad(values=values, order="yx", value_space="normalized")

    box_match = _BOX_PATTERN.search(text)
    if box_match:
        values = [float(box_match.group(i)) for i in range(1, 5)]
        return ParsedQuad(values=values, order="xy", value_space="pixel")

    list_match = _GENERIC_LIST_PATTERN.search(text)
    if list_match:
        values = [float(list_match.group(i)) for i in range(1, 5)]
        return ParsedQuad(values=values, order="yx", value_space="normalized")

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        roi = payload.get("roi")
        if isinstance(roi, list) and len(roi) == 4:
            return ParsedQuad(
                values=[float(v) for v in roi],
                order="yx",
                value_space="normalized",
            )
    return None


def _to_yx_order(values: list[float], order: Literal["yx", "xy"]) -> tuple[float, float, float, float]:
    if order == "yx":
        return values[0], values[1], values[2], values[3]

    x1, y1, x2, y2 = values
    return y1, x1, y2, x2


def _normalize_values(
    values: list[float],
    *,
    width: int,
    height: int,
    value_space: Literal["normalized", "pixel"],
) -> list[int]:
    magnitude = max(abs(v) for v in values)
    ymin, xmin, ymax, xmax = values

    if value_space == "pixel":
        normalized = [
            ymin / height * 1000.0,
            xmin / width * 1000.0,
            ymax / height * 1000.0,
            xmax / width * 1000.0,
        ]
    elif magnitude <= 1.0:
        normalized = [v * 1000.0 for v in values]
    elif magnitude <= 1000.0:
        normalized = values
    else:
        normalized = [
            ymin / height * 1000.0,
            xmin / width * 1000.0,
            ymax / height * 1000.0,
            xmax / width * 1000.0,
        ]

    return [int(round(max(0.0, min(1000.0, value)))) for value in normalized]
