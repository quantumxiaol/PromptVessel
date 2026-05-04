from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask an OpenAI-compatible VLM endpoint for coarse vessel candidate boxes and render an overlay."
    )
    parser.add_argument("--ref1", required=True, help="Reference panel: left raw CE, right marked CE.")
    parser.add_argument("--ref2", required=True, help="Reference panel: left raw CE, right marked CE.")
    parser.add_argument("--target-grid", required=True, help="Target CE image with a yellow grid for visual grounding.")
    parser.add_argument("--target-raw", required=True, help="Original target CE image used for final overlay rendering.")
    parser.add_argument("--model", default="gemma4-vessel", help="Model name exposed by the vLLM/OpenAI server.")
    parser.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--out-json", default="work/vessel_candidates.json")
    parser.add_argument("--out-overlay", default="work/target_overlay.png")
    parser.add_argument("--out-mask", default="work/target_candidate_mask.png")
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=1800)
    return parser.parse_args()


def image_to_data_url(path: str | Path) -> str:
    image_path = Path(path).expanduser()
    with image_path.open("rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def clamp01(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def normalized_box_to_pixel(box_2d: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    """
    Gemma-style box_2d is [ymin, xmin, ymax, xmax], normalized to 0..1000.
    """
    if not isinstance(box_2d, list | tuple) or len(box_2d) != 4:
        return None

    try:
        ymin, xmin, ymax, xmax = [float(value) for value in box_2d]
    except (TypeError, ValueError):
        return None

    ymin = max(0.0, min(1000.0, ymin))
    ymax = max(0.0, min(1000.0, ymax))
    xmin = max(0.0, min(1000.0, xmin))
    xmax = max(0.0, min(1000.0, xmax))

    if ymax < ymin:
        ymin, ymax = ymax, ymin
    if xmax < xmin:
        xmin, xmax = xmax, xmin

    x1 = int(round(xmin / 1000.0 * width))
    x2 = int(round(xmax / 1000.0 * width))
    y1 = int(round(ymin / 1000.0 * height))
    y2 = int(round(ymax / 1000.0 * height))

    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def render_overlay(target_raw_path: str | Path, result: dict[str, Any], out_overlay: str | Path, out_mask: str | Path) -> None:
    raw = Image.open(target_raw_path).convert("RGB")
    width, height = raw.size
    heat = np.zeros((height, width), dtype=np.float32)

    boxes = result.get("boxes", [])
    if not isinstance(boxes, list):
        boxes = []

    for item in boxes:
        if not isinstance(item, dict):
            continue
        box = normalized_box_to_pixel(item.get("box_2d"), width, height)
        if box is None:
            continue
        confidence = clamp01(item.get("confidence", 0.3))
        x1, y1, x2, y2 = box
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], confidence)

    mask_alpha = np.clip(heat * 150, 0, 150).astype(np.uint8)
    alpha_img = Image.fromarray(mask_alpha, mode="L")
    red = Image.new("RGB", raw.size, (255, 0, 0))
    overlay = Image.composite(red, raw, alpha_img)
    draw = ImageDraw.Draw(overlay)

    for index, item in enumerate(boxes, start=1):
        if not isinstance(item, dict):
            continue
        box = normalized_box_to_pixel(item.get("box_2d"), width, height)
        if box is None:
            continue
        confidence = clamp01(item.get("confidence", 0.3))
        label = str(item.get("label", "vessel_candidate"))
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=2)
        draw.text((x1 + 3, y1 + 3), f"{index}:{label} {confidence:.2f}", fill=(255, 255, 0))

    Path(out_overlay).parent.mkdir(parents=True, exist_ok=True)
    Path(out_mask).parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_overlay)
    Image.fromarray(mask_alpha, mode="L").save(out_mask)


def main() -> None:
    args = parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    schema = build_schema()

    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": build_system_prompt(args.max_boxes)},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_to_data_url(args.ref1)}},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(args.ref2)}},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(args.target_grid)}},
                    {"type": "text", "text": build_user_prompt()},
                ],
            },
        ],
        temperature=0.0,
        max_tokens=args.max_tokens,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "vessel_candidate_boxes",
                "schema": schema,
                "strict": True,
            },
        },
    )

    content = response.choices[0].message.content or ""
    result = parse_json_object(content)
    boxes = result.get("boxes", [])
    result["boxes"] = boxes[: args.max_boxes] if isinstance(boxes, list) else []

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    render_overlay(
        target_raw_path=args.target_raw,
        result=result,
        out_overlay=args.out_overlay,
        out_mask=args.out_mask,
    )

    print("JSON:", args.out_json)
    print("Overlay:", args.out_overlay)
    print("Candidate mask:", args.out_mask)


def build_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "boxes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "enum": [
                                "vessel_candidate",
                                "possible_vessel",
                                "uncertain_low_confidence",
                            ],
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "box_2d": {
                            "type": "array",
                            "items": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": 1000,
                            },
                            "minItems": 4,
                            "maxItems": 4,
                        },
                        "note": {"type": "string"},
                    },
                    "required": ["label", "confidence", "box_2d", "note"],
                    "additionalProperties": False,
                },
            },
            "global_note": {"type": "string"},
        },
        "required": ["boxes", "global_note"],
        "additionalProperties": False,
    }


def build_system_prompt(max_boxes: int) -> str:
    return f"""
你是 CTA CE 图像的血管候选区域标注助手。

你会看到 3 张图：
1. Reference 1：左侧是 CE 原图，右侧是医生涂抹/确认的血管区域。
2. Reference 2：左侧是 CE 原图，右侧是医生涂抹/确认的血管区域。
3. Target：目标 CE 原图，带黄色网格，需要你给出血管候选区域。

任务：
- 学习参考图中医生标注血管的风格。
- 只在 Target 图上输出候选血管区域。
- 输出 coarse candidate boxes，用于叠加到原图上辅助医生查看，不要求最终精细分割。
- 坐标必须是 Target 图全幅的归一化 box_2d，格式为 [ymin, xmin, ymax, xmax]，每个数值范围 0 到 1000。
- 最多输出 {max_boxes} 个 box。
- 不要标注明显骨头、颅底骨质、钙化、界面文字、黄色网格线、窗体 UI。
- 对贴骨、疑似漏标、疑似血管断裂处，可以用 possible_vessel 或 uncertain_low_confidence。
- 不要输出解释性长文本，只输出 JSON。
""".strip()


def build_user_prompt() -> str:
    return """
请根据两张参考样例，在第三张 Target CE 图上找出应提示医生检查或涂抹的血管候选区域。
输出 JSON，字段为 boxes 和 global_note。
""".strip()


def parse_json_object(text: str) -> dict[str, Any]:
    candidates = [text.strip()]
    candidates.extend(match.group(1).strip() for match in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S))
    balanced = first_balanced_json_object(text)
    if balanced:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"VLM response did not contain a JSON object: {text[:500]}")


def first_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


if __name__ == "__main__":
    main()
