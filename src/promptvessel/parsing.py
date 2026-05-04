from __future__ import annotations

import json
import re
from typing import Any


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def extract_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from a VLM response."""
    if not text or not text.strip():
        return None

    candidates = [text.strip()]
    candidates.extend(match.group(1).strip() for match in _FENCED_JSON_RE.finditer(text))

    balanced = _first_balanced_json_object(text)
    if balanced:
        candidates.append(balanced)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return normalize_annotation(parsed)
        if isinstance(parsed, list):
            return normalize_annotation({"vessel_regions": parsed})

    return None


def normalize_annotation(parsed: dict[str, Any]) -> dict[str, Any]:
    if "vessel_regions" not in parsed:
        for key in ("regions", "objects", "findings", "vessels"):
            value = parsed.get(key)
            if isinstance(value, list):
                parsed["vessel_regions"] = value
                break
    parsed.setdefault("vessel_regions", [])
    parsed.setdefault("global_notes", "")
    parsed.setdefault("needs_human_review", True)
    return parsed


def _first_balanced_json_object(text: str) -> str | None:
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
