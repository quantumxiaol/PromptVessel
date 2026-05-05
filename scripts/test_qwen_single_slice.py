from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promptvessel.api_single_slice import build_api_parser, run_api_single_slice  # noqa: E402
from promptvessel.providers.qwen import DEFAULT_QWEN_BASE_URL, DEFAULT_QWEN_MODEL, QwenVLProvider  # noqa: E402


def main() -> None:
    parser = build_api_parser(
        description="Call Qwen-VL API for one CTA CE slice with two prompt examples, then save JSON + overlay.",
        provider_name="qwen",
        default_base_url=DEFAULT_QWEN_BASE_URL,
        default_model=DEFAULT_QWEN_MODEL,
        default_output_suffix="_processed",
    )
    run_api_single_slice(
        args=parser.parse_args(),
        provider_cls=QwenVLProvider,
        provider_label="qwen-vl",
        grid_name="qwen",
    )


if __name__ == "__main__":
    main()
