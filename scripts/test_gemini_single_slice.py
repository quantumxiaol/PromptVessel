from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promptvessel.api_single_slice import build_api_parser, run_api_single_slice  # noqa: E402
from promptvessel.providers.gemini import DEFAULT_GEMINI_BASE_URL, DEFAULT_GEMINI_MODEL, GeminiProvider  # noqa: E402


def main() -> None:
    parser = build_api_parser(
        description="Call Gemini API for one CTA CE slice with two prompt examples, then save JSON + overlay.",
        provider_name="gemini",
        default_base_url=DEFAULT_GEMINI_BASE_URL,
        default_model=DEFAULT_GEMINI_MODEL,
        default_output_suffix="_gemini_processed",
    )
    run_api_single_slice(
        args=parser.parse_args(),
        provider_cls=GeminiProvider,
        provider_label="gemini-vl",
        grid_name="gemini",
    )


if __name__ == "__main__":
    main()
