from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promptvessel.api_single_slice import build_api_parser, run_api_single_slice  # noqa: E402
from promptvessel.providers.gpt import DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL, OpenAIVLProvider  # noqa: E402


def main() -> None:
    parser = build_api_parser(
        description="Call OpenAI API for one CTA CE slice with two prompt examples, then save JSON + overlay.",
        provider_name="openai",
        default_base_url=DEFAULT_OPENAI_BASE_URL,
        default_model=DEFAULT_OPENAI_MODEL,
        default_output_suffix="_openai_processed",
    )
    run_api_single_slice(
        args=parser.parse_args(),
        provider_cls=OpenAIVLProvider,
        provider_label="openai-vl",
        grid_name="openai",
    )


if __name__ == "__main__":
    main()
