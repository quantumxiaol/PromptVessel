from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from promptvessel.image_io import list_images, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch annotate CE image slices through the PromptVessel API.")
    parser.add_argument("--image-dir", required=True, help="Directory containing CE slice images.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="PromptVessel API base URL.")
    parser.add_argument("--example-original", help="Reference original CE image for in-context learning.")
    parser.add_argument("--example-marked", help="Reference marked image for in-context learning.")
    parser.add_argument("--out-dir", default="outputs/annotations", help="Output directory used by service and client summary.")
    parser.add_argument("--case-id", default=None)
    parser.add_argument("--prompt", default=None, help="Extra instruction appended to the default prompt.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--no-overlay", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = list_images(args.image_dir)
    selected = images[args.start :]
    if args.limit is not None:
        selected = selected[: args.limit]

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "responses.jsonl"

    print(f"Found {len(images)} images, sending {len(selected)} images to {args.api_url}.")
    with summary_path.open("a", encoding="utf-8") as summary:
        for offset, image_path in enumerate(selected, start=args.start):
            payload = {
                "image_path": str(image_path.resolve()),
                "example_original_path": str(Path(args.example_original).expanduser().resolve()) if args.example_original else None,
                "example_marked_path": str(Path(args.example_marked).expanduser().resolve()) if args.example_marked else None,
                "prompt": args.prompt,
                "output_dir": str(out_dir.resolve()),
                "case_id": args.case_id,
                "slice_index": offset,
                "save_overlay": not args.no_overlay,
            }
            started = time.perf_counter()
            response = post_json(f"{args.api_url.rstrip('/')}/annotate-paths", payload, args.timeout)
            response["client_elapsed_seconds"] = round(time.perf_counter() - started, 3)
            summary.write(json.dumps(response, ensure_ascii=False) + "\n")
            summary.flush()
            print(f"[{offset + 1}/{len(images)}] {image_path.name} -> {response.get('overlay_path')}")

    write_json(out_dir / "last_batch.json", {"image_count": len(selected), "summary_path": str(summary_path)})
    print(f"Summary: {summary_path}")


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


if __name__ == "__main__":
    main()
