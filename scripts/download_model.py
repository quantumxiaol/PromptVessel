from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

if os.getenv("HF_HOME"):
    hf_home = Path(os.environ["HF_HOME"]).expanduser()
    if not hf_home.is_absolute():
        hf_home = PROJECT_ROOT / hf_home
    os.environ["HF_HOME"] = str(hf_home)

if os.getenv("MODELSCOPE_CACHE"):
    modelscope_cache = Path(os.environ["MODELSCOPE_CACHE"]).expanduser()
    if not modelscope_cache.is_absolute():
        modelscope_cache = PROJECT_ROOT / modelscope_cache
    os.environ["MODELSCOPE_CACHE"] = str(modelscope_cache)


DEFAULT_MODEL_ID = "google/gemma-4-e4b-it"
DEFAULT_LOCAL_DIR = Path("modelsweights") / "gemma-4-e4b"
DEFAULT_BACKEND = "hf"
BACKEND_ALIASES = {
    "hf": "hf",
    "huggingface": "hf",
    "ms": "modelscope",
    "modelscope": "modelscope",
}
DEFAULT_IGNORE = [
    "*.h5",
    "*.msgpack",
    "*.ot",
    "flax_model.*",
    "tf_model.*",
    "optimizer.pt",
    "training_args.bin",
]


def env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip() != "":
            return value
    return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a VLM snapshot into modelsweights/.")
    parser.add_argument(
        "--backend",
        choices=tuple(BACKEND_ALIASES),
        default=os.getenv("PROMPTVESSEL_DOWNLOAD_BACKEND", DEFAULT_BACKEND),
        help="Download backend: hf/huggingface or ms/modelscope.",
    )
    parser.add_argument("--model-id", default=None, help="Repository/model id for the selected backend.")
    parser.add_argument("--local-dir", default=os.getenv("PROMPTVESSEL_MODEL_PATH", str(DEFAULT_LOCAL_DIR)))
    parser.add_argument("--revision", default=os.getenv("PROMPTVESSEL_MODEL_REVISION"))
    parser.add_argument("--token", default=None)
    parser.add_argument("--include", nargs="*", default=None, help="Optional allow patterns.")
    parser.add_argument("--ignore", nargs="*", default=DEFAULT_IGNORE, help="Ignore patterns.")
    args = parser.parse_args()
    apply_backend_defaults(args)
    return args


def apply_backend_defaults(args: argparse.Namespace) -> None:
    args.backend = BACKEND_ALIASES[args.backend]

    if args.model_id is None:
        if args.backend == "modelscope":
            args.model_id = env_first("PROMPTVESSEL_MODELSCOPE_MODEL_ID", "PROMPTVESSEL_MODEL_ID", default=DEFAULT_MODEL_ID)
        else:
            args.model_id = os.getenv("PROMPTVESSEL_MODEL_ID", DEFAULT_MODEL_ID)

    if args.token is None:
        if args.backend == "modelscope":
            args.token = env_first("MODELSCOPE_TOKEN", "MODELSCOPE_API_TOKEN")
        else:
            args.token = os.getenv("HF_TOKEN")


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir).expanduser()
    if not local_dir.is_absolute():
        local_dir = PROJECT_ROOT / local_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "modelscope":
        path = download_from_modelscope(args, local_dir)
    else:
        path = download_from_huggingface(args, local_dir)
    print(f"Downloaded {args.model_id} from {args.backend} to {path}")


def download_from_huggingface(args: argparse.Namespace, local_dir: Path) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=args.model_id,
        revision=args.revision,
        local_dir=str(local_dir),
        token=args.token,
        allow_patterns=args.include,
        ignore_patterns=args.ignore,
    )


def download_from_modelscope(args: argparse.Namespace, local_dir: Path) -> str:
    from modelscope.hub.snapshot_download import snapshot_download

    return snapshot_download(
        model_id=args.model_id,
        revision=args.revision,
        local_dir=str(local_dir),
        token=args.token,
        allow_patterns=args.include,
        ignore_patterns=args.ignore,
    )


if __name__ == "__main__":
    main()
