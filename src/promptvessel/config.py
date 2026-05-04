from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ID = "google/gemma-4-e4b-it"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "modelsweights" / "gemma-4-e4b"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "annotations"


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_int(value: str | None, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    return int(value)


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _env_first(*names: str, default: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and value.strip() != "":
            return value
    return default


def _normalize_env_path(name: str) -> None:
    value = os.getenv(name)
    if not value:
        return
    os.environ[name] = str(_project_path(value))


@dataclass(frozen=True)
class Settings:
    project_root: Path
    model_id: str
    model_path: Path
    output_dir: Path
    device: str
    dtype: str
    max_new_tokens: int
    trust_remote_code: bool
    host: str
    port: int

    @property
    def model_source(self) -> str:
        if self.model_path.exists() and any(self.model_path.iterdir()):
            return str(self.model_path)
        return self.model_id

    @property
    def model_path_has_weights(self) -> bool:
        if not self.model_path.exists():
            return False
        weight_patterns = (
            "*.safetensors",
            "*.bin",
            "*.pt",
            "*.gguf",
            "*.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
        return any(any(self.model_path.glob(pattern)) for pattern in weight_patterns)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv()
    _normalize_env_path("HF_HOME")

    return Settings(
        project_root=PROJECT_ROOT,
        model_id=os.getenv("PROMPTVESSEL_MODEL_ID", DEFAULT_MODEL_ID),
        model_path=_project_path(os.getenv("PROMPTVESSEL_MODEL_PATH", str(DEFAULT_MODEL_DIR))),
        output_dir=_project_path(os.getenv("PROMPTVESSEL_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR))),
        device=_env_first("PROMPTVESSEL_DEVIDE", "PROMPTVESSEL_DEVICE", default="auto"),
        dtype=os.getenv("PROMPTVESSEL_DTYPE", "auto"),
        max_new_tokens=_as_int(os.getenv("PROMPTVESSEL_MAX_NEW_TOKENS"), 768),
        trust_remote_code=_as_bool(os.getenv("PROMPTVESSEL_TRUST_REMOTE_CODE"), False),
        host=os.getenv("PROMPTVESSEL_HOST", "127.0.0.1"),
        port=_as_int(os.getenv("PROMPTVESSEL_PORT"), 8000),
    )
