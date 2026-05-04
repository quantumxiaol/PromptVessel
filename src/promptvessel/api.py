from __future__ import annotations

from fastapi import FastAPI, HTTPException

from . import __version__
from .config import get_settings
from .schemas import AnnotatePathsRequest, AnnotationResponse
from .vlm import VLMAnnotator


app = FastAPI(
    title="PromptVessel",
    version=__version__,
    description="Local VLM-assisted CE vessel annotation service.",
)

_annotator: VLMAnnotator | None = None


def get_annotator() -> VLMAnnotator:
    global _annotator
    if _annotator is None:
        _annotator = VLMAnnotator(get_settings())
    return _annotator


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "PromptVessel", "version": __version__}


@app.get("/health")
def health() -> dict[str, object]:
    settings = get_settings()
    annotator = get_annotator()
    return {
        "ok": True,
        "model_loaded": annotator.is_loaded,
        "model_source": settings.model_source,
        "model_path": str(settings.model_path),
        "model_path_has_weights": settings.model_path_has_weights,
        "configured_device": settings.device,
        "output_dir": str(settings.output_dir),
    }


@app.post("/warmup")
def warmup() -> dict[str, object]:
    try:
        loaded = get_annotator().load()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "ok": True,
        "model_source": get_settings().model_source,
        "device": loaded.device,
    }


@app.post("/annotate-paths", response_model=AnnotationResponse)
def annotate_paths(request: AnnotatePathsRequest) -> AnnotationResponse:
    try:
        return get_annotator().annotate_paths(
            image_path=request.image_path,
            example_original_path=request.example_original_path,
            example_marked_path=request.example_marked_path,
            prompt=request.prompt,
            output_dir=request.output_dir,
            case_id=request.case_id,
            slice_index=request.slice_index,
            save_overlay=request.save_overlay,
            max_new_tokens=request.max_new_tokens,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("promptvessel.api:app", host=settings.host, port=settings.port)
